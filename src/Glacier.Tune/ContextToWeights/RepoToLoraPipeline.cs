namespace Glacier.Tune.ContextToWeights;

using System;
using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Tune.Evaluation;

/// <summary>
/// Options for Pillar 26 Track A Cached Repo-to-LoRA distillation pipeline.
/// </summary>
public sealed class RepoToLoraOptions
{
    public const int MinRecommendedRank = 8;
    public const int MaxRecommendedRank = 16;
    public const long DefaultMaxAdapterBytes = 32L * 1024L * 1024L;
    public const double DefaultMaxGeneralAccuracyRegression = 0.01; // 1% max drop

    public required string RepoRoot { get; init; }
    public required string BaseModelId { get; init; }
    public string BaseModelSha256 { get; init; } = string.Empty;
    public string? RepoCommitShaOverride { get; init; }
    public int Rank { get; init; } = 8;
    public float Alpha { get; init; } = 16.0f;
    public long MaxAdapterBytes { get; init; } = DefaultMaxAdapterBytes;
    public double MaxGeneralCodingAccuracyRegression { get; init; } = DefaultMaxGeneralAccuracyRegression;
    public RepoCorpusOptions CorpusOptions { get; init; } = new();
    public bool RequireRecommendedRankBounds { get; init; } = true;
}

/// <summary>
/// Outcome produced by the Track A distillation stage before promotion gates execute.
/// </summary>
public sealed record RepoLoraCandidate(
    byte[] AdapterBytes,
    int Rank,
    float Alpha,
    BpbConsolidationGateReport BpbReport,
    EvalReport GeneralCodingReport);

/// <summary>
/// Final decision emitted by <see cref="RepoToLoraPipeline"/>.
/// </summary>
public sealed record RepoToLoraResult(
    bool Promoted,
    bool CacheHit,
    string CacheKey,
    string RepoCommitSha,
    string DecisionReason,
    CachedAdapterManifest? Manifest,
    byte[]? AdapterBytes,
    int CorpusEstimatedTokens,
    string? CorpusSha256,
    double ElapsedMs);

/// <summary>
/// Orchestrates Pillar 26 Track A Cached Repo-to-LoRA:
/// <c>cache lookup -> deterministic corpus build -> r=8..16 micro-LoRA distillation ->
/// BpbConsolidationGate + PostTuneEvaluator (&lt;=1% regression gate) -> Garage S3 publish</c>.
/// </summary>
public sealed class RepoToLoraPipeline
{
    private readonly IAdapterArtifactCache _cache;

    public RepoToLoraPipeline(IAdapterArtifactCache cache)
    {
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
    }

    public async Task<RepoToLoraResult> RunAsync(
        RepoToLoraOptions options,
        Func<RepoCorpusResult, RepoToLoraOptions, CancellationToken, Task<RepoLoraCandidate>> distillAndEval,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(distillAndEval);

        if (options.RequireRecommendedRankBounds &&
            (options.Rank < RepoToLoraOptions.MinRecommendedRank || options.Rank > RepoToLoraOptions.MaxRecommendedRank))
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                options.Rank,
                $"Track A micro-LoRA rank must be in {RepoToLoraOptions.MinRecommendedRank}..{RepoToLoraOptions.MaxRecommendedRank}.");
        }
        if (!float.IsFinite(options.Alpha) || options.Alpha <= 0f)
            throw new ArgumentOutOfRangeException(nameof(options), options.Alpha, "Alpha must be finite and positive.");

        var sw = Stopwatch.StartNew();
        string commitSha = !string.IsNullOrWhiteSpace(options.RepoCommitShaOverride)
            ? options.RepoCommitShaOverride.Trim()
            : ResolveGitHeadSha(options.RepoRoot);
        string cacheKey = GarageS3AdapterCache.ComputeCacheKey(options.BaseModelId, commitSha);

        // 1. Check Pillar 22 cache first (skip retraining on exact SHA hit)
        var cached = await _cache.TryGetAsync(cacheKey, ct).ConfigureAwait(false);
        if (cached is not null)
        {
            sw.Stop();
            return new RepoToLoraResult(
                Promoted: true,
                CacheHit: true,
                CacheKey: cacheKey,
                RepoCommitSha: commitSha,
                DecisionReason: "CACHE_HIT: Loaded verified adapter from cache.",
                Manifest: cached.Manifest,
                AdapterBytes: cached.AdapterBytes,
                CorpusEstimatedTokens: 0,
                CorpusSha256: cached.Manifest.CorpusSha256,
                ElapsedMs: sw.Elapsed.TotalMilliseconds);
        }

        // 2. Build deterministic secret-scrubbed repo micro-corpus
        RepoCorpusResult corpus = RepoCorpusBuilder.Build(options.RepoRoot, options.CorpusOptions);

        // 3. Run micro-LoRA distillation + evaluation gates
        RepoLoraCandidate candidate = await distillAndEval(corpus, options, ct).ConfigureAwait(false);

        // 4. Size budget check (<= 32 MB target)
        if (candidate.AdapterBytes.LongLength > options.MaxAdapterBytes)
        {
            sw.Stop();
            return new RepoToLoraResult(
                false, false, cacheKey, commitSha,
                $"REJECTED (Size Budget): Adapter {candidate.AdapterBytes.LongLength:N0} B exceeds max {options.MaxAdapterBytes:N0} B.",
                null, null, corpus.TotalEstimatedTokens, corpus.CorpusSha256, sw.Elapsed.TotalMilliseconds);
        }

        // 5. BpbConsolidationGate check
        if (!candidate.BpbReport.Accepted)
        {
            sw.Stop();
            return new RepoToLoraResult(
                false, false, cacheKey, commitSha,
                $"REJECTED (BPB Gate): {candidate.BpbReport.DecisionReason}",
                null, null, corpus.TotalEstimatedTokens, corpus.CorpusSha256, sw.Elapsed.TotalMilliseconds);
        }

        // 6. PostTuneEvaluator general-coding regression check (reject if accuracy drops > 1%)
        double accDelta = candidate.GeneralCodingReport.TunedExactMatch - candidate.GeneralCodingReport.BaseExactMatch;
        if (accDelta < -options.MaxGeneralCodingAccuracyRegression - 1e-12)
        {
            sw.Stop();
            return new RepoToLoraResult(
                false, false, cacheKey, commitSha,
                $"REJECTED (General Coding Regression): Exact Match delta {accDelta * 100.0:+0.00;-0.00}% exceeds max allowed drop {options.MaxGeneralCodingAccuracyRegression * 100.0:F2}%.",
                null, null, corpus.TotalEstimatedTokens, corpus.CorpusSha256, sw.Elapsed.TotalMilliseconds);
        }

        // 7. Promote & upload to Pillar 22 Garage S3 / local cache
        var manifest = new CachedAdapterManifest
        {
            CacheKey = cacheKey,
            BaseModelId = options.BaseModelId.Trim(),
            BaseModelSha256 = options.BaseModelSha256.Trim().ToLowerInvariant(),
            RepoCommitSha = commitSha,
            CorpusSha256 = corpus.CorpusSha256,
            Rank = candidate.Rank,
            Alpha = candidate.Alpha,
            ByteSize = candidate.AdapterBytes.LongLength,
            AdapterSha256 = Convert.ToHexStringLower(SHA256.HashData(candidate.AdapterBytes)),
            BpbGain = candidate.BpbReport.DomainBpbImprovement,
            AnchorBpbDelta = candidate.BpbReport.AnchorBpbRegression,
            GeneralCodingAccuracyDelta = accDelta,
            CreatedAtUtc = DateTimeOffset.UtcNow.ToString("O")
        };

        await _cache.PutAsync(manifest, candidate.AdapterBytes, ct).ConfigureAwait(false);
        sw.Stop();
        return new RepoToLoraResult(
            Promoted: true,
            CacheHit: false,
            CacheKey: cacheKey,
            RepoCommitSha: commitSha,
            DecisionReason: $"PROMOTED: BPB gain={candidate.BpbReport.DomainBpbImprovement:+0.0000}, general coding EM delta={accDelta * 100.0:+0.00;-0.00}%.",
            Manifest: manifest,
            AdapterBytes: candidate.AdapterBytes,
            CorpusEstimatedTokens: corpus.TotalEstimatedTokens,
            CorpusSha256: corpus.CorpusSha256,
            ElapsedMs: sw.Elapsed.TotalMilliseconds);
    }

    public static string ResolveGitHeadSha(string repoRoot)
    {
        try
        {
            var psi = new ProcessStartInfo("git", "rev-parse HEAD")
            {
                WorkingDirectory = Path.GetFullPath(repoRoot),
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc is null) return "nogit";
            string output = proc.StandardOutput.ReadToEnd().Trim();
            proc.WaitForExit(5000);
            if (proc.ExitCode == 0 && output.Length >= 7)
                return output.ToLowerInvariant();
        }
        catch
        {
            // Fallback for non-git fixture directories
        }
        return "nogit";
    }
}
