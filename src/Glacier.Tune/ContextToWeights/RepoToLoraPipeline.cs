namespace Glacier.Tune.ContextToWeights;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Compression;
using Glacier.Inference.Tokenizer;
using Glacier.Tune.Evaluation;
using Glacier.Tune.Model;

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

    /// <summary>
    /// Loads anchor text traces from a JSONL file supporting <c>{"text":"..."}</c>,
    /// <c>{"content":"..."}</c>, <c>{"messages":[...]}</c>, JSON string literals, or plain non-empty lines.
    /// </summary>
    public static IReadOnlyList<string> LoadAnchorTraces(string anchorJsonlPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(anchorJsonlPath);
        if (!File.Exists(anchorJsonlPath))
            throw new FileNotFoundException($"Anchor JSONL file not found: {anchorJsonlPath}", anchorJsonlPath);

        var traces = new List<string>();
        foreach (string rawLine in File.ReadLines(anchorJsonlPath))
        {
            string line = rawLine.Trim();
            if (line.Length == 0) continue;

            if (line.StartsWith('{') || line.StartsWith('"'))
            {
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    if (root.ValueKind == JsonValueKind.String)
                    {
                        string? s = root.GetString();
                        if (!string.IsNullOrWhiteSpace(s)) traces.Add(s);
                        continue;
                    }
                    if (root.ValueKind == JsonValueKind.Object)
                    {
                        if (root.TryGetProperty("text", out var textEl) && textEl.ValueKind == JsonValueKind.String &&
                            textEl.GetString() is { Length: > 0 } t)
                        {
                            traces.Add(t);
                            continue;
                        }
                        if (root.TryGetProperty("content", out var contentEl) && contentEl.ValueKind == JsonValueKind.String &&
                            contentEl.GetString() is { Length: > 0 } c)
                        {
                            traces.Add(c);
                            continue;
                        }
                        if (root.TryGetProperty("messages", out var msgsEl) && msgsEl.ValueKind == JsonValueKind.Array)
                        {
                            var sb = new StringBuilder();
                            foreach (var m in msgsEl.EnumerateArray())
                            {
                                if (m.ValueKind == JsonValueKind.Object &&
                                    m.TryGetProperty("content", out var mc) && mc.ValueKind == JsonValueKind.String)
                                {
                                    if (sb.Length > 0) sb.Append('\n');
                                    sb.Append(mc.GetString());
                                }
                            }
                            if (sb.Length > 0) traces.Add(sb.ToString());
                            continue;
                        }
                    }
                }
                catch (JsonException ex)
                {
                    throw new InvalidDataException($"Malformed JSON line in anchor file '{anchorJsonlPath}': {ex.Message}", ex);
                }
            }
            else
            {
                traces.Add(line);
            }
        }

        if (traces.Count == 0)
            throw new InvalidDataException($"Anchor file '{anchorJsonlPath}' contained zero usable traces.");

        return traces;
    }

    /// <summary>
    /// Tokenizes raw UTF-8 text traces into <see cref="BpbTokenSample"/> entries capped to <paramref name="maxTokensPerSample"/>.
    /// </summary>
    public static IReadOnlyList<BpbTokenSample> TokenizeBpbSamples(
        BpeTokenizer tokenizer,
        IReadOnlyList<string> traces,
        int maxTokensPerSample = 256)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(traces);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokensPerSample);

        var samples = new List<BpbTokenSample>(traces.Count);
        for (int i = 0; i < traces.Count; i++)
        {
            string text = traces[i] ?? string.Empty;
            if (text.Length == 0) continue;
            int[] tokens = tokenizer.Encode(text);
            if (tokens.Length == 0) continue;
            if (tokens.Length > maxTokensPerSample)
            {
                tokens = tokens[..maxTokensPerSample];
                text = tokenizer.Decode(tokens);
            }
            int byteCount = Encoding.UTF8.GetByteCount(text);
            if (byteCount > 0)
                samples.Add(new BpbTokenSample(tokens, byteCount));
        }
        return samples;
    }

    /// <summary>
    /// Runs <see cref="BpbConsolidationGate.EvaluateTokens"/> between baseline and candidate logit providers.
    /// </summary>
    public static BpbConsolidationGateReport EvaluateBpbGate(
        INextTokenLogitProvider baselineProvider,
        INextTokenLogitProvider candidateProvider,
        IReadOnlyList<BpbTokenSample> domainSamples,
        IReadOnlyList<BpbTokenSample> anchorSamples,
        BpbGateOptions? gateOptions = null,
        CancellationToken ct = default)
    {
        var gate = new BpbConsolidationGate(gateOptions);
        return gate.EvaluateTokens(baselineProvider, candidateProvider, domainSamples, anchorSamples, ct);
    }

    /// <summary>
    /// Scores corpus bits-per-byte using <see cref="TokenSurprisalScorer"/> (matching <see cref="BpbConsolidationGate"/>)
    /// so single-model pipelines can record baseline BPB before training and candidate BPB after training without
    /// double-loading model weights into VRAM/UMA.
    /// </summary>
    public static (double Bpb, long TotalBytes) ScoreCorpusBpb(
        INextTokenLogitProvider provider,
        IReadOnlyList<BpbTokenSample> samples,
        BpbGateOptions? gateOptions = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(provider);
        ArgumentNullException.ThrowIfNull(samples);

        var opts = gateOptions ?? new BpbGateOptions();
        var adaptOpts = opts.AdaptationOptions ?? OnlineAdaptationOptions.Disabled;
        var scorer = new TokenSurprisalScorer(new NeuralProbabilityProvider(provider, opts.PrecisionBits, adaptOpts));

        double totalBits = 0.0;
        long totalBytes = 0;
        for (int i = 0; i < samples.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var s = samples[i];
            if (s.Tokens.Length == 0 || s.Utf8ByteCount <= 0) continue;

            var res = scorer.ScoreTokens(s.Tokens, s.Utf8ByteCount, opts.UseBosToken, ct);
            double bits = opts.UseQuantizedBpb ? res.TotalQuantizedBits : res.TotalExactBits;
            if (!double.IsFinite(bits))
                return (double.PositiveInfinity, totalBytes + s.Utf8ByteCount);

            totalBits += bits;
            totalBytes += s.Utf8ByteCount;
        }

        double bpb = totalBytes > 0 ? totalBits / totalBytes : 0.0;
        return (bpb, totalBytes);
    }

    /// <summary>
    /// Builds a <see cref="BpbConsolidationGateReport"/> from pre-measured single-model before/after BPB scores.
    /// </summary>
    public static BpbConsolidationGateReport BuildBpbReportFromScores(
        double baseDomainBpb,
        double candDomainBpb,
        double baseAnchorBpb,
        double candAnchorBpb,
        int domainSampleCount,
        int anchorSampleCount,
        long domainBytes,
        long anchorBytes,
        TimeSpan elapsed,
        BpbGateOptions? gateOptions = null)
    {
        var opts = gateOptions ?? new BpbGateOptions();
        bool finite = double.IsFinite(baseDomainBpb) && double.IsFinite(candDomainBpb) &&
                      double.IsFinite(baseAnchorBpb) && double.IsFinite(candAnchorBpb);
        double domainGain = baseDomainBpb - candDomainBpb;
        double anchorRegression = candAnchorBpb - baseAnchorBpb;

        bool accepted;
        string reason;
        if (!finite)
        {
            accepted = false;
            reason = "REJECTED (Non-Finite Surprisal): Candidate or baseline produced non-finite bpb.";
        }
        else if (anchorRegression > opts.MaxAnchorBpbRegression)
        {
            accepted = false;
            reason = $"REJECTED (Anchor Forgetting): Anchor regression {anchorRegression:+0.0000} bpb exceeds max allowed {opts.MaxAnchorBpbRegression:F4} bpb.";
        }
        else if (domainGain < opts.MinDomainBpbImprovement)
        {
            accepted = false;
            reason = $"REJECTED (Insufficient Domain Gain): Domain bpb improvement {domainGain:+0.0000} bpb is below minimum {opts.MinDomainBpbImprovement:F4} bpb.";
        }
        else
        {
            accepted = true;
            reason = $"ACCEPTED: Domain bpb improved by {domainGain:F4} bpb with anchor delta {anchorRegression:+0.0000;-0.0000} bpb.";
        }

        return new BpbConsolidationGateReport
        {
            Accepted = accepted,
            DecisionReason = reason,
            BaselineDomainBpb = baseDomainBpb,
            CandidateDomainBpb = candDomainBpb,
            BaselineAnchorBpb = baseAnchorBpb,
            CandidateAnchorBpb = candAnchorBpb,
            DomainSampleCount = domainSampleCount,
            AnchorSampleCount = anchorSampleCount,
            DomainBytesEvaluated = domainBytes,
            AnchorBytesEvaluated = anchorBytes,
            Elapsed = elapsed
        };
    }
}

/// <summary>
/// Adapts a <see cref="GgufLoraModel"/> to <see cref="INextTokenLogitProvider"/> so
/// <see cref="BpbConsolidationGate"/> can score baseline vs. fine-tuned adapters directly inside <c>Glacier.Tune</c>.
/// </summary>
public sealed class GgufLoraModelLogitProvider : INextTokenLogitProvider
{
    private readonly GgufLoraModel _model;
    private readonly int _maxSeqLen;
    private readonly List<int> _tokens;

    public GgufLoraModelLogitProvider(GgufLoraModel model, int maxSeqLen = 512)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        _maxSeqLen = maxSeqLen;
        _tokens = new List<int>(Math.Min(maxSeqLen, 256));
    }

    public int VocabSize => _model.VocabSize;
    public int MaxSeqLen => _maxSeqLen;
    public int BosTokenId => _model.Tokenizer.BosTokenId;

    public void Reset() => _tokens.Clear();

    public void ForwardToken(int tokenId, int position, Span<float> logitsOut)
    {
        if ((uint)tokenId >= (uint)VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, $"Token ID must be in [0, {VocabSize - 1}].");
        if (logitsOut.Length < VocabSize)
            throw new ArgumentException($"Logits buffer length ({logitsOut.Length}) < VocabSize ({VocabSize}).", nameof(logitsOut));

        if (position <= 0)
            _tokens.Clear();
        else if (position < _tokens.Count)
            _tokens.RemoveRange(position, _tokens.Count - position);

        if (_tokens.Count >= _maxSeqLen)
            _tokens.RemoveAt(0);

        _tokens.Add(tokenId);
        using var logits = _model.ForwardLastTokenLogits(CollectionsMarshal.AsSpan(_tokens));
        logits.AsSpan().Slice(0, VocabSize).CopyTo(logitsOut);
    }
}
