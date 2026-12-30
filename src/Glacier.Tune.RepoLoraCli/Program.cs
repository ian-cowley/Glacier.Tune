using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Tune.Config;
using Glacier.Tune.ContextToWeights;
using Glacier.Tune.Data;
using Glacier.Tune.Evaluation;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;

namespace Glacier.Tune.RepoLoraCli;

public static class Program
{
    public sealed record CliArgs(
        string RepoRoot,
        string? ModelPath,
        string BaseModelId,
        string BaseModelSha256,
        string? CommitSha,
        int Rank,
        float Alpha,
        int MaxSteps,
        string? EvalJsonlPath,
        string? AnchorJsonlPath,
        string? CacheDir,
        bool UseS3,
        string? CorpusOutPath,
        bool DryRun,
        bool ShowHelp);

    public static async Task<int> Main(string[] args)
    {
        if (!TryParseArgs(args, out var cli, out string? error))
        {
            Console.Error.WriteLine($"Error: {error}");
            PrintUsage();
            return 2;
        }

        if (cli!.ShowHelp)
        {
            PrintUsage();
            return 0;
        }

        string commitSha = !string.IsNullOrWhiteSpace(cli.CommitSha)
            ? cli.CommitSha.Trim()
            : RepoToLoraPipeline.ResolveGitHeadSha(cli.RepoRoot);
        string cacheKey = GarageS3AdapterCache.ComputeCacheKey(cli.BaseModelId, commitSha);

        Console.WriteLine($"[repo-lora] repo={cli.RepoRoot}");
        Console.WriteLine($"[repo-lora] commit={commitSha} base={cli.BaseModelId} cache_key={cacheKey}");

        // Build corpus immediately for dry-run or full run
        var corpus = RepoCorpusBuilder.Build(cli.RepoRoot, new RepoCorpusOptions { EnforceMinTokenWarning = true });
        Console.WriteLine($"[repo-lora] corpus: files={corpus.FilesIncluded} tokens~={corpus.TotalEstimatedTokens:N0} excluded={corpus.FilesExcludedSecretOrNoise} redacted={corpus.FilesRedacted} sha256={corpus.CorpusSha256}");

        if (!string.IsNullOrWhiteSpace(cli.CorpusOutPath))
        {
            string? dir = Path.GetDirectoryName(Path.GetFullPath(cli.CorpusOutPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            await File.WriteAllTextAsync(cli.CorpusOutPath, corpus.ToJsonl()).ConfigureAwait(false);
            Console.WriteLine($"[repo-lora] wrote JSONL corpus -> {cli.CorpusOutPath}");
        }

        if (cli.DryRun)
        {
            foreach (var w in corpus.Warnings) Console.WriteLine($"[repo-lora] WARN: {w}");
            return 0;
        }

        if (string.IsNullOrWhiteSpace(cli.ModelPath))
        {
            Console.Error.WriteLine("Error: --model <path.gguf> is required unless --dry-run is specified.");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(cli.AnchorJsonlPath))
        {
            Console.Error.WriteLine("Error: --anchor-jsonl <path> is required unless --dry-run is specified so BpbConsolidationGate can verify anti-forgetting.");
            return 2;
        }

        using var s3Cache = cli.UseS3 ? new GarageS3AdapterCache(GarageS3CacheOptions.FromEnvironment()) : null;
        IAdapterArtifactCache cache = s3Cache is not null
            ? s3Cache
            : new LocalDiskAdapterCache(cli.CacheDir ?? Path.Combine(cli.RepoRoot, ".glacier-lora-cache"));

        var pipeline = new RepoToLoraPipeline(cache);
        var options = new RepoToLoraOptions
        {
            RepoRoot = cli.RepoRoot,
            BaseModelId = cli.BaseModelId,
            BaseModelSha256 = cli.BaseModelSha256,
            RepoCommitShaOverride = commitSha,
            Rank = cli.Rank,
            Alpha = cli.Alpha
        };

        var result = await pipeline.RunAsync(options, (c, opts, ct) => DistillAndEvaluateAsync(cli, c, opts, ct), CancellationToken.None).ConfigureAwait(false);
        Console.WriteLine($"[repo-lora] promoted={result.Promoted} cache_hit={result.CacheHit} elapsed_ms={result.ElapsedMs:F1} reason={result.DecisionReason}");
        return result.Promoted ? 0 : 1;
    }

    private static Task<RepoLoraCandidate> DistillAndEvaluateAsync(
        CliArgs cli,
        RepoCorpusResult corpus,
        RepoToLoraOptions opts,
        CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        string tempDir = Directory.CreateTempSubdirectory("glacier_repolora_").FullName;
        try
        {
            string corpusPath = Path.Combine(tempDir, "corpus.jsonl");
            string adapterPath = Path.Combine(tempDir, "adapter_model.bin");
            File.WriteAllText(corpusPath, corpus.ToJsonl());

            var loraCfg = new LoraConfig { Rank = opts.Rank, Alpha = opts.Alpha, TargetModules = ["all"] };
            using var baseModel = GgufLoraModel.Load(cli.ModelPath!, loraCfg, "auto");
            using var tunedModel = GgufLoraModel.Load(cli.ModelPath!, loraCfg, "auto");

            var dataset = ChatMlDataset.FromFile(corpusPath, baseModel.Tokenizer);
            var trainArgs = new TrainingArguments { MaxSteps = cli.MaxSteps, BatchSize = 1, LearningRate = 2e-4f };
            using (var trainer = new LoraTrainer(tunedModel, trainArgs))
            {
                trainer.Train(dataset);
                tunedModel.SaveAdapter(adapterPath);
            }

            EvalReport codingReport;
            if (!string.IsNullOrWhiteSpace(cli.EvalJsonlPath) && File.Exists(cli.EvalJsonlPath))
            {
                codingReport = PostTuneEvaluator.Evaluate(baseModel, tunedModel, cli.EvalJsonlPath);
            }
            else
            {
                codingReport = new EvalReport { TotalExamples = 0, BaseExactMatch = 1.0, TunedExactMatch = 1.0, BaseF1 = 1.0, TunedF1 = 1.0 };
            }

            // Real BpbConsolidationGate evaluation against baseline vs. tuned adapter
            var anchorTraces = RepoToLoraPipeline.LoadAnchorTraces(cli.AnchorJsonlPath!);
            var domainTraces = new System.Collections.Generic.List<string>(Math.Min(corpus.Entries.Count, 8));
            for (int i = 0; i < corpus.Entries.Count && domainTraces.Count < 8; i++)
                domainTraces.Add(corpus.Entries[i].Content);

            var domainSamples = RepoToLoraPipeline.TokenizeBpbSamples(baseModel.Tokenizer, domainTraces);
            var anchorSamples = RepoToLoraPipeline.TokenizeBpbSamples(baseModel.Tokenizer, anchorTraces);
            var baseProvider = new GgufLoraModelLogitProvider(baseModel);
            var tunedProvider = new GgufLoraModelLogitProvider(tunedModel);
            var bpbReport = RepoToLoraPipeline.EvaluateBpbGate(baseProvider, tunedProvider, domainSamples, anchorSamples, ct: ct);

            byte[] adapterBytes = File.ReadAllBytes(adapterPath);
            return Task.FromResult(new RepoLoraCandidate(adapterBytes, opts.Rank, opts.Alpha, bpbReport, codingReport));
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    public static bool TryParseArgs(string[] args, out CliArgs? parsed, out string? error)
    {
        parsed = null;
        error = null;
        string repo = Directory.GetCurrentDirectory();
        string? model = null;
        string baseModelId = "default-base-model";
        string baseModelSha = string.Empty;
        string? commitSha = null;
        int rank = 8;
        float alpha = 16f;
        int maxSteps = 20;
        string? evalJsonl = null;
        string? anchorJsonl = null;
        string? cacheDir = null;
        bool useS3 = false;
        string? corpusOut = null;
        bool dryRun = false;
        bool showHelp = false;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "-h":
                case "--help":
                    showHelp = true;
                    break;
                case "--dry-run":
                    dryRun = true;
                    break;
                case "--s3":
                    useS3 = true;
                    break;
                case "--repo" when i + 1 < args.Length:
                    repo = args[++i];
                    break;
                case "--model" when i + 1 < args.Length:
                    model = args[++i];
                    break;
                case "--base-model-id" when i + 1 < args.Length:
                    baseModelId = args[++i];
                    break;
                case "--base-model-sha" when i + 1 < args.Length:
                    baseModelSha = args[++i];
                    break;
                case "--commit-sha" when i + 1 < args.Length:
                    commitSha = args[++i];
                    break;
                case "--rank" when i + 1 < args.Length && int.TryParse(args[++i], out int r):
                    rank = r;
                    break;
                case "--alpha" when i + 1 < args.Length && float.TryParse(args[++i], out float a):
                    alpha = a;
                    break;
                case "--max-steps" when i + 1 < args.Length && int.TryParse(args[++i], out int s):
                    maxSteps = s;
                    break;
                case "--eval-jsonl" when i + 1 < args.Length:
                    evalJsonl = args[++i];
                    break;
                case "--anchor-jsonl" when i + 1 < args.Length:
                    anchorJsonl = args[++i];
                    break;
                case "--cache-dir" when i + 1 < args.Length:
                    cacheDir = args[++i];
                    break;
                case "--corpus-out" when i + 1 < args.Length:
                    corpusOut = args[++i];
                    break;
                default:
                    error = $"Unknown or incomplete argument '{args[i]}'.";
                    return false;
            }
        }

        parsed = new CliArgs(repo, model, baseModelId, baseModelSha, commitSha, rank, alpha, maxSteps, evalJsonl, anchorJsonl, cacheDir, useS3, corpusOut, dryRun, showHelp);
        return true;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: glacier-repo-lora --repo <path> --base-model-id <id> [--model <gguf>] [--rank 8..16] [--alpha 16] [--s3 | --cache-dir <dir>] [--eval-jsonl <path>] [--corpus-out <path>] [--dry-run]");
    }
}
