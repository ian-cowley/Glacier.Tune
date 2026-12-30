using System;
using System.Collections.Generic;
using System.Diagnostics;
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
        int MaxSeqLen,
        int GradAccum,
        int BpbMaxTokens,
        int BpbDomainSamples,
        string Device,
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

            // Single-model load (step-0 LoRA B=0 has IsZeroDelta==true -> exact frozen base baseline)
            var swLoad = Stopwatch.StartNew();
            var loraCfg = new LoraConfig { Rank = opts.Rank, Alpha = opts.Alpha, TargetModules = ["all"] };
            using var model = GgufLoraModel.Load(cli.ModelPath!, loraCfg, cli.Device);
            swLoad.Stop();
            Console.WriteLine($"[repo-lora] model loaded in {swLoad.Elapsed.TotalMilliseconds:F0} ms (device={cli.Device}, vocab={model.VocabSize}, layers={model.LayerCount})");

            var anchorTraces = RepoToLoraPipeline.LoadAnchorTraces(cli.AnchorJsonlPath!);
            var domainTraces = new List<string>(Math.Min(corpus.Entries.Count, cli.BpbDomainSamples));
            for (int i = 0; i < corpus.Entries.Count && domainTraces.Count < cli.BpbDomainSamples; i++)
                domainTraces.Add(corpus.Entries[i].Content);

            var domainSamples = RepoToLoraPipeline.TokenizeBpbSamples(model.Tokenizer, domainTraces, cli.BpbMaxTokens);
            var anchorSamples = RepoToLoraPipeline.TokenizeBpbSamples(model.Tokenizer, anchorTraces, cli.BpbMaxTokens);
            var logitProvider = new GgufLoraModelLogitProvider(model, Math.Max(cli.BpbMaxTokens + 8, cli.MaxSeqLen));

            // 1. Pre-training baseline BPB (zero-delta base model)
            var swBpbBase = Stopwatch.StartNew();
            var (baseDomBpb, domBytes) = RepoToLoraPipeline.ScoreCorpusBpb(logitProvider, domainSamples, ct: ct);
            var (baseAncBpb, ancBytes) = RepoToLoraPipeline.ScoreCorpusBpb(logitProvider, anchorSamples, ct: ct);
            swBpbBase.Stop();
            Console.WriteLine($"[repo-lora] baseline BPB: domain={baseDomBpb:F4} ({domBytes} B) anchor={baseAncBpb:F4} ({ancBytes} B) in {swBpbBase.Elapsed.TotalMilliseconds:F0} ms");

            // Optional pre-training coding eval predictions (single model)
            IReadOnlyList<EvalExample>? evalExamples = null;
            string[]? basePreds = null;
            int[]? baseTokCounts = null;
            if (!string.IsNullOrWhiteSpace(cli.EvalJsonlPath) && File.Exists(cli.EvalJsonlPath))
            {
                evalExamples = PostTuneEvaluator.LoadExamples(cli.EvalJsonlPath, tokenizer: model.Tokenizer);
                basePreds = new string[evalExamples.Count];
                baseTokCounts = new int[evalExamples.Count];
                for (int i = 0; i < evalExamples.Count; i++)
                {
                    baseTokCounts[i] = model.Tokenizer.Encode(evalExamples[i].BasePrompt).Length;
                    basePreds[i] = PostTuneEvaluator.GenerateGreedy(model, evalExamples[i].BasePrompt, maxSeqLength: cli.MaxSeqLen);
                }
            }

            // 2. Micro-LoRA distillation (r=8..16)
            var swTrain = Stopwatch.StartNew();
            var dataset = ChatMlDataset.FromFile(corpusPath, model.Tokenizer, maxSeqLength: cli.MaxSeqLen);
            var trainArgs = new TrainingArguments
            {
                MaxSteps = cli.MaxSteps,
                BatchSize = 1,
                GradientAccumulationSteps = cli.GradAccum,
                MaxSeqLength = cli.MaxSeqLen,
                LearningRate = 2e-4f,
                Device = cli.Device,
                OutputDir = tempDir,
                LoggingSteps = 1
            };
            using (var trainer = new LoraTrainer(model, trainArgs))
            {
                trainer.Train(dataset, s => Console.WriteLine($"[repo-lora] step={s.Step} loss={s.Loss:F4} ms={s.StepDurationMs:F0} tok/s={s.TokensPerSec:F1}"));
                model.SaveAdapter(adapterPath);
            }
            swTrain.Stop();
            byte[] adapterBytes = File.ReadAllBytes(adapterPath);
            Console.WriteLine($"[repo-lora] train finished in {swTrain.Elapsed.TotalMilliseconds:F0} ms, adapter={adapterBytes.LongLength / (1024.0 * 1024.0):F2} MB ({adapterBytes.LongLength:N0} B)");

            // 3. Post-training candidate BPB + real BpbConsolidationGate decision
            var swBpbCand = Stopwatch.StartNew();
            var (candDomBpb, _) = RepoToLoraPipeline.ScoreCorpusBpb(logitProvider, domainSamples, ct: ct);
            var (candAncBpb, _) = RepoToLoraPipeline.ScoreCorpusBpb(logitProvider, anchorSamples, ct: ct);
            swBpbCand.Stop();

            var bpbReport = RepoToLoraPipeline.BuildBpbReportFromScores(
                baseDomBpb, candDomBpb, baseAncBpb, candAncBpb,
                domainSamples.Count, anchorSamples.Count, domBytes, ancBytes,
                swBpbBase.Elapsed + swBpbCand.Elapsed);
            Console.WriteLine($"[repo-lora] candidate BPB: domain={candDomBpb:F4} (gain={bpbReport.DomainBpbImprovement:+0.0000;-0.0000}) anchor={candAncBpb:F4} (delta={bpbReport.AnchorBpbRegression:+0.0000;-0.0000}) in {swBpbCand.Elapsed.TotalMilliseconds:F0} ms -> {(bpbReport.Accepted ? "PASS" : "REJECT")}");

            // 4. Optional post-training general coding eval
            EvalReport codingReport;
            if (evalExamples is not null && basePreds is not null && baseTokCounts is not null)
            {
                double sumBaseEm = 0, sumTunedEm = 0, sumBaseF1 = 0, sumTunedF1 = 0;
                long totBaseTok = 0, totTunedTok = 0;
                for (int i = 0; i < evalExamples.Count; i++)
                {
                    var ex = evalExamples[i];
                    int tunedTok = model.Tokenizer.Encode(ex.FineTunedPrompt).Length;
                    string tunedPred = PostTuneEvaluator.GenerateGreedy(model, ex.FineTunedPrompt, maxSeqLength: cli.MaxSeqLen);
                    sumBaseEm += PostTuneEvaluator.ComputeExactMatch(basePreds[i], ex.Expected);
                    sumTunedEm += PostTuneEvaluator.ComputeExactMatch(tunedPred, ex.Expected);
                    sumBaseF1 += PostTuneEvaluator.ComputeTokenF1(basePreds[i], ex.Expected);
                    sumTunedF1 += PostTuneEvaluator.ComputeTokenF1(tunedPred, ex.Expected);
                    totBaseTok += baseTokCounts[i];
                    totTunedTok += tunedTok;
                }
                double denom = Math.Max(1, evalExamples.Count);
                codingReport = new EvalReport
                {
                    TotalExamples = evalExamples.Count,
                    BaseExactMatch = sumBaseEm / denom,
                    TunedExactMatch = sumTunedEm / denom,
                    BaseF1 = sumBaseF1 / denom,
                    TunedF1 = sumTunedF1 / denom,
                    TotalBasePromptTokens = totBaseTok,
                    TotalTunedPromptTokens = totTunedTok,
                    PromptTokenReductionPercent = PostTuneEvaluator.ComputePromptTokenReductionPercent(totBaseTok, totTunedTok)
                };
            }
            else
            {
                codingReport = new EvalReport { TotalExamples = 0, BaseExactMatch = 1.0, TunedExactMatch = 1.0, BaseF1 = 1.0, TunedF1 = 1.0 };
            }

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
        int maxSeqLen = 256;
        int gradAccum = 1;
        int bpbMaxTokens = 64;
        int bpbDomainSamples = 4;
        string device = "auto";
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
                case "--max-seq-len" when i + 1 < args.Length && int.TryParse(args[++i], out int msl):
                    maxSeqLen = msl;
                    break;
                case "--grad-accum" when i + 1 < args.Length && int.TryParse(args[++i], out int ga):
                    gradAccum = ga;
                    break;
                case "--bpb-max-tokens" when i + 1 < args.Length && int.TryParse(args[++i], out int bmt):
                    bpbMaxTokens = bmt;
                    break;
                case "--bpb-domain-samples" when i + 1 < args.Length && int.TryParse(args[++i], out int bds):
                    bpbDomainSamples = bds;
                    break;
                case "--device" when i + 1 < args.Length:
                    device = args[++i];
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

        parsed = new CliArgs(repo, model, baseModelId, baseModelSha, commitSha, rank, alpha, maxSteps, maxSeqLen, gradAccum, bpbMaxTokens, bpbDomainSamples, device, evalJsonl, anchorJsonl, cacheDir, useS3, corpusOut, dryRun, showHelp);
        return true;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: glacier-repo-lora --repo <path> --base-model-id <id> [--model <gguf>] [--anchor-jsonl <path>] [--rank 8..16] [--alpha 16] [--max-steps 20] [--max-seq-len 256] [--grad-accum 1] [--bpb-max-tokens 64] [--bpb-domain-samples 4] [--device auto|metal|cpu] [--s3 | --cache-dir <dir>] [--eval-jsonl <path>] [--corpus-out <path>] [--dry-run]");
    }
}
