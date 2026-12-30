using System;
using System.IO;
using System.Threading.Tasks;
using Glacier.Tune.ContextToWeights;
using Glacier.Tune.Evaluation;
using Xunit;

namespace Glacier.Tune.Tests;

public sealed class RepoToLoraPipelineTests
{
    private static BpbConsolidationGateReport MakeBpb(bool accepted, double gain = 0.05) => new()
    {
        Accepted = accepted,
        DecisionReason = accepted ? "ACCEPTED" : "REJECTED (Anchor Forgetting)",
        BaselineDomainBpb = 1.5,
        CandidateDomainBpb = 1.5 - gain,
        BaselineAnchorBpb = 1.4,
        CandidateAnchorBpb = 1.41,
        DomainSampleCount = 4,
        AnchorSampleCount = 4,
        DomainBytesEvaluated = 1024,
        AnchorBytesEvaluated = 1024,
        Elapsed = TimeSpan.FromMilliseconds(5)
    };

    private static EvalReport MakeEval(double baseEm, double tunedEm) => new()
    {
        TotalExamples = 100,
        BaseExactMatch = baseEm,
        TunedExactMatch = tunedEm,
        BaseF1 = baseEm,
        TunedF1 = tunedEm
    };

    [Fact]
    public async Task RunAsync_PromotesValidCandidate_ThenServesCacheHit()
    {
        string repoDir = Directory.CreateTempSubdirectory("glacier_repolora_repo_").FullName;
        string cacheDir = Directory.CreateTempSubdirectory("glacier_repolora_cache_").FullName;
        try
        {
            File.WriteAllText(Path.Combine(repoDir, "AGENTS.md"), "Follow strict Native AOT rules.");
            var pipeline = new RepoToLoraPipeline(new LocalDiskAdapterCache(cacheDir));
            var opts = new RepoToLoraOptions
            {
                RepoRoot = repoDir,
                BaseModelId = "gemma4-e4b",
                RepoCommitShaOverride = "11223344",
                Rank = 8,
                Alpha = 16f
            };

            int distillCalls = 0;
            var first = await pipeline.RunAsync(opts, (corpus, _, _) =>
            {
                distillCalls++;
                Assert.True(corpus.FilesIncluded >= 1);
                return Task.FromResult(new RepoLoraCandidate([1, 2, 3, 4], 8, 16f, MakeBpb(true), MakeEval(0.80, 0.80)));
            });

            Assert.True(first.Promoted);
            Assert.False(first.CacheHit);
            Assert.Equal(1, distillCalls);

            // Second call MUST hit cache without invoking distillAndEval again
            var second = await pipeline.RunAsync(opts, (_, _, _) =>
            {
                distillCalls++;
                throw new InvalidOperationException("Should not retrain on cache hit.");
            });

            Assert.True(second.Promoted);
            Assert.True(second.CacheHit);
            Assert.Equal(1, distillCalls);
            Assert.Equal(first.CacheKey, second.CacheKey);
        }
        finally
        {
            Directory.Delete(repoDir, recursive: true);
            Directory.Delete(cacheDir, recursive: true);
        }
    }

    [Fact]
    public async Task RunAsync_RejectsGeneralCodingRegressionOver1Percent_BpbFail_SizeOverflow_AndBadRank()
    {
        string repoDir = Directory.CreateTempSubdirectory("glacier_repolora_rej_").FullName;
        string cacheDir = Directory.CreateTempSubdirectory("glacier_repolora_rej_cache_").FullName;
        try
        {
            File.WriteAllText(Path.Combine(repoDir, "AGENTS.md"), "Convention rules.");
            var pipeline = new RepoToLoraPipeline(new LocalDiskAdapterCache(cacheDir));
            var opts = new RepoToLoraOptions
            {
                RepoRoot = repoDir,
                BaseModelId = "gemma4-e4b",
                RepoCommitShaOverride = "aabbccdd",
                Rank = 16,
                Alpha = 32f
            };

            // General coding accuracy drops 2% (> 1% limit)
            var regRes = await pipeline.RunAsync(opts, (_, _, _) =>
                Task.FromResult(new RepoLoraCandidate([1, 2], 16, 32f, MakeBpb(true), MakeEval(0.80, 0.78))));
            Assert.False(regRes.Promoted);
            Assert.Contains("General Coding Regression", regRes.DecisionReason);

            // BPB consolidation gate rejects
            var bpbRes = await pipeline.RunAsync(opts, (_, _, _) =>
                Task.FromResult(new RepoLoraCandidate([1, 2], 16, 32f, MakeBpb(false), MakeEval(0.80, 0.80))));
            Assert.False(bpbRes.Promoted);
            Assert.Contains("BPB Gate", bpbRes.DecisionReason);

            // Size budget exceeded (> MaxAdapterBytes)
            var bigOpts = new RepoToLoraOptions
            {
                RepoRoot = repoDir,
                BaseModelId = "gemma4-e4b",
                RepoCommitShaOverride = "eeff0011",
                Rank = 8,
                Alpha = 16f,
                MaxAdapterBytes = 4
            };
            var sizeRes = await pipeline.RunAsync(bigOpts, (_, _, _) =>
                Task.FromResult(new RepoLoraCandidate([1, 2, 3, 4, 5], 8, 16f, MakeBpb(true), MakeEval(0.80, 0.81))));
            Assert.False(sizeRes.Promoted);
            Assert.Contains("Size Budget", sizeRes.DecisionReason);

            // Rank outside r=8..16 rejected
            var badRankOpts = new RepoToLoraOptions
            {
                RepoRoot = repoDir,
                BaseModelId = "gemma4-e4b",
                Rank = 4,
                Alpha = 8f
            };
            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
                pipeline.RunAsync(badRankOpts, (_, _, _) => throw new Exception()));
        }
        finally
        {
            Directory.Delete(repoDir, recursive: true);
            Directory.Delete(cacheDir, recursive: true);
        }
    }
}
