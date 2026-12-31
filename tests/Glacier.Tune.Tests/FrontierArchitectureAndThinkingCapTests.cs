namespace Glacier.Tune.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Inference.Gguf;
using Glacier.Tensor.Core;
using Glacier.Tune.Alignment;
using Glacier.Tune.Config;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Comprehensive verification suite for FUTURE_RESEARCH Items 2.17 (Glacier-ThinkingCap),
/// 3.1 (WhiteMatter All-to-All Cross-Layer KV Source Mixing), and 3.5 (Dory-style Elastic Latent Recurrence).
/// Includes finite-difference numerical gradient parity checks, cyclic routing tests,
/// K=1..4 matched-parameter recurrence invariants, and end-to-end ThinkingCap DPO training.
/// </summary>
public sealed unsafe class FrontierArchitectureAndThinkingCapTests
{
    private readonly ITestOutputHelper _output;

    public FrontierArchitectureAndThinkingCapTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // =========================================================================
    // 1. WhiteMatterKvMixer (Item 3.1)
    // =========================================================================

    [Fact]
    public void WhiteMatterKvMixer_Cycle0CausalDepth_And_Cycle1AllToAll_WeightsConvex()
    {
        var cfg = new WhiteMatterConfig
        {
            LayerCount = 4,
            Cycles = 2,
            Temperature = 1.0f,
            DiagonalInitBias = 2.0f,
            HeadGroups = 2
        };
        using var mixer = new WhiteMatterKvMixer(cfg);

        // Cycle 0: layer l only attends to sources 0..l
        for (int l = 0; l < 4; l++)
        {
            Assert.Equal(l + 1, mixer.GetActiveSourceCount(l, cycle: 0));
            float[] wk = mixer.ComputeMixingWeights(l, cycle: 0, isValue: false);
            Assert.Equal(cfg.HeadGroups * (l + 1), wk.Length);
            for (int g = 0; g < cfg.HeadGroups; g++)
            {
                double sum = 0.0;
                for (int j = 0; j <= l; j++)
                {
                    float w = wk[g * (l + 1) + j];
                    Assert.True(w > 0f && w <= 1f);
                    sum += w;
                }
                Assert.True(Math.Abs(sum - 1.0) < 1e-5, $"Cycle 0 weights must sum to 1, got {sum}");
            }
        }

        // Cycle 1: layer 0 can attend to all 4 depths including deeper layers j = 1,2,3
        Assert.Equal(4, mixer.GetActiveSourceCount(0, cycle: 1));
        var telem = mixer.ComputeTelemetry();
        Assert.True(telem.MeanSelfKeyWeight > 0.65, $"Expected diagonal bias to dominate at init, got {telem.MeanSelfKeyWeight:F4}");
        Assert.True(telem.MeanDeeperKeyWeight > 0.05, $"Expected non-zero deeper-layer mass in cycle 1, got {telem.MeanDeeperKeyWeight:F4}");
        Assert.True(Math.Abs(telem.MeanSelfKeyWeight + telem.MeanShallowerKeyWeight + telem.MeanDeeperKeyWeight - 1.0) < 1e-5);
        _output.WriteLine($"WhiteMatter Init Telemetry: self={telem.MeanSelfKeyWeight:F4}, shallow={telem.MeanShallowerKeyWeight:F4}, deep={telem.MeanDeeperKeyWeight:F4}, normH={telem.MeanKeyNormalizedEntropy:F4}");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void WhiteMatterKvMixer_AnalyticalBackward_MatchesFiniteDifferences(int headGroups)
    {
        const int layers = 3;
        const int seqLen = 4;
        const int kvDim = 8;

        var cfg = new WhiteMatterConfig
        {
            LayerCount = layers,
            Cycles = 2,
            Temperature = 0.85f,
            DiagonalInitBias = 1.2f,
            HeadGroups = headGroups
        };
        using var mixer = new WhiteMatterKvMixer(cfg);

        // Perturb initial logits asymmetrically so gradients are non-trivial
        var rng = new Random(1337 + headGroups);
        for (int i = 0; i < mixer.KeyMixingLogits.AsSpan().Length; i++)
        {
            mixer.KeyMixingLogits.AsSpan()[i] += (float)(rng.NextDouble() - 0.5) * 0.6f;
            mixer.ValueMixingLogits.AsSpan()[i] += (float)(rng.NextDouble() - 0.5) * 0.6f;
        }

        var srcK = new Tensor<float>[layers];
        var srcV = new Tensor<float>[layers];
        var dSrcK = new Tensor<float>[layers];
        var dSrcV = new Tensor<float>[layers];
        var upK = new Tensor<float>[layers];
        var upV = new Tensor<float>[layers];

        try
        {
            for (int l = 0; l < layers; l++)
            {
                srcK[l] = RandomTensor(seqLen, kvDim, rng);
                srcV[l] = RandomTensor(seqLen, kvDim, rng);
                dSrcK[l] = Tensor<float>.Zeros(seqLen, kvDim);
                dSrcV[l] = Tensor<float>.Zeros(seqLen, kvDim);
                upK[l] = RandomTensor(seqLen, kvDim, rng);
                upV[l] = RandomTensor(seqLen, kvDim, rng);
            }

            // Analytical forward + backward on cycle 1 (full all-to-all)
            var (mixK, mixV) = mixer.MixAllLayers(cycle: 1, srcK, srcV, saveState: true, out var cycleState);
            using (cycleState!)
            {
                mixer.BackwardCycle(upK, upV, cycleState!, dSrcK, dSrcV);
            }
            for (int l = 0; l < layers; l++) { mixK[l].Dispose(); mixV[l].Dispose(); }

            double EvalLoss()
            {
                var (mk, mv) = mixer.MixAllLayers(cycle: 1, srcK, srcV, saveState: false, out _);
                double loss = 0.0;
                for (int l = 0; l < layers; l++)
                {
                    var mkS = mk[l].AsSpan();
                    var mvS = mv[l].AsSpan();
                    var ukS = upK[l].AsSpan();
                    var uvS = upV[l].AsSpan();
                    for (int i = 0; i < mkS.Length; i++)
                    {
                        loss += (double)mkS[i] * ukS[i] + (double)mvS[i] * uvS[i];
                    }
                    mk[l].Dispose();
                    mv[l].Dispose();
                }
                return loss;
            }

            const float eps = 1e-3f;

            // Check KeyMixingLogits gradients
            var kLogits = mixer.KeyMixingLogits.AsSpan();
            var kGrad = mixer.KeyMixingLogits.Grad!.AsSpan();
            for (int i = 0; i < kLogits.Length; i++)
            {
                float orig = kLogits[i];
                kLogits[i] = orig + eps;
                double lp = EvalLoss();
                kLogits[i] = orig - eps;
                double lm = EvalLoss();
                kLogits[i] = orig;
                double numGrad = (lp - lm) / (2.0 * eps);
                Assert.True(Math.Abs(kGrad[i] - numGrad) < 2e-3,
                    $"KeyLogit[{i}] grad mismatch: analytical={kGrad[i]:F6}, numeric={numGrad:F6}");
            }

            // Check ValueMixingLogits gradients
            var vLogits = mixer.ValueMixingLogits.AsSpan();
            var vGrad = mixer.ValueMixingLogits.Grad!.AsSpan();
            for (int i = 0; i < vLogits.Length; i++)
            {
                float orig = vLogits[i];
                vLogits[i] = orig + eps;
                double lp = EvalLoss();
                vLogits[i] = orig - eps;
                double lm = EvalLoss();
                vLogits[i] = orig;
                double numGrad = (lp - lm) / (2.0 * eps);
                Assert.True(Math.Abs(vGrad[i] - numGrad) < 2e-3,
                    $"ValueLogit[{i}] grad mismatch: analytical={vGrad[i]:F6}, numeric={numGrad:F6}");
            }

            // Check source KV gradients (sample positions across all layers)
            for (int l = 0; l < layers; l++)
            {
                var sK = srcK[l].AsSpan();
                var gK = dSrcK[l].AsSpan();
                for (int idx = 0; idx < sK.Length; idx += 7)
                {
                    float orig = sK[idx];
                    sK[idx] = orig + eps;
                    double lp = EvalLoss();
                    sK[idx] = orig - eps;
                    double lm = EvalLoss();
                    sK[idx] = orig;
                    double numGrad = (lp - lm) / (2.0 * eps);
                    Assert.True(Math.Abs(gK[idx] - numGrad) < 2e-3,
                        $"dSrcK[{l}][{idx}] mismatch: analytical={gK[idx]:F6}, numeric={numGrad:F6}");
                }
            }
        }
        finally
        {
            for (int l = 0; l < layers; l++)
            {
                srcK[l]?.Dispose(); srcV[l]?.Dispose();
                dSrcK[l]?.Dispose(); dSrcV[l]?.Dispose();
                upK[l]?.Dispose(); upV[l]?.Dispose();
            }
        }
    }

    [Fact]
    public void WhiteMatterKvMixer_BinarySaveAndLoad_RoundTripBitExact()
    {
        string path = Path.Combine(Path.GetTempPath(), $"wm_test_{Guid.NewGuid():N}.wmtm");
        try
        {
            using var original = new WhiteMatterKvMixer(new WhiteMatterConfig
            {
                LayerCount = 6,
                Cycles = 3,
                Temperature = 0.75f,
                DiagonalInitBias = 1.5f,
                HeadGroups = 2,
                IterationMode = WhiteMatterIterationMode.GaussSeidelCyclic
            });
            original.KeyMixingLogits.AsSpan()[3] = -0.42f;
            original.ValueMixingLogits.AsSpan()[7] = 3.14f;
            original.Save(path);

            using var loaded = WhiteMatterKvMixer.Load(path);
            Assert.Equal(original.LayerCount, loaded.LayerCount);
            Assert.Equal(original.HeadGroups, loaded.HeadGroups);
            Assert.Equal(original.Config.Cycles, loaded.Config.Cycles);
            Assert.Equal(original.Config.Temperature, loaded.Config.Temperature);
            Assert.Equal(original.Config.IterationMode, loaded.Config.IterationMode);
            Assert.Equal(original.KeyMixingLogits.AsSpan().ToArray(), loaded.KeyMixingLogits.AsSpan().ToArray());
            Assert.Equal(original.ValueMixingLogits.AsSpan().ToArray(), loaded.ValueMixingLogits.AsSpan().ToArray());
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    // =========================================================================
    // 2. ElasticLoopedBlock (Item 3.5 — Dory-style K=1..4 Recurrence)
    // =========================================================================

    [Fact]
    public void ElasticLoopedBlock_K1To4_ZeroExtraParameters_And_ExactBpttGradients()
    {
        const int seqLen = 3;
        const int hiddenDim = 8;

        using var innerBlock = new DifferentiableLinearResidualStub(layerIndex: 0, hiddenDim: hiddenDim, seed: 42);
        int innerParamCount = innerBlock.TrainableParameters.Count;

        using var looped = new ElasticLoopedBlock(
            layerIndex: 0,
            hiddenDim: hiddenDim,
            sharedBlock: innerBlock,
            config: new ElasticLoopConfig
            {
                MaxLoops = 4,
                ActiveLoops = 4,
                UseAnchorInjection = true,
                UseResidualGate = true,
                AnchorInitLogit = -1.2f,
                ResidualGateInitLogit = 0.8f
            });

        // Parameter count is invariant across K=1..4
        int paramCountAt4 = looped.TrainableParameters.Count;
        Assert.Equal(innerParamCount + 4, paramCountAt4);
        for (int k = 1; k <= 4; k++)
        {
            looped.ActiveLoops = k;
            Assert.Equal(paramCountAt4, looped.TrainableParameters.Count);
        }

        // Exact BPTT finite-difference gradient check at K = 3
        looped.ActiveLoops = 3;
        var rng = new Random(99);
        using var x = RandomTensor(seqLen, hiddenDim, rng);
        using var dOut = RandomTensor(seqLen, hiddenDim, rng);

        ZeroAllGrads(looped.TrainableParameters);
        using var y = looped.Forward(x, seqLen, saveActivations: true, out var state, out var telemetry);
        Assert.Equal(3, telemetry.ExecutedLoops);
        Assert.Equal(3, telemetry.Steps.Count);
        Assert.False(telemetry.EarlyExited);

        using var dX = looped.Backward(dOut, state!, x, seqLen);
        state!.Dispose();

        double EvalLoss()
        {
            using var outT = looped.Forward(x, seqLen, saveActivations: false, out _, out _);
            double sum = 0.0;
            var oS = outT.AsSpan();
            var dS = dOut.AsSpan();
            for (int i = 0; i < oS.Length; i++) sum += (double)oS[i] * dS[i];
            return sum;
        }

        const float eps = 1e-3f;

        // Check dX
        for (int i = 0; i < x.AsSpan().Length; i += 3)
        {
            float orig = x.AsSpan()[i];
            x.AsSpan()[i] = orig + eps;
            double lp = EvalLoss();
            x.AsSpan()[i] = orig - eps;
            double lm = EvalLoss();
            x.AsSpan()[i] = orig;
            double num = (lp - lm) / (2.0 * eps);
            Assert.True(Math.Abs(dX.AsSpan()[i] - num) < 3e-3,
                $"dX[{i}] mismatch: analytical={dX.AsSpan()[i]:F6}, numeric={num:F6}");
        }

        // Check shared trunk weight gradient (accumulated across all K=3 loops!)
        var wS = innerBlock.Weight.AsSpan();
        var wG = innerBlock.Weight.Grad!.AsSpan();
        for (int i = 0; i < wS.Length; i += 5)
        {
            float orig = wS[i];
            wS[i] = orig + eps;
            double lp = EvalLoss();
            wS[i] = orig - eps;
            double lm = EvalLoss();
            wS[i] = orig;
            double num = (lp - lm) / (2.0 * eps);
            Assert.True(Math.Abs(wG[i] - num) < 3e-3,
                $"SharedTrunkWeight[{i}] BPTT mismatch: analytical={wG[i]:F6}, numeric={num:F6}");
        }

        // Check AnchorLogits (k=1,2) and ResidualGateLogits (k=0,1,2)
        for (int k = 1; k < 3; k++)
        {
            float orig = looped.AnchorLogits.AsSpan()[k];
            looped.AnchorLogits.AsSpan()[k] = orig + eps;
            double lp = EvalLoss();
            looped.AnchorLogits.AsSpan()[k] = orig - eps;
            double lm = EvalLoss();
            looped.AnchorLogits.AsSpan()[k] = orig;
            double num = (lp - lm) / (2.0 * eps);
            Assert.True(Math.Abs(looped.AnchorLogits.Grad!.AsSpan()[k] - num) < 3e-3,
                $"AnchorLogit[{k}] grad mismatch: analytical={looped.AnchorLogits.Grad!.AsSpan()[k]:F6}, numeric={num:F6}");
        }

        for (int k = 0; k < 3; k++)
        {
            float orig = looped.ResidualGateLogits.AsSpan()[k];
            looped.ResidualGateLogits.AsSpan()[k] = orig + eps;
            double lp = EvalLoss();
            looped.ResidualGateLogits.AsSpan()[k] = orig - eps;
            double lm = EvalLoss();
            looped.ResidualGateLogits.AsSpan()[k] = orig;
            double num = (lp - lm) / (2.0 * eps);
            Assert.True(Math.Abs(looped.ResidualGateLogits.Grad!.AsSpan()[k] - num) < 3e-3,
                $"ResidualGateLogit[{k}] grad mismatch: analytical={looped.ResidualGateLogits.Grad!.AsSpan()[k]:F6}, numeric={num:F6}");
        }
    }

    [Fact]
    public void ElasticLoopedBlock_DynamicEarlyExit_HaltsInInference_UnrollsInTraining()
    {
        using var inner = new DifferentiableLinearResidualStub(0, 8, seed: 7);
        using var looped = new ElasticLoopedBlock(0, 8, inner, new ElasticLoopConfig
        {
            MaxLoops = 4,
            ActiveLoops = 4,
            ExitBiasInit = 3.0f, // sigmoid(3) ~= 0.952 > 0.85 threshold -> halts on loop 1 in inference
            ExitThreshold = 0.85f,
            EnableDynamicEarlyExit = true
        });

        using var x = RandomTensor(2, 8, new Random(5));

        using var yInf = looped.Forward(x, 2, saveActivations: false, out var infState, out var infTelem);
        Assert.Null(infState);
        Assert.True(infTelem.EarlyExited);
        Assert.Equal(1, infTelem.ExecutedLoops);
        Assert.Equal(1, infTelem.RecommendedExitLoop);

        using var yTrain = looped.Forward(x, 2, saveActivations: true, out var trainState, out var trainTelem);
        Assert.NotNull(trainState);
        Assert.False(trainTelem.EarlyExited);
        Assert.Equal(4, trainTelem.ExecutedLoops);
        trainState!.Dispose();
    }

    [Fact]
    public void ElasticLoopedBlock_ExitSupervisionLossAndBackward_MatchesFiniteDifferences()
    {
        const int seqLen = 3;
        const int hiddenDim = 6;
        using var inner = new DifferentiableLinearResidualStub(0, hiddenDim, seed: 11);
        using var looped = new ElasticLoopedBlock(0, hiddenDim, inner, new ElasticLoopConfig
        {
            MaxLoops = 4,
            ActiveLoops = 3,
            ExitBiasInit = -0.3f
        });

        var rng = new Random(123);
        for (int d = 0; d < hiddenDim; d++)
            looped.ExitWeight.AsSpan()[d] = (float)(rng.NextDouble() * 0.6 - 0.3);
        using var x = RandomTensor(seqLen, hiddenDim, rng);

        ZeroAllGrads(looped.TrainableParameters);
        using var y = looped.Forward(x, seqLen, saveActivations: true, out var state, out _);
        float loss = looped.ComputeExitSupervisionLossAndBackward(state!, targetExitLoop: 2, lossWeight: 0.75f);
        Assert.True(float.IsFinite(loss) && loss > 0f);
        state!.Dispose();

        double EvalExitLoss()
        {
            using var o = looped.Forward(x, seqLen, saveActivations: true, out var st, out _);
            double l = looped.ComputeExitSupervisionLossAndBackward(st!, targetExitLoop: 2, lossWeight: 0.75f);
            st!.Dispose();
            return l;
        }

        // Snapshot analytical gradients before numerical perturbation calls ComputeExitSupervisionLossAndBackward
        float[] analW = looped.ExitWeight.Grad!.AsSpan().ToArray();
        float[] analB = looped.ExitBias.Grad!.AsSpan().ToArray();
        const float eps = 1e-3f;

        for (int d = 0; d < hiddenDim; d++)
        {
            float orig = looped.ExitWeight.AsSpan()[d];
            looped.ExitWeight.AsSpan()[d] = orig + eps;
            double lp = EvalExitLoss();
            looped.ExitWeight.AsSpan()[d] = orig - eps;
            double lm = EvalExitLoss();
            looped.ExitWeight.AsSpan()[d] = orig;
            double num = (lp - lm) / (2.0 * eps);
            Assert.True(Math.Abs(analW[d] - num) < 2e-3, $"ExitWeight[{d}] grad mismatch: {analW[d]:F6} vs {num:F6}");
        }

        for (int k = 0; k < 3; k++)
        {
            float orig = looped.ExitBias.AsSpan()[k];
            looped.ExitBias.AsSpan()[k] = orig + eps;
            double lp = EvalExitLoss();
            looped.ExitBias.AsSpan()[k] = orig - eps;
            double lm = EvalExitLoss();
            looped.ExitBias.AsSpan()[k] = orig;
            double num = (lp - lm) / (2.0 * eps);
            Assert.True(Math.Abs(analB[k] - num) < 2e-3, $"ExitBias[{k}] grad mismatch: {analB[k]:F6} vs {num:F6}");
        }
    }

    [Fact]
    public void ThinkingCapPipeline_PromptOpenedThink_And_AotJsonRoundTrip()
    {
        // Qwen3 chat template often ends prompt with "<think>\n", so completion begins directly with reasoning text
        string promptOpened = "3*4=12; +5=17.\n</think>\nFINAL_ANSWER: 17";
        var analysis = ThinkingCapPipeline.AnalyzeTrace(promptOpened);
        Assert.True(analysis.HasThinkBlock);
        Assert.Equal("3*4=12; +5=17.", analysis.ThinkText);
        Assert.Equal("FINAL_ANSWER: 17", analysis.FinalAnswer);
        Assert.False(analysis.IsOverthinkingLoop);

        var sample = new ThinkingCapBenchmarkSample("ev_01", "math", "Compute 3*4+5", "17");
        string json = System.Text.Json.JsonSerializer.Serialize(sample, ThinkingCapJsonContext.Default.ThinkingCapBenchmarkSample);
        var roundTrip = System.Text.Json.JsonSerializer.Deserialize(json, ThinkingCapJsonContext.Default.ThinkingCapBenchmarkSample);
        Assert.Equal(sample, roundTrip);
    }

    // =========================================================================
    // 3. Glacier-ThinkingCap Anti-Overthinking Pipeline (Item 2.17)
    // =========================================================================

    [Fact]
    public void ThinkingCapPipeline_DetectsLoops_BuildsDpoPairs_And_TrainsDpoMarginPositive()
    {
        string concise = "<think>\n7 * 13 = 91. Add 9 -> 100.\n</think>\n100";
        string rambling = "<think>\n" + ThinkingCapPipeline.SynthesizeOverthinkingTrace("7 * 13 = 91. Add 9 -> 100.", "100", loopCycles: 3) + "\n</think>\n100";

        var conciseAnalysis = ThinkingCapPipeline.AnalyzeTrace(concise);
        var ramblingAnalysis = ThinkingCapPipeline.AnalyzeTrace(rambling);

        Assert.True(conciseAnalysis.HasThinkBlock);
        Assert.False(conciseAnalysis.IsOverthinkingLoop);
        Assert.Equal("100", conciseAnalysis.FinalAnswer);

        Assert.True(ramblingAnalysis.HasThinkBlock);
        Assert.True(ramblingAnalysis.IsOverthinkingLoop);
        Assert.True(ramblingAnalysis.LoopTriggerCount >= 3);
        Assert.True(ramblingAnalysis.EstimatedThinkTokens > conciseAnalysis.EstimatedThinkTokens * 4);

        // Verify A/B report math
        var report = ThinkingCapPipeline.EvaluateConditions("Baseline", new Dictionary<string, IReadOnlyList<ThinkingCapObservation>>
        {
            ["Baseline"] = [new ThinkingCapObservation("t1", rambling, LatencyMs: 420.0, IsCorrect: true)],
            ["ThinkingCap-LoRA"] = [new ThinkingCapObservation("t1", concise, LatencyMs: 95.0, IsCorrect: true)]
        });
        Assert.Equal(2, report.Conditions.Count);
        Assert.True(report.Conditions[1].ThinkTokenReductionVsBaselinePercent > 75.0);
        Assert.Equal(100.0, report.Conditions[1].AccuracyPercent);
        Assert.Equal(0.0, report.Conditions[1].OverthinkingLoopRatePercent);

        // Verify JSONL persistence roundtrip + SimulateReasoningBudgetCap
        var pair = ThinkingCapPipeline.CreateAntiOverthinkingPair(
            prompt: "Compute 7 * 13 + 9.",
            conciseThinkSteps: "7*13=91; +9=100.",
            finalAnswer: "100",
            ramblingThinkTrace: ThinkingCapPipeline.SynthesizeOverthinkingTrace("7*13=91; +9=100.", "100", loopCycles: 2),
            includeDraftSystemDirective: true);

        string jsonlPath = Path.Combine(Path.GetTempPath(), $"thinkingcap_dpo_{Guid.NewGuid():N}.jsonl");
        try
        {
            ThinkingCapPipeline.WritePreferencePairsJsonl(jsonlPath, [pair]);
            var loadedPairs = DpoDataset.LoadJsonl(jsonlPath);
            Assert.Single(loadedPairs);
            Assert.Equal(pair.Chosen, loadedPairs[0].Chosen);
            Assert.Equal(pair.Rejected, loadedPairs[0].Rejected);
            Assert.NotNull(loadedPairs[0].PromptMessages);
            Assert.Equal(2, loadedPairs[0].PromptMessages!.Count);
        }
        finally
        {
            if (File.Exists(jsonlPath)) File.Delete(jsonlPath);
        }

        string capped = ThinkingCapPipeline.SimulateReasoningBudgetCap(rambling, maxReasoningTokens: 16);
        var cappedAnalysis = ThinkingCapPipeline.AnalyzeTrace(capped);
        Assert.True(cappedAnalysis.EstimatedThinkTokens < ramblingAnalysis.EstimatedThinkTokens);
        Assert.Equal("100", cappedAnalysis.FinalAnswer);

        // End-to-end ThinkingCap DPO+RPO training on SyntheticGgufFixture verifies real positive margin shift
        using var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
            layerCount: 2, hiddenDim: 32, ffnDim: 64, nHeadsQ: 2, nHeadsKv: 1, vocabSize: 64, rank: 4, alpha: 8f, weightType: GgufType.F32);
        using var model = fixture.CreateLoraModel(new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 }, device: "cpu");

        // Chosen = concise completion (6 tokens); Rejected = looping completion (14 tokens with repeated motif)
        var tokenized = new[]
        {
            new TokenizedPreferencePair(
                ChosenInputIds: [1, 4, 8, 12, 15, 19, 22, 2],
                ChosenLabels: [-100, -100, -100, 12, 15, 19, 22, 2],
                RejectedInputIds: [1, 4, 8, 12, 30, 31, 32, 30, 31, 32, 30, 31, 19, 22, 2],
                RejectedLabels: [-100, -100, -100, 12, 30, 31, 32, 30, 31, 32, 30, 31, 19, 22, 2])
        };

        using var trainer = new DpoTrainer(model, new DpoTrainingArguments
        {
            Beta = 0.25,
            LearningRate = 1e-2f,
            WarmupRatio = 0.0f,
            SftAnchorWeight = 0.15,
            Epochs = 6,
            OutputDir = string.Empty
        });

        var steps = trainer.Train(tokenized);
        Assert.Equal(6, steps.Count);
        Assert.True(steps[^1].RewardMargin > steps[0].RewardMargin,
            $"Expected ThinkingCap DPO reward margin to increase: step0={steps[0].RewardMargin:F4}, final={steps[^1].RewardMargin:F4}");
        _output.WriteLine($"ThinkingCap DPO margin: {steps[0].RewardMargin:F4} -> {steps[^1].RewardMargin:F4}, acc={steps[^1].RewardAccuracy:P0}");
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private static Tensor<float> RandomTensor(int rows, int cols, Random rng)
    {
        var t = new Tensor<float>(rows, cols);
        var s = t.AsSpan();
        for (int i = 0; i < s.Length; i++) s[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.5f;
        return t;
    }

    private static void ZeroAllGrads(IReadOnlyList<Tensor<float>> parameters)
    {
        for (int i = 0; i < parameters.Count; i++)
        {
            parameters[i].Grad?.AsSpan().Clear();
        }
    }

    /// <summary>
    /// Self-contained differentiable linear residual block <c>y = x + tanh(x * W)</c> used to validate
    /// exact multi-loop BPTT through <see cref="ElasticLoopedBlock"/> against numerical finite differences.
    /// </summary>
    private sealed class DifferentiableLinearResidualStub : ITuneBlock
    {
        private readonly int _layerIndex;
        private readonly int _hiddenDim;
        private readonly Tensor<float> _weight;
        private readonly List<Tensor<float>> _params;

        public int LayerIndex => _layerIndex;
        public Tensor<float> Weight => _weight;
        public IReadOnlyList<Tensor<float>> TrainableParameters => _params;

        public DifferentiableLinearResidualStub(int layerIndex, int hiddenDim, int seed)
        {
            _layerIndex = layerIndex;
            _hiddenDim = hiddenDim;
            _weight = new Tensor<float>(hiddenDim, hiddenDim);
            var rng = new Random(seed);
            var s = _weight.AsSpan();
            for (int i = 0; i < s.Length; i++) s[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.25f;
            _weight.RequiresGrad = true;
            _weight.Grad = Tensor<float>.Zeros(hiddenDim, hiddenDim);
            _params = [_weight];
        }

        private sealed class State(Tensor<float> preAct) : IDisposable
        {
            public Tensor<float> PreAct { get; } = preAct;
            public void Dispose() => PreAct.Dispose();
        }

        public Tensor<float> Forward(Tensor<float> x, int seqLen, bool saveActivations, out IDisposable? state)
        {
            var pre = new Tensor<float>(seqLen, _hiddenDim);
            var outT = new Tensor<float>(seqLen, _hiddenDim);
            var xs = x.AsSpan();
            var ws = _weight.AsSpan();
            var ps = pre.AsSpan();
            var os = outT.AsSpan();

            for (int t = 0; t < seqLen; t++)
            {
                for (int o = 0; o < _hiddenDim; o++)
                {
                    float acc = 0f;
                    for (int i = 0; i < _hiddenDim; i++)
                    {
                        acc += xs[t * _hiddenDim + i] * ws[i * _hiddenDim + o];
                    }
                    ps[t * _hiddenDim + o] = acc;
                    os[t * _hiddenDim + o] = xs[t * _hiddenDim + o] + MathF.Tanh(acc);
                }
            }

            if (saveActivations)
            {
                state = new State(pre);
            }
            else
            {
                pre.Dispose();
                state = null;
            }
            return outT;
        }

        public Tensor<float> Backward(Tensor<float> dOutput, IDisposable state, Tensor<float> xInput, int seqLen, AutogradScratchWorkspace? workspace = null)
        {
            var st = (State)state;
            var dX = dOutput.Clone();
            var dOutS = dOutput.AsSpan();
            var ps = st.PreAct.AsSpan();
            var xs = xInput.AsSpan();
            var ws = _weight.AsSpan();
            var wgs = _weight.Grad!.AsSpan();
            var dXs = dX.AsSpan();

            for (int t = 0; t < seqLen; t++)
            {
                for (int o = 0; o < _hiddenDim; o++)
                {
                    float th = MathF.Tanh(ps[t * _hiddenDim + o]);
                    float dPre = dOutS[t * _hiddenDim + o] * (1.0f - th * th);
                    for (int i = 0; i < _hiddenDim; i++)
                    {
                        wgs[i * _hiddenDim + o] += xs[t * _hiddenDim + i] * dPre;
                        dXs[t * _hiddenDim + i] += dPre * ws[i * _hiddenDim + o];
                    }
                }
            }

            return dX;
        }

        public void ConnectGpuWeights(Glacier.Tune.Gpu.GpuLoraEngine engine) { }
        public LoraAdapter? FindAdapter(string projectionName) => null;
        public int CountEnabledTensors() => 0;
        public void WriteAdapterTensors(BinaryWriter bw) { }
        public void WriteManifestEntries(StreamWriter writer) { }
        public void Dispose() => _weight.Dispose();
    }
}
