// <copyright file="MetalTuneBackendTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Tensor.Compute;
using Glacier.Tune.Config;
using Glacier.Tune.Data;
using Glacier.Tune.Gpu;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class MetalTuneBackendTests
{
    private readonly ITestOutputHelper _output;

    public MetalTuneBackendTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void NonAppleIsolation_AndEnumSurface_AreValid()
    {
        Assert.Equal(3, (int)GpuLoraBackend.Metal);
        Assert.Equal(GpuTarget.Metal, GgufLoraModel.ResolveTarget("metal"));
        Assert.Equal(GpuTarget.Metal, GgufLoraModel.ResolveTarget("apple"));
        Assert.Equal(19, MetalLoraKernels.KernelNames.Length);
        Assert.Equal(12, GpuLoraEngine.ExtraMetalKernelNames.Length);
        Assert.Contains("gemm_f32_batch", MetalLoraKernels.MslSource);
        Assert.Contains("ce_write_grad", MetalLoraKernels.MslSource);
        Assert.Contains("gemm_q6_k_batch", GpuLoraEngine.ExtraMetalMslSource);
        Assert.Contains("tune_attn_causal_gqa_bwd_dk_dv", GpuLoraEngine.ExtraMetalMslSource);
        Assert.DoesNotContain("double ", MetalLoraKernels.MslSource);
        Assert.DoesNotContain("double ", GpuLoraEngine.ExtraMetalMslSource);

        if (!OperatingSystem.IsMacOS())
        {
            Assert.False(MetalLoraKernels.IsAvailable);
            Assert.False(GpuLoraEngine.IsMetalSupported);
            Assert.Throws<PlatformNotSupportedException>(() => new MetalLoraKernels());

            using var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
                layerCount: 1, hiddenDim: 32, ffnDim: 64, nHeadsQ: 2, nHeadsKv: 1, vocabSize: 32, rank: 4, alpha: 8f, weightType: GgufType.F32);
            Assert.Throws<PlatformNotSupportedException>(() => fixture.CreateLoraModel(device: "metal"));
        }
    }

    [Theory]
    [Trait("Hardware", "Metal")]
    [InlineData(GgufType.F32, 64, 128, 64, false)]
    [InlineData(GgufType.Q8_0, 64, 128, 64, true)]
    [InlineData(GgufType.Q4_0, 64, 128, 4608, false)]  // Multi-tile vocab (> 4096) resident CE on Metal 4!
    [InlineData(GgufType.Q4_K, 256, 512, 64, true)]    // Super-block Q4_K + trained Gate/Up/Down + checkpointing!
    public void MetalHardware_DenseLlamaQwen_FullForwardLossAndBackward_MatchesCpuParity(
        GgufType quantType,
        int hiddenDim,
        int ffnDim,
        int vocabSize,
        bool checkpointActivations)
    {
        if (!GpuLoraEngine.IsMetalSupported)
        {
            _output.WriteLine("Skipping live Metal dense model parity test on non-macOS host.");
            return;
        }

        int nHeadsQ = hiddenDim >= 256 ? 4 : 2;
        int nHeadsKv = hiddenDim >= 256 ? 2 : 1;

        using var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
            layerCount: 2,
            hiddenDim: hiddenDim,
            ffnDim: ffnDim,
            nHeadsQ: nHeadsQ,
            nHeadsKv: nHeadsKv,
            vocabSize: vocabSize,
            rank: 8,
            alpha: 16f,
            weightType: quantType,
            zeroMeanWeights: true);

        int[] inputTokens = [1, 5, 9, 13, 17, 21];
        int[] targetTokens = [-100, 9, 13, 17, 21, vocabSize - 3];

        float lossCpu;
        float evalCpu;
        float[] cpuLogitsArr;
        List<float[]> cpuGrads = [];
        using (var cpuModel = fixture.CreateLoraModel(new LoraConfig { Rank = 8, Alpha = 16f, Seed = 101 }, device: "cpu"))
        {
            Assert.False(cpuModel.IsGpuAccelerated);
            PopulateDeterministicAdapters(cpuModel, seed: 4242, scale: 0.05f);
            using var logits = cpuModel.ForwardLogits(inputTokens);
            cpuLogitsArr = logits.AsSpan().ToArray();
            evalCpu = cpuModel.EvaluateLoss(inputTokens, targetTokens);
            lossCpu = cpuModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations);
            foreach (var p in cpuModel.TrainableParameters)
            {
                cpuGrads.Add(p.Grad!.AsSpan().ToArray());
            }
        }

        float lossMetal;
        float evalMetal;
        float[] metalLogitsArr;
        List<float[]> metalGrads = [];
        using (var metalModel = fixture.CreateLoraModel(new LoraConfig { Rank = 8, Alpha = 16f, Seed = 101 }, device: "metal"))
        {
            Assert.True(metalModel.IsGpuAccelerated);
            Assert.Equal(GpuTarget.Metal, metalModel.Target);
            Assert.True(GpuLoraEngine.Current!.IsMetal);
            PopulateDeterministicAdapters(metalModel, seed: 4242, scale: 0.05f);
            using var logits = metalModel.ForwardLogits(inputTokens);
            metalLogitsArr = logits.AsSpan().ToArray();
            evalMetal = metalModel.EvaluateLoss(inputTokens, targetTokens);
            lossMetal = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations);
            foreach (var p in metalModel.TrainableParameters)
            {
                metalGrads.Add(p.Grad!.AsSpan().ToArray());
            }
        }

        double logitCos = ComputeCosineSimilarity(cpuLogitsArr, metalLogitsArr, out float logitMaxDiff);
        double minGradCos = ComputeMinGradCosine(cpuGrads, metalGrads, out float gradMaxDiff);
        _output.WriteLine($"[METAL PARITY Dense {quantType,-4} ckpt={checkpointActivations}] logitCos={logitCos:F7} (maxDiff={logitMaxDiff:E3}) | evalDiff={MathF.Abs(evalCpu - evalMetal):E3} | lossDiff={MathF.Abs(lossCpu - lossMetal):E3} | minGradCos={minGradCos:F7} (maxDiff={gradMaxDiff:E3})");

        Assert.True(logitCos >= 0.9999, $"Dense {quantType} logit cosine {logitCos:F7} < 0.9999");
        Assert.True(MathF.Abs(evalCpu - evalMetal) < 2e-4f, $"Dense {quantType} eval loss mismatch: CPU={evalCpu}, Metal={evalMetal}");
        Assert.True(MathF.Abs(lossCpu - lossMetal) < 2e-4f, $"Dense {quantType} loss mismatch: CPU={lossCpu}, Metal={lossMetal}");
        Assert.True(minGradCos >= 0.9998, $"Dense {quantType} grad cosine {minGradCos:F7} < 0.9998");
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_Lfm3Hybrid_ForwardBackwardSftAndDpo_MatchesCpuParity()
    {
        if (!GpuLoraEngine.IsMetalSupported)
        {
            _output.WriteLine("Skipping live Metal LFM3 parity test on non-macOS host.");
            return;
        }

        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierMetalLfm3_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string ggufPath = Path.Combine(tempDir, "lfm3_q4_0.gguf");
            Lfm3TuneTests.WriteSyntheticLfm3Gguf(ggufPath, new Lfm3TuneTests.Lfm3Spec
            {
                HiddenDim = 64,
                FfnDim = 128,
                HeadCount = 4,
                HeadCountKv = 2,
                HeadDim = 16,
                LCache = 5,
                SlidingWindow = 4,
                UseQ4_0 = true,
                UseSandwichNorms = true,
                Seed = 2026
            });

            int[] inputTokens = [1, 5, 9, 13, 17, 21, 25, 29];
            int[] targetTokens = [-100, -100, 13, 17, 21, 25, 29, 3];

            float lossCpu;
            float[] cpuLogits;
            List<float[]> cpuGrads = [];
            using (var cpuModel = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 77 }, device: "cpu"))
            {
                PopulateDeterministicAdapters(cpuModel, seed: 8080, scale: 0.04f);
                using var logits = cpuModel.ForwardLogits(inputTokens);
                cpuLogits = logits.AsSpan().ToArray();
                lossCpu = cpuModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: false);
                foreach (var p in cpuModel.TrainableParameters) cpuGrads.Add(p.Grad!.AsSpan().ToArray());
            }

            float lossMetal;
            float[] metalLogits;
            List<float[]> metalGrads = [];
            using (var metalModel = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 77 }, device: "metal"))
            {
                Assert.True(metalModel.IsGpuAccelerated);
                Assert.Equal(GpuTarget.Metal, metalModel.Target);
                Assert.True(metalModel.ShortConvBlocks.Count > 0);

                PopulateDeterministicAdapters(metalModel, seed: 8080, scale: 0.04f);
                using var logits = metalModel.ForwardLogits(inputTokens);
                metalLogits = logits.AsSpan().ToArray();
                lossMetal = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: false);
                foreach (var p in metalModel.TrainableParameters) metalGrads.Add(p.Grad!.AsSpan().ToArray());

                // Multi-step SFT convergence check on Metal
                var opt = new StatefulAdamW(metalModel.TrainableParameters, lr: 5e-3f);
                float firstLoss = lossMetal;
                float lastLoss = firstLoss;
                for (int step = 0; step < 5; step++)
                {
                    opt.Step();
                    opt.ZeroGrad();
                    lastLoss = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: false);
                }
                Assert.True(lastLoss < firstLoss, $"LFM3 Metal SFT loss did not drop: {firstLoss:F4} -> {lastLoss:F4}");

                // DPO step check on Metal
                int[] rejectedTargets = [-100, -100, 14, 18, 22, 26, 30, 4];
                var dpoPairs = new List<TokenizedPreferencePair>
                {
                    new(inputTokens, targetTokens, inputTokens, rejectedTargets)
                };
                using var dpo = new DpoTrainer(metalModel, new DpoTrainingArguments
                {
                    Epochs = 1,
                    MaxSteps = 2,
                    LearningRate = 1e-3f,
                    OutputDir = Path.Combine(tempDir, "dpo_out")
                });
                var dpoSteps = dpo.Train(dpoPairs);
                Assert.True(dpoSteps.Count >= 1 && double.IsFinite(dpoSteps[^1].Loss));
            }

            double logitCos = ComputeCosineSimilarity(cpuLogits, metalLogits, out float logitMaxDiff);
            double minGradCos = ComputeMinGradCosine(cpuGrads, metalGrads, out float gradMaxDiff);
            _output.WriteLine($"[METAL PARITY LFM3 Q4_0] logitCos={logitCos:F7} (maxDiff={logitMaxDiff:E3}) | lossDiff={MathF.Abs(lossCpu - lossMetal):E3} | minGradCos={minGradCos:F7} (maxDiff={gradMaxDiff:E3})");

            Assert.True(logitCos >= 0.9999, $"LFM3 logit cosine {logitCos:F7} < 0.9999");
            Assert.True(MathF.Abs(lossCpu - lossMetal) < 2e-4f, $"LFM3 loss diff: CPU={lossCpu}, Metal={lossMetal}");
            Assert.True(minGradCos >= 0.9995, $"LFM3 grad cosine {minGradCos:F7} < 0.9995");
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_Gemma4Dense_ForwardBackwardSftAndDpo_MatchesCpuParity()
    {
        if (!GpuLoraEngine.IsMetalSupported)
        {
            _output.WriteLine("Skipping live Metal Gemma 4 Dense parity test on non-macOS host.");
            return;
        }

        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierMetalGemma4_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string ggufPath = Path.Combine(tempDir, "gemma4_dense_q4_0.gguf");
            Gemma4DenseTuneTests.WriteSyntheticGemma4DenseGguf(ggufPath, new Gemma4DenseTuneTests.Gemma4DenseSpec
            {
                HiddenDim = 64,
                FfnDim = 128,
                HeadCount = 4,
                HeadCountKvSwa = 2,
                HeadCountKvGlobal = 1,
                HeadDimSwa = 16,
                HeadDimGlobal = 32,
                SlidingWindow = 4,
                PleDim = 32,
                FinalLogitSoftcapping = 30.0f,
                UseQ4_0 = true,
                Seed = 4040
            });

            int[] inputTokens = [1, 5, 9, 13, 17, 21, 25, 29];
            int[] targetTokens = [-100, -100, 13, 17, 21, 25, 29, 3];

            float lossCpu;
            float[] cpuLogits;
            List<float[]> cpuGrads = [];
            using (var cpuModel = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 88 }, device: "cpu"))
            {
                PopulateDeterministicAdapters(cpuModel, seed: 9090, scale: 0.04f);
                using var logits = cpuModel.ForwardLogits(inputTokens);
                cpuLogits = logits.AsSpan().ToArray();
                lossCpu = cpuModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: false);
                foreach (var p in cpuModel.TrainableParameters) cpuGrads.Add(p.Grad!.AsSpan().ToArray());
            }

            float lossMetal;
            float[] metalLogits;
            List<float[]> metalGrads = [];
            using (var metalModel = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 88 }, device: "metal"))
            {
                Assert.True(metalModel.IsGpuAccelerated);
                Assert.Equal(GpuTarget.Metal, metalModel.Target);
                Assert.Equal(4, metalModel.Gemma4Blocks.Count);

                PopulateDeterministicAdapters(metalModel, seed: 9090, scale: 0.04f);
                using var logits = metalModel.ForwardLogits(inputTokens);
                metalLogits = logits.AsSpan().ToArray();
                lossMetal = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: false);
                foreach (var p in metalModel.TrainableParameters) metalGrads.Add(p.Grad!.AsSpan().ToArray());

                // Multi-step SFT convergence check on Metal
                var opt = new StatefulAdamW(metalModel.TrainableParameters, lr: 5e-3f);
                float firstLoss = lossMetal;
                float lastLoss = firstLoss;
                for (int step = 0; step < 5; step++)
                {
                    opt.Step();
                    opt.ZeroGrad();
                    lastLoss = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: false);
                }
                Assert.True(lastLoss < firstLoss, $"Gemma 4 Dense Metal SFT loss did not drop: {firstLoss:F4} -> {lastLoss:F4}");

                // DPO step check on Metal
                int[] rejectedTargets = [-100, -100, 14, 18, 22, 26, 30, 4];
                var dpoPairs = new List<TokenizedPreferencePair>
                {
                    new(inputTokens, targetTokens, inputTokens, rejectedTargets)
                };
                using var dpo = new DpoTrainer(metalModel, new DpoTrainingArguments
                {
                    Epochs = 1,
                    MaxSteps = 2,
                    LearningRate = 1e-3f,
                    OutputDir = Path.Combine(tempDir, "dpo_out")
                });
                var dpoSteps = dpo.Train(dpoPairs);
                Assert.True(dpoSteps.Count >= 1 && double.IsFinite(dpoSteps[^1].Loss));
            }

            double logitCos = ComputeCosineSimilarity(cpuLogits, metalLogits, out float logitMaxDiff);
            double minGradCos = ComputeMinGradCosine(cpuGrads, metalGrads, out float gradMaxDiff);
            _output.WriteLine($"[METAL PARITY Gemma4 Q4_0] logitCos={logitCos:F7} (maxDiff={logitMaxDiff:E3}) | lossDiff={MathF.Abs(lossCpu - lossMetal):E3} | minGradCos={minGradCos:F7} (maxDiff={gradMaxDiff:E3})");

            Assert.True(logitCos >= 0.9999, $"Gemma 4 logit cosine {logitCos:F7} < 0.9999");
            Assert.True(MathF.Abs(lossCpu - lossMetal) < 2e-4f, $"Gemma 4 loss diff: CPU={lossCpu}, Metal={lossMetal}");
            Assert.True(minGradCos >= 0.9995, $"Gemma 4 grad cosine {minGradCos:F7} < 0.9995");
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    [Trait("Hardware", "MetalRealModels")]
    public void MetalHardware_RealLfm3_1_7B_ForwardBackwardParity_AndMultiStepSft()
    {
        if (!GpuLoraEngine.IsMetalSupported)
        {
            _output.WriteLine("Skipping real LFM3-1.7B Metal test on non-macOS host.");
            return;
        }

        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string modelPath = Path.Combine(home, "models", "lfm3", "LFM3-1.7B-QAD-Q4_0.gguf");
        if (!File.Exists(modelPath))
        {
            _output.WriteLine($"Skipping real LFM3-1.7B Metal test: model not found at {modelPath}");
            return;
        }

        var loraCfg = new LoraConfig
        {
            Rank = 8,
            Alpha = 16f,
            TargetModules = ["q_proj", "k_proj", "v_proj", "o_proj", "shortconv.in_proj", "shortconv.out_proj", "gate_proj", "up_proj", "down_proj"],
            Seed = 42
        };

        int[] inputTokens;
        int[] targetTokens;
        float[] cpuLogits;
        float cpuLoss;
        List<float[]> cpuGrads = [];

        using (var cpuModel = GgufLoraModel.Load(modelPath, loraCfg, device: "cpu"))
        {
            int[] encoded = cpuModel.Tokenizer.Encode("<|im_start|>user\nWrite a C# function to compute Fibonacci numbers.\n<|im_end|>\n<|im_start|>assistant\npublic static int Fib(int n) => n <= 1 ? n : Fib(n - 1) + Fib(n - 2);\n<|im_end|>");
            int seqLen = Math.Min(32, encoded.Length - 1);
            inputTokens = encoded.Take(seqLen).ToArray();
            targetTokens = new int[seqLen];
            for (int t = 0; t < seqLen; t++)
            {
                targetTokens[t] = t < seqLen / 2 ? ChatMlDataset.IgnoreIndex : encoded[t + 1];
            }

            PopulateDeterministicAdapters(cpuModel, seed: 31415, scale: 0.005f);
            using var logits = cpuModel.ForwardLastTokenLogits(inputTokens);
            cpuLogits = logits.AsSpan().ToArray();
            cpuLoss = cpuModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: true);
            foreach (var p in cpuModel.TrainableParameters)
            {
                cpuGrads.Add(p.Grad!.AsSpan().ToArray());
            }
        }

        using var metalModel = GgufLoraModel.Load(modelPath, loraCfg, device: "metal");
        Assert.True(metalModel.IsGpuAccelerated);
        Assert.Equal(GpuTarget.Metal, metalModel.Target);
        Assert.True(GpuLoraEngine.Current!.IsMetal);

        PopulateDeterministicAdapters(metalModel, seed: 31415, scale: 0.005f);
        using var metalLogitsTensor = metalModel.ForwardLastTokenLogits(inputTokens);
        float[] metalLogits = metalLogitsTensor.AsSpan().ToArray();

        double logitCos = ComputeCosineSimilarity(cpuLogits, metalLogits, out float logitMaxDiff);
        int cpuTop1 = ArgMax(cpuLogits);
        int metalTop1 = ArgMax(metalLogits);

        float metalLoss = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: true);
        List<float[]> metalGrads = [];
        foreach (var p in metalModel.TrainableParameters)
        {
            metalGrads.Add(p.Grad!.AsSpan().ToArray());
        }

        double minGradCos = ComputeMinGradCosine(cpuGrads, metalGrads, out float gradMaxDiff);
        _output.WriteLine($"[METAL REAL LFM3-1.7B] Device={GpuLoraEngine.Current.DeviceName} | top1={metalTop1} (cpu={cpuTop1}) | logitCos={logitCos:F7} (maxDiff={logitMaxDiff:E3}) | loss={metalLoss:F6} vs cpu={cpuLoss:F6} | minGradCos={minGradCos:F7} (maxDiff={gradMaxDiff:E3})");

        Assert.Equal(cpuTop1, metalTop1);
        Assert.True(logitCos >= 0.9999, $"Real LFM3-1.7B logit cosine {logitCos:F7} < 0.9999");
        Assert.True(MathF.Abs(cpuLoss - metalLoss) < 1e-3f, $"Real LFM3-1.7B loss mismatch: CPU={cpuLoss}, Metal={metalLoss}");
        Assert.True(minGradCos >= 0.9995, $"Real LFM3-1.7B grad cosine {minGradCos:F7} < 0.9995");

        // Real multi-step SFT loss drop + tok/s benchmark on M6 Metal 4
        var opt = new StatefulAdamW(metalModel.TrainableParameters, lr: 5e-4f);
        float initialLoss = metalLoss;
        float finalLoss = initialLoss;
        const int benchSteps = 5;
        var sw = Stopwatch.StartNew();
        for (int step = 0; step < benchSteps; step++)
        {
            opt.Step();
            opt.ZeroGrad();
            finalLoss = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: true);
        }
        sw.Stop();
        double tokPerSec = (benchSteps * inputTokens.Length) / sw.Elapsed.TotalSeconds;
        _output.WriteLine($"[METAL REAL LFM3-1.7B SFT] {benchSteps} steps (seqLen={inputTokens.Length}): loss {initialLoss:F4} -> {finalLoss:F4} | {sw.Elapsed.TotalSeconds:F2}s | {tokPerSec:F2} tok/s");
        Assert.True(finalLoss < initialLoss, $"Real LFM3-1.7B SFT loss did not drop: {initialLoss:F4} -> {finalLoss:F4}");
    }

    [Fact]
    [Trait("Hardware", "MetalRealModels")]
    public void MetalHardware_RealGemma4_E4B_ForwardBackwardParity_AndMultiStepSft()
    {
        if (!GpuLoraEngine.IsMetalSupported)
        {
            _output.WriteLine("Skipping real Gemma 4 E4B Metal test on non-macOS host.");
            return;
        }

        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string modelPath = Path.Combine(home, "models", "gemma4_qat", "gemma-4-E4B_q4_0-it.gguf");
        if (!File.Exists(modelPath))
        {
            _output.WriteLine($"Skipping real Gemma 4 E4B Metal test: model not found at {modelPath}");
            return;
        }

        var loraCfg = new LoraConfig
        {
            Rank = 4,
            Alpha = 8f,
            TargetModules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            Seed = 42
        };

        int[] inputTokens;
        int[] targetTokens;
        float[] cpuLogits;
        float cpuLoss;
        List<float[]> cpuGrads = [];

        using (var cpuModel = GgufLoraModel.Load(modelPath, loraCfg, device: "cpu"))
        {
            int[] encoded = cpuModel.Tokenizer.Encode("<|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\nThe capital of France is Paris.<turn|>");
            int seqLen = Math.Min(24, encoded.Length - 1);
            inputTokens = encoded.Take(seqLen).ToArray();
            targetTokens = new int[seqLen];
            for (int t = 0; t < seqLen; t++)
            {
                targetTokens[t] = t < seqLen / 2 ? ChatMlDataset.IgnoreIndex : encoded[t + 1];
            }

            PopulateDeterministicAdapters(cpuModel, seed: 27182, scale: 0.005f);
            using var logits = cpuModel.ForwardLastTokenLogits(inputTokens);
            cpuLogits = logits.AsSpan().ToArray();
            cpuLoss = cpuModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: true);
            foreach (var p in cpuModel.TrainableParameters)
            {
                cpuGrads.Add(p.Grad!.AsSpan().ToArray());
            }
        }

        using var metalModel = GgufLoraModel.Load(modelPath, loraCfg, device: "metal");
        Assert.True(metalModel.IsGpuAccelerated);
        Assert.Equal(GpuTarget.Metal, metalModel.Target);
        Assert.True(GpuLoraEngine.Current!.IsMetal);

        PopulateDeterministicAdapters(metalModel, seed: 27182, scale: 0.005f);
        using var metalLogitsTensor = metalModel.ForwardLastTokenLogits(inputTokens);
        float[] metalLogits = metalLogitsTensor.AsSpan().ToArray();

        double logitCos = ComputeCosineSimilarity(cpuLogits, metalLogits, out float logitMaxDiff);
        int cpuTop1 = ArgMax(cpuLogits);
        int metalTop1 = ArgMax(metalLogits);

        float metalLoss = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: true);
        List<float[]> metalGrads = [];
        foreach (var p in metalModel.TrainableParameters)
        {
            metalGrads.Add(p.Grad!.AsSpan().ToArray());
        }

        double minGradCos = ComputeMinGradCosine(cpuGrads, metalGrads, out float gradMaxDiff);
        _output.WriteLine($"[METAL REAL Gemma4-E4B] Device={GpuLoraEngine.Current.DeviceName} | top1={metalTop1} (cpu={cpuTop1}) | logitCos={logitCos:F7} (maxDiff={logitMaxDiff:E3}) | loss={metalLoss:F6} vs cpu={cpuLoss:F6} | minGradCos={minGradCos:F7} (maxDiff={gradMaxDiff:E3})");

        Assert.Equal(cpuTop1, metalTop1);
        Assert.True(logitCos >= 0.9999, $"Real Gemma 4 E4B logit cosine {logitCos:F7} < 0.9999");
        Assert.True(MathF.Abs(cpuLoss - metalLoss) < 1e-3f, $"Real Gemma 4 E4B loss mismatch: CPU={cpuLoss}, Metal={metalLoss}");
        Assert.True(minGradCos >= 0.9995, $"Real Gemma 4 E4B grad cosine {minGradCos:F7} < 0.9995");

        // Real multi-step SFT loss drop + tok/s benchmark on M6 Metal 4
        var opt = new StatefulAdamW(metalModel.TrainableParameters, lr: 5e-4f);
        float initialLoss = metalLoss;
        float finalLoss = initialLoss;
        const int benchSteps = 5;
        var sw = Stopwatch.StartNew();
        for (int step = 0; step < benchSteps; step++)
        {
            opt.Step();
            opt.ZeroGrad();
            finalLoss = metalModel.ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations: true);
        }
        sw.Stop();
        double tokPerSec = (benchSteps * inputTokens.Length) / sw.Elapsed.TotalSeconds;
        _output.WriteLine($"[METAL REAL Gemma4-E4B SFT] {benchSteps} steps (seqLen={inputTokens.Length}): loss {initialLoss:F4} -> {finalLoss:F4} | {sw.Elapsed.TotalSeconds:F2}s | {tokPerSec:F2} tok/s");
        Assert.True(finalLoss < initialLoss, $"Real Gemma 4 E4B SFT loss did not drop: {initialLoss:F4} -> {finalLoss:F4}");
    }

    private static void PopulateDeterministicAdapters(GgufLoraModel model, int seed, float scale)
    {
        var rng = new Random(seed);
        foreach (var p in model.TrainableParameters)
        {
            var span = p.AsSpan();
            for (int i = 0; i < span.Length; i++)
            {
                span[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            }
        }
    }

    private static int ArgMax(ReadOnlySpan<float> arr)
    {
        int best = 0;
        for (int i = 1; i < arr.Length; i++)
            if (arr[i] > arr[best]) best = i;
        return best;
    }

    private static double ComputeCosineSimilarity(float[] expected, float[] actual, out float maxAbsDiff)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0.0, normE = 0.0, normA = 0.0;
        maxAbsDiff = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"Non-finite output at index {i}: {actual[i]}");
            float diff = MathF.Abs(expected[i] - actual[i]);
            if (diff > maxAbsDiff) maxAbsDiff = diff;
            dot += (double)expected[i] * actual[i];
            normE += (double)expected[i] * expected[i];
            normA += (double)actual[i] * actual[i];
        }
        double denom = Math.Sqrt(normE) * Math.Sqrt(normA);
        return denom > 0.0 ? dot / denom : (maxAbsDiff < 1e-6f ? 1.0 : 0.0);
    }

    private static double ComputeMinGradCosine(List<float[]> expectedList, List<float[]> actualList, out float maxAbsDiff)
    {
        Assert.Equal(expectedList.Count, actualList.Count);
        double minCos = 1.0;
        maxAbsDiff = 0f;
        for (int p = 0; p < expectedList.Count; p++)
        {
            float[] e = expectedList[p];
            float[] a = actualList[p];
            double dot = 0.0, normE = 0.0, normA = 0.0;
            for (int i = 0; i < e.Length; i++)
            {
                Assert.True(float.IsFinite(a[i]), $"Non-finite grad at param {p}[{i}]: {a[i]}");
                float diff = MathF.Abs(e[i] - a[i]);
                if (diff > maxAbsDiff) maxAbsDiff = diff;
                dot += (double)e[i] * a[i];
                normE += (double)e[i] * e[i];
                normA += (double)a[i] * a[i];
            }
            if (normE > 1e-10 && normA > 1e-10)
            {
                double cos = dot / (Math.Sqrt(normE) * Math.Sqrt(normA));
                if (cos < minCos) minCos = cos;
            }
        }
        return minCos;
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_All19Kernels_MatchCpuReferenceParity()
    {
        if (!MetalLoraKernels.IsAvailable)
        {
            _output.WriteLine("Skipping live Metal hardware parity test on non-macOS host.");
            return;
        }

        using var metal = new MetalLoraKernels();
        _output.WriteLine($"[METAL] Device={metal.DeviceName}, Family={metal.HighestSupportedFamily}, SimdWidth={metal.SimdWidth}, Kernels={metal.KernelCount}");
        Assert.Equal(19, metal.KernelCount);
        Assert.Equal(32, metal.SimdWidth);

        TestGemmF32Batch(metal);
        TestGemmQ4_0Batch(metal);
        TestGemmQ4KBwd(metal);
        TestGemmQ6KBwd(metal);
        TestGemmQ8_0Bwd(metal);
        TestGemmQ4_0Bwd(metal);
        TestGemmF32Bwd(metal);
        TestRmsNormBwd(metal);
        TestResAddOut(metal);
        TestScaleBuf(metal);
        TestLoraSuite(metal);
        TestCrossEntropySuite(metal);
    }

    private void TestGemmF32Batch(MetalLoraKernels metal)
    {
        var rng = new Random(101);
        int k = 64, m = 24, b = 11;
        float[] x = RandFloats(rng, b * k, -0.5f, 0.5f);
        float[] w = RandFloats(rng, m * k, -0.5f, 0.5f);
        float[] bias = RandFloats(rng, m, -0.2f, 0.2f);
        float[] resInit = RandFloats(rng, b * m, -0.1f, 0.1f);
        float[] cpuY = new float[b * m];
        float[] cpuRes = (float[])resInit.Clone();

        for (int t = 0; t < b; t++)
        {
            for (int r = 0; r < m; r++)
            {
                float acc = bias[r];
                for (int c = 0; c < k; c++) acc += x[t * k + c] * w[r * k + c];
                cpuY[t * m + r] = acc;
                cpuRes[t * m + r] += acc;
            }
        }

        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bW = metal.CreateSharedBuffer<float>(w);
        IntPtr bBias = metal.CreateSharedBuffer<float>(bias);
        IntPtr bRes = metal.CreateSharedBuffer<float>(resInit);
        IntPtr bY = metal.CreateSharedBuffer((nuint)(b * m * sizeof(float)));
        try
        {
            metal.DispatchGemmF32Batch(bY, bX, bW, k, m, b, bBias, bRes);
            float[] gpuY = metal.ReadSharedBuffer<float>(bY, b * m);
            float[] gpuRes = metal.ReadSharedBuffer<float>(bRes, b * m);
            VerifyParity("gemm_f32_batch", cpuY, gpuY, 1e-4f, 0.9995);
            VerifyParity("gemm_f32_batch.residual", cpuRes, gpuRes, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bW);
            metal.ReleaseBuffer(bBias);
            metal.ReleaseBuffer(bRes);
            metal.ReleaseBuffer(bY);
        }
    }

    private void TestGemmQ4_0Batch(MetalLoraKernels metal)
    {
        var rng = new Random(102);
        int k = 64, m = 20, b = 10;
        byte[] wBytes = MakeQ4_0Weights(rng, m, k);
        float[] wDeq = DequantQ4_0(wBytes, m, k);
        float[] x = RandFloats(rng, b * k, -0.5f, 0.5f);
        float[] bias = RandFloats(rng, m, -0.1f, 0.1f);
        float[] cpuY = new float[b * m];

        for (int t = 0; t < b; t++)
        {
            for (int r = 0; r < m; r++)
            {
                float acc = bias[r];
                for (int c = 0; c < k; c++) acc += x[t * k + c] * wDeq[r * k + c];
                cpuY[t * m + r] = acc;
            }
        }

        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bW = metal.CreateSharedBuffer<byte>(wBytes);
        IntPtr bBias = metal.CreateSharedBuffer<float>(bias);
        IntPtr bY = metal.CreateSharedBuffer((nuint)(b * m * sizeof(float)));
        try
        {
            metal.DispatchGemmQ4_0Batch(bY, bX, bW, k, m, b, bBias);
            float[] gpuY = metal.ReadSharedBuffer<float>(bY, b * m);
            VerifyParity("gemm_q4_0_batch", cpuY, gpuY, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bW);
            metal.ReleaseBuffer(bBias);
            metal.ReleaseBuffer(bY);
        }
    }

    private void TestGemmQ4KBwd(MetalLoraKernels metal)
    {
        var rng = new Random(103);
        int k = 256, m = 24, b = 11;
        byte[] wBytes = MakeQ4KWeights(rng, m, k);
        float[] wDeq = DequantQ4K(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q4_k_bwd", GgufType.Q4_K, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmQ6KBwd(MetalLoraKernels metal)
    {
        var rng = new Random(104);
        int k = 256, m = 24, b = 11;
        byte[] wBytes = MakeQ6KWeights(rng, m, k);
        float[] wDeq = DequantQ6K(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q6_k_bwd", GgufType.Q6_K, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmQ8_0Bwd(MetalLoraKernels metal)
    {
        var rng = new Random(105);
        int k = 160, m = 22, b = 10;
        byte[] wBytes = MakeQ8_0Weights(rng, m, k);
        float[] wDeq = DequantQ8_0(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q8_0_bwd", GgufType.Q8_0, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmQ4_0Bwd(MetalLoraKernels metal)
    {
        var rng = new Random(106);
        int k = 160, m = 22, b = 10;
        byte[] wBytes = MakeQ4_0Weights(rng, m, k);
        float[] wDeq = DequantQ4_0(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q4_0_bwd", GgufType.Q4_0, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmF32Bwd(MetalLoraKernels metal)
    {
        var rng = new Random(107);
        int k = 160, m = 22, b = 10;
        float[] wDeq = RandFloats(rng, m * k, -0.4f, 0.4f);
        byte[] wBytes = MemoryMarshal.AsBytes(wDeq.AsSpan()).ToArray();
        RunGemmBwdTest(metal, "gemm_f32_bwd", GgufType.F32, wBytes, wDeq, k, m, b, rng);
    }

    private void RunGemmBwdTest(
        MetalLoraKernels metal, string name, GgufType type,
        byte[] wBytes, float[] wDeq, int k, int m, int b, Random rng)
    {
        float[] dxInit = RandFloats(rng, b * k, -0.1f, 0.1f);
        float[] dY = RandFloats(rng, b * m, -0.5f, 0.5f);
        float[] cpuDX = (float[])dxInit.Clone();

        for (int t = 0; t < b; t++)
        {
            for (int r = 0; r < m; r++)
            {
                float dy = dY[t * m + r];
                for (int c = 0; c < k; c++)
                {
                    cpuDX[t * k + c] += dy * wDeq[r * k + c];
                }
            }
        }

        IntPtr bDX = metal.CreateSharedBuffer<float>(dxInit);
        IntPtr bDY = metal.CreateSharedBuffer<float>(dY);
        IntPtr bW = metal.CreateSharedBuffer<byte>(wBytes);
        try
        {
            metal.DispatchGemmBwd(type, bDX, bDY, bW, k, m, b);
            float[] gpuDX = metal.ReadSharedBuffer<float>(bDX, b * k);
            VerifyParity(name, cpuDX, gpuDX, 2e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bDX);
            metal.ReleaseBuffer(bDY);
            metal.ReleaseBuffer(bW);
        }
    }

    private void TestRmsNormBwd(MetalLoraKernels metal)
    {
        var rng = new Random(108);
        int seq = 7, dim = 300;
        float eps = 1e-5f;
        float[] x = RandFloats(rng, seq * dim, -1.0f, 1.0f);
        float[] dOut = RandFloats(rng, seq * dim, -1.0f, 1.0f);
        float[] w = RandFloats(rng, dim, 0.5f, 1.5f);
        float[] cpuDX = new float[seq * dim];

        for (int t = 0; t < seq; t++)
        {
            int off = t * dim;
            float sumSq = 0f, sumDot = 0f;
            for (int i = 0; i < dim; i++)
            {
                float xv = x[off + i];
                float dy = dOut[off + i] * w[i];
                sumSq += xv * xv;
                sumDot += dy * xv;
            }
            float invRms = 1.0f / MathF.Sqrt(sumSq / dim + eps);
            float scale2 = sumDot * invRms * invRms * invRms / dim;
            for (int i = 0; i < dim; i++)
            {
                cpuDX[off + i] = (dOut[off + i] * w[i]) * invRms - x[off + i] * scale2;
            }
        }

        IntPtr bDOut = metal.CreateSharedBuffer<float>(dOut);
        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bW = metal.CreateSharedBuffer<float>(w);
        IntPtr bDX = metal.CreateSharedBuffer((nuint)(seq * dim * sizeof(float)));
        try
        {
            metal.DispatchRmsNormBwd(bDOut, bX, bW, bDX, seq, dim, eps);
            float[] gpuDX = metal.ReadSharedBuffer<float>(bDX, seq * dim);
            VerifyParity("rmsnorm_bwd", cpuDX, gpuDX, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bDOut);
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bW);
            metal.ReleaseBuffer(bDX);
        }
    }

    private void TestResAddOut(MetalLoraKernels metal)
    {
        var rng = new Random(109);
        int n = 513;
        float[] a = RandFloats(rng, n, -10f, 10f);
        float[] b = RandFloats(rng, n, -10f, 10f);
        float[] cpu = new float[n];
        for (int i = 0; i < n; i++) cpu[i] = a[i] + b[i];

        IntPtr bA = metal.CreateSharedBuffer<float>(a);
        IntPtr bB = metal.CreateSharedBuffer<float>(b);
        IntPtr bDst = metal.CreateSharedBuffer((nuint)(n * sizeof(float)));
        try
        {
            metal.DispatchResAddOut(bDst, bA, bB, n);
            float[] gpu = metal.ReadSharedBuffer<float>(bDst, n);
            VerifyParity("res_add_out", cpu, gpu, 1e-6f, 0.99999);
        }
        finally
        {
            metal.ReleaseBuffer(bA);
            metal.ReleaseBuffer(bB);
            metal.ReleaseBuffer(bDst);
        }
    }

    private void TestScaleBuf(MetalLoraKernels metal)
    {
        var rng = new Random(110);
        int n = 513;
        float scale = -0.375f;
        float[] init = RandFloats(rng, n, -5f, 5f);
        float[] cpu = new float[n];
        for (int i = 0; i < n; i++) cpu[i] = init[i] * scale;

        IntPtr bBuf = metal.CreateSharedBuffer<float>(init);
        try
        {
            metal.DispatchScaleBuf(bBuf, scale, n);
            float[] gpu = metal.ReadSharedBuffer<float>(bBuf, n);
            VerifyParity("scale_buf", cpu, gpu, 1e-6f, 0.99999);
        }
        finally
        {
            metal.ReleaseBuffer(bBuf);
        }
    }

    private void TestLoraSuite(MetalLoraKernels metal)
    {
        var rng = new Random(111);
        int seq = 9, inF = 64, outF = 48, rank = 16;
        float scaling = 2.0f;

        float[] x = RandFloats(rng, seq * inF, -0.5f, 0.5f);
        float[] a = RandFloats(rng, inF * rank, -0.3f, 0.3f);
        float[] b = RandFloats(rng, rank * outF, -0.3f, 0.3f);
        float[] yInit = RandFloats(rng, seq * outF, -0.2f, 0.2f);
        float[] dY = RandFloats(rng, seq * outF, -0.5f, 0.5f);
        float[] gradBInit = RandFloats(rng, rank * outF, -0.1f, 0.1f);
        float[] gradAInit = RandFloats(rng, inF * rank, -0.1f, 0.1f);
        float[] dxInit = RandFloats(rng, seq * inF, -0.1f, 0.1f);

        float[] cpuLR = new float[seq * rank];
        for (int t = 0; t < seq; t++)
            for (int r = 0; r < rank; r++)
                for (int k = 0; k < inF; k++)
                    cpuLR[t * rank + r] += x[t * inF + k] * a[k * rank + r];

        float[] cpuY = (float[])yInit.Clone();
        for (int t = 0; t < seq; t++)
            for (int o = 0; o < outF; o++)
            {
                float acc = 0f;
                for (int r = 0; r < rank; r++) acc += cpuLR[t * rank + r] * b[r * outF + o];
                cpuY[t * outF + o] += scaling * acc;
            }

        float[] cpuGradB = (float[])gradBInit.Clone();
        for (int r = 0; r < rank; r++)
            for (int o = 0; o < outF; o++)
            {
                float acc = 0f;
                for (int t = 0; t < seq; t++) acc += dY[t * outF + o] * cpuLR[t * rank + r];
                cpuGradB[r * outF + o] += scaling * acc;
            }

        float[] cpuDLR = new float[seq * rank];
        for (int t = 0; t < seq; t++)
            for (int r = 0; r < rank; r++)
            {
                float acc = 0f;
                for (int o = 0; o < outF; o++) acc += dY[t * outF + o] * b[r * outF + o];
                cpuDLR[t * rank + r] = scaling * acc;
            }

        float[] cpuGradA = (float[])gradAInit.Clone();
        for (int k = 0; k < inF; k++)
            for (int r = 0; r < rank; r++)
            {
                float acc = 0f;
                for (int t = 0; t < seq; t++) acc += x[t * inF + k] * cpuDLR[t * rank + r];
                cpuGradA[k * rank + r] += acc;
            }

        float[] cpuDX = (float[])dxInit.Clone();
        for (int t = 0; t < seq; t++)
            for (int k = 0; k < inF; k++)
            {
                float acc = 0f;
                for (int r = 0; r < rank; r++) acc += cpuDLR[t * rank + r] * a[k * rank + r];
                cpuDX[t * inF + k] += acc;
            }

        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bA = metal.CreateSharedBuffer<float>(a);
        IntPtr bB = metal.CreateSharedBuffer<float>(b);
        IntPtr bLR = metal.CreateSharedBuffer((nuint)(seq * rank * sizeof(float)));
        IntPtr bY = metal.CreateSharedBuffer<float>(yInit);
        IntPtr bDY = metal.CreateSharedBuffer<float>(dY);
        IntPtr bGradB = metal.CreateSharedBuffer<float>(gradBInit);
        IntPtr bDLR = metal.CreateSharedBuffer((nuint)(seq * rank * sizeof(float)));
        IntPtr bGradA = metal.CreateSharedBuffer<float>(gradAInit);
        IntPtr bDX = metal.CreateSharedBuffer<float>(dxInit);
        try
        {
            metal.DispatchLoraProjLr(bX, bA, bLR, seq, inF, rank);
            VerifyParity("lora_proj_lr", cpuLR, metal.ReadSharedBuffer<float>(bLR, seq * rank), 1e-4f, 0.9995);

            metal.DispatchLoraAddB(bY, bLR, bB, seq, outF, rank, scaling);
            VerifyParity("lora_add_b", cpuY, metal.ReadSharedBuffer<float>(bY, seq * outF), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDb(bLR, bDY, bGradB, seq, outF, rank, scaling);
            VerifyParity("lora_bwd_db", cpuGradB, metal.ReadSharedBuffer<float>(bGradB, rank * outF), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDlr(bDY, bB, bDLR, seq, outF, rank, scaling);
            VerifyParity("lora_bwd_dlr", cpuDLR, metal.ReadSharedBuffer<float>(bDLR, seq * rank), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDa(bX, bDLR, bGradA, seq, inF, rank);
            VerifyParity("lora_bwd_da", cpuGradA, metal.ReadSharedBuffer<float>(bGradA, inF * rank), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDx(bDLR, bA, bDX, seq, inF, rank);
            VerifyParity("lora_bwd_dx", cpuDX, metal.ReadSharedBuffer<float>(bDX, seq * inF), 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bA);
            metal.ReleaseBuffer(bB);
            metal.ReleaseBuffer(bLR);
            metal.ReleaseBuffer(bY);
            metal.ReleaseBuffer(bDY);
            metal.ReleaseBuffer(bGradB);
            metal.ReleaseBuffer(bDLR);
            metal.ReleaseBuffer(bGradA);
            metal.ReleaseBuffer(bDX);
        }
    }

    private void TestCrossEntropySuite(MetalLoraKernels metal)
    {
        var rng = new Random(112);
        int valid = 5, vocab = 520, tile = 256;
        float gradScale = 1.0f / valid;
        float[] fullLogits = RandFloats(rng, valid * vocab, -4.0f, 4.0f);
        int[] targets = [3, 255, 256, 511, 519];
        // Test tie-breaking & extreme logit margin on row 0
        fullLogits[0 * vocab + 10] = 6.0f;
        fullLogits[0 * vocab + 300] = 6.0f;

        // FP64 CPU ground truth
        float[] cpuMax = new float[valid];
        int[] cpuArgMax = new int[valid];
        float[] cpuSumOther = new float[valid];
        float[] cpuTargetLogits = new float[valid];
        float[] cpuInvDenom = new float[valid];
        float[] cpuLoss = new float[valid];
        float[] cpuGrads = new float[valid * vocab];

        for (int i = 0; i < valid; i++)
        {
            double maxVal = double.NegativeInfinity;
            int maxIdx = -1;
            for (int v = 0; v < vocab; v++)
            {
                double lv = fullLogits[i * vocab + v];
                if (lv > maxVal)
                {
                    maxVal = lv;
                    maxIdx = v;
                }
            }
            double sumOther = 0.0;
            for (int v = 0; v < vocab; v++)
            {
                if (v != maxIdx) sumOther += Math.Exp((double)fullLogits[i * vocab + v] - maxVal);
            }
            double invDenom = 1.0 / (1.0 + sumOther);
            double lse = maxVal + Math.Log(1.0 + sumOther);

            cpuMax[i] = (float)maxVal;
            cpuArgMax[i] = maxIdx;
            cpuSumOther[i] = (float)sumOther;
            cpuTargetLogits[i] = fullLogits[i * vocab + targets[i]];
            cpuInvDenom[i] = (float)invDenom;
            cpuLoss[i] = (float)(lse - cpuTargetLogits[i]);

            for (int v = 0; v < vocab; v++)
            {
                double p = Math.Exp((double)fullLogits[i * vocab + v] - maxVal) * invDenom;
                double g = (v == targets[i] ? p - 1.0 : p) * gradScale;
                cpuGrads[i * vocab + v] = (float)g;
            }
        }

        IntPtr bTargets = metal.CreateSharedBuffer<int>(targets);
        IntPtr bMax = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bArgMax = metal.CreateSharedBuffer((nuint)(valid * sizeof(int)));
        IntPtr bSumOther = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bTargetLogits = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bInvDenom = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bLoss = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));

        try
        {
            for (int vStart = 0; vStart < vocab; vStart += tile)
            {
                int vCount = Math.Min(tile, vocab - vStart);
                float[] tileData = SliceVocabTile(fullLogits, valid, vocab, vStart, vCount);
                IntPtr bTile = metal.CreateSharedBuffer<float>(tileData);
                try
                {
                    metal.DispatchCeTileStats(bTile, bTargets, vStart, vCount, valid, bMax, bArgMax, bSumOther, bTargetLogits);
                }
                finally
                {
                    metal.ReleaseBuffer(bTile);
                }
            }

            float[] gpuMax = metal.ReadSharedBuffer<float>(bMax, valid);
            int[] gpuArgMax = metal.ReadSharedBuffer<int>(bArgMax, valid);
            float[] gpuSumOther = metal.ReadSharedBuffer<float>(bSumOther, valid);
            Assert.Equal(cpuArgMax, gpuArgMax);
            VerifyParity("ce_tile_stats", cpuSumOther, gpuSumOther, 1e-4f, 0.9995);

            metal.DispatchCeFinalizeLoss(bMax, bSumOther, bTargetLogits, bInvDenom, bLoss, valid);
            float[] gpuLoss = metal.ReadSharedBuffer<float>(bLoss, valid);
            VerifyParity("ce_finalize_loss", cpuLoss, gpuLoss, 1e-4f, 0.9995);

            float[] gpuAllGrads = new float[valid * vocab];
            for (int vStart = 0; vStart < vocab; vStart += tile)
            {
                int vCount = Math.Min(tile, vocab - vStart);
                float[] tileData = SliceVocabTile(fullLogits, valid, vocab, vStart, vCount);
                IntPtr bTile = metal.CreateSharedBuffer<float>(tileData);
                try
                {
                    metal.DispatchCeWriteGrad(bTile, bTargets, vStart, vCount, valid, bMax, bArgMax, bSumOther, bInvDenom, gradScale);
                    float[] gpuTile = metal.ReadSharedBuffer<float>(bTile, valid * vCount);
                    for (int i = 0; i < valid; i++)
                        Array.Copy(gpuTile, i * vCount, gpuAllGrads, i * vocab + vStart, vCount);
                }
                finally
                {
                    metal.ReleaseBuffer(bTile);
                }
            }
            VerifyParity("ce_write_grad", cpuGrads, gpuAllGrads, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bTargets);
            metal.ReleaseBuffer(bMax);
            metal.ReleaseBuffer(bArgMax);
            metal.ReleaseBuffer(bSumOther);
            metal.ReleaseBuffer(bTargetLogits);
            metal.ReleaseBuffer(bInvDenom);
            metal.ReleaseBuffer(bLoss);
        }
    }

    private void VerifyParity(string kernelName, float[] expected, float[] actual, float maxAbsTol, double minCosSim)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0.0, normE = 0.0, normA = 0.0;
        float maxAbsErr = 0f;
        int worstIdx = 0;

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{kernelName}[{i}] produced non-finite value {actual[i]}");
            float err = MathF.Abs(expected[i] - actual[i]);
            if (err > maxAbsErr)
            {
                maxAbsErr = err;
                worstIdx = i;
            }
            dot += (double)expected[i] * actual[i];
            normE += (double)expected[i] * expected[i];
            normA += (double)actual[i] * actual[i];
        }

        double denom = Math.Sqrt(normE) * Math.Sqrt(normA);
        double cosSim = denom > 0.0 ? dot / denom : (maxAbsErr <= maxAbsTol ? 1.0 : 0.0);
        _output.WriteLine($"[PARITY] {kernelName}: maxAbsErr={maxAbsErr:E3} (idx={worstIdx}), cosSim={cosSim:F8}");
        Assert.True(maxAbsErr <= maxAbsTol, $"{kernelName} maxAbsErr={maxAbsErr:E3} > {maxAbsTol:E3} at idx={worstIdx} (exp={expected[worstIdx]}, got={actual[worstIdx]})");
        Assert.True(cosSim >= minCosSim, $"{kernelName} cosSim={cosSim:F8} < {minCosSim:F6}");
    }

    private static float[] RandFloats(Random rng, int count, float min, float max)
    {
        var arr = new float[count];
        float span = max - min;
        for (int i = 0; i < count; i++) arr[i] = min + (float)rng.NextDouble() * span;
        return arr;
    }

    private static float[] SliceVocabTile(float[] full, int valid, int vocab, int vStart, int vCount)
    {
        var tile = new float[valid * vCount];
        for (int i = 0; i < valid; i++)
            Array.Copy(full, i * vocab + vStart, tile, i * vCount, vCount);
        return tile;
    }

    private static void WriteF16(byte[] dst, int offset, float val)
    {
        ushort bits = BitConverter.HalfToUInt16Bits((Half)val);
        dst[offset] = (byte)(bits & 0xFF);
        dst[offset + 1] = (byte)((bits >> 8) & 0xFF);
    }

    private static float ReadF16(byte[] src, int offset)
    {
        ushort bits = (ushort)(src[offset] | (src[offset + 1] << 8));
        return (float)BitConverter.UInt16BitsToHalf(bits);
    }

    private static byte[] MakeQ4_0Weights(Random rng, int m, int k)
    {
        int nb = k / 32;
        byte[] buf = new byte[m * nb * 18];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 18;
            WriteF16(buf, off, 0.02f + (float)rng.NextDouble() * 0.08f);
            for (int i = 0; i < 16; i++) buf[off + 2 + i] = (byte)rng.Next(256);
        }
        return buf;
    }

    private static float[] DequantQ4_0(byte[] wBytes, int m, int k)
    {
        int nb = k / 32;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int b = 0; b < nb; b++)
            {
                int off = (r * nb + b) * 18;
                float d = ReadF16(wBytes, off);
                for (int i = 0; i < 16; i++)
                {
                    byte q = wBytes[off + 2 + i];
                    outW[r * k + b * 32 + i] = d * ((q & 0x0F) - 8);
                    outW[r * k + b * 32 + i + 16] = d * ((q >> 4) - 8);
                }
            }
        }
        return outW;
    }

    private static byte[] MakeQ8_0Weights(Random rng, int m, int k)
    {
        int nb = k / 32;
        byte[] buf = new byte[m * nb * 34];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 34;
            WriteF16(buf, off, 0.005f + (float)rng.NextDouble() * 0.015f);
            for (int i = 0; i < 32; i++) buf[off + 2 + i] = (byte)(sbyte)rng.Next(-127, 128);
        }
        return buf;
    }

    private static float[] DequantQ8_0(byte[] wBytes, int m, int k)
    {
        int nb = k / 32;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int b = 0; b < nb; b++)
            {
                int off = (r * nb + b) * 34;
                float d = ReadF16(wBytes, off);
                for (int i = 0; i < 32; i++)
                    outW[r * k + b * 32 + i] = d * (sbyte)wBytes[off + 2 + i];
            }
        }
        return outW;
    }

    private static byte[] MakeQ4KWeights(Random rng, int m, int k)
    {
        int nb = k / 256;
        byte[] buf = new byte[m * nb * 144];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 144;
            WriteF16(buf, off, 0.002f + (float)rng.NextDouble() * 0.006f);
            WriteF16(buf, off + 2, 0.001f + (float)rng.NextDouble() * 0.004f);
            for (int i = 0; i < 12; i++) buf[off + 4 + i] = (byte)rng.Next(256);
            for (int i = 0; i < 128; i++) buf[off + 16 + i] = (byte)rng.Next(256);
        }
        return buf;
    }

    private static void GetScaleMinK4(int j, byte[] q, int scOff, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[scOff + j] & 63);
            m = (byte)(q[scOff + j + 4] & 63);
        }
        else
        {
            d = (byte)((q[scOff + j + 4] & 0x0F) | ((q[scOff + j - 4] >> 6) << 4));
            m = (byte)((q[scOff + j + 4] >> 4) | ((q[scOff + j] >> 6) << 4));
        }
    }

    private static float[] DequantQ4K(byte[] wBytes, int m, int k)
    {
        int nb = k / 256;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int sb = 0; sb < nb; sb++)
            {
                int off = (r * nb + sb) * 144;
                float d = ReadF16(wBytes, off);
                float dmin = ReadF16(wBytes, off + 2);
                int qOff = off + 16;
                int isIdx = 0;
                for (int j = 0; j < 256; j += 64)
                {
                    GetScaleMinK4(isIdx, wBytes, off + 4, out byte sc1, out byte m1);
                    GetScaleMinK4(isIdx + 1, wBytes, off + 4, out byte sc2, out byte m2);
                    float d1 = d * sc1, dm1 = dmin * m1;
                    float d2 = d * sc2, dm2 = dmin * m2;
                    for (int l = 0; l < 32; l++)
                    {
                        byte qb = wBytes[qOff + l];
                        outW[r * k + sb * 256 + j + l] = d1 * (qb & 0x0F) - dm1;
                        outW[r * k + sb * 256 + j + 32 + l] = d2 * (qb >> 4) - dm2;
                    }
                    qOff += 32;
                    isIdx += 2;
                }
            }
        }
        return outW;
    }

    private static byte[] MakeQ6KWeights(Random rng, int m, int k)
    {
        int nb = k / 256;
        byte[] buf = new byte[m * nb * 210];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 210;
            for (int i = 0; i < 128; i++) buf[off + i] = (byte)rng.Next(256);
            for (int i = 0; i < 64; i++) buf[off + 128 + i] = (byte)rng.Next(256);
            for (int i = 0; i < 16; i++) buf[off + 192 + i] = (byte)(sbyte)rng.Next(-32, 33);
            WriteF16(buf, off + 208, 0.001f + (float)rng.NextDouble() * 0.004f);
        }
        return buf;
    }

    private static float[] DequantQ6K(byte[] wBytes, int m, int k)
    {
        int nb = k / 256;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int sb = 0; sb < nb; sb++)
            {
                int off = (r * nb + sb) * 210;
                float d = ReadF16(wBytes, off + 208);
                int ql = off;
                int qh = off + 128;
                int sc = off + 192;
                for (int n = 0; n < 256; n += 128)
                {
                    for (int l = 0; l < 32; l++)
                    {
                        int isIdx = l / 16;
                        int q1 = (int)((wBytes[ql + l] & 0x0F) | (((wBytes[qh + l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((wBytes[ql + l + 32] & 0x0F) | (((wBytes[qh + l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((wBytes[ql + l] >> 4) | (((wBytes[qh + l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((wBytes[ql + l + 32] >> 4) | (((wBytes[qh + l] >> 6) & 3) << 4)) - 32;
                        int baseIdx = r * k + sb * 256 + n;
                        outW[baseIdx + l + 0] = d * (sbyte)wBytes[sc + isIdx + 0] * q1;
                        outW[baseIdx + l + 32] = d * (sbyte)wBytes[sc + isIdx + 2] * q2;
                        outW[baseIdx + l + 64] = d * (sbyte)wBytes[sc + isIdx + 4] * q3;
                        outW[baseIdx + l + 96] = d * (sbyte)wBytes[sc + isIdx + 6] * q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
        }
        return outW;
    }
}
