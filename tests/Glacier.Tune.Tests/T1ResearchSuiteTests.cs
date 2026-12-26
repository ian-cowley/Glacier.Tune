// <copyright file="T1ResearchSuiteTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tune.Config;
using Glacier.Tune.Data;
using Glacier.Tune.Export;
using Glacier.Tune.Gpu;
using Glacier.Tune.Kernels;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Comprehensive verification suite for Glacier.Tune v1.14.0 (T1):
/// <list type="bullet">
///   <item><description><c>LoRA+</c> (arXiv:2402.12354) asymmetric learning rates in <see cref="StatefulAdamW"/>, <see cref="LoraTrainer"/>, and <see cref="DpoTrainer"/>.</description></item>
///   <item><description><c>PiSSA</c> (arXiv:2404.02948) quantized-aware principal SVD initialization, exact zero step-0 perturbation, non-zero step-0 A-gradients, Save/Load, <see cref="GgufMerger"/> fusion, and CPU vs GPU (CUDA/HIP/Metal 4) parity.</description></item>
/// </list>
/// </summary>
public sealed unsafe class T1ResearchSuiteTests
{
    private readonly ITestOutputHelper _output;

    public T1ResearchSuiteTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // =========================================================================
    // 1. LoRA+ Asymmetric Learning Rates
    // =========================================================================

    [Fact]
    public void LoraPlus_StatefulAdamW_AsymmetricStepMagnitude_MatchesExactRatio()
    {
        using var paramA = new Tensor<float>(4, 4);
        using var paramB = new Tensor<float>(4, 4);
        paramA.RequiresGrad = true;
        paramB.RequiresGrad = true;
        paramA.AsSpan().Fill(0.0f);
        paramB.AsSpan().Fill(0.0f);

        const float lrA = 1e-3f;
        const float ratio = 16.0f;
        using var opt = new StatefulAdamW(
            [paramA, paramB],
            lr: lrA,
            beta1: 0.9f,
            beta2: 0.999f,
            eps: 1e-8f,
            weightDecay: 0.0f,
            parameterLrMultipliers: [1.0f, ratio]);

        Assert.NotNull(opt.ParameterLrMultipliers);
        Assert.Equal(1.0f, opt.ParameterLrMultipliers![0]);
        Assert.Equal(ratio, opt.ParameterLrMultipliers[1]);

        paramA.Grad = new Tensor<float>(4, 4);
        paramB.Grad = new Tensor<float>(4, 4);
        for (int step = 0; step < 5; step++)
        {
            paramA.Grad.AsSpan().Fill(0.25f);
            paramB.Grad.AsSpan().Fill(0.25f);
            opt.Step();
        }

        float deltaA = -paramA.AsSpan()[0];
        float deltaB = -paramB.AsSpan()[0];
        Assert.True(deltaA > 0f && deltaB > 0f);
        Assert.True(
            MathF.Abs((deltaB / deltaA) - ratio) < 1e-4f,
            $"Expected deltaB/deltaA == {ratio}, got {deltaB / deltaA:F6} (deltaA={deltaA:E6}, deltaB={deltaB:E6})");

        Assert.Throws<ArgumentException>(() => new StatefulAdamW([paramA, paramB], parameterLrMultipliers: [1.0f]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new StatefulAdamW([paramA, paramB], parameterLrMultipliers: [1.0f, -1.0f]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new StatefulAdamW([paramA, paramB], parameterLrMultipliers: [1.0f, float.NaN]));
    }

    [Fact]
    public void LoraPlus_GetLoraPlusLrMultipliers_AssignsRatioToAdapterBOnly_AcrossArchitectures()
    {
        const float ratio = 12.0f;

        // 1. Dense Transformer
        using (var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
            layerCount: 2, hiddenDim: 32, ffnDim: 64, nHeadsQ: 2, nHeadsKv: 1, vocabSize: 32, rank: 4, alpha: 8f, weightType: GgufType.F32))
        using (var model = fixture.CreateLoraModel(new LoraConfig { Rank = 4, Alpha = 8f, Seed = 7 }, device: "cpu"))
        {
            VerifyLoraPlusMultipliers(model, ratio);
            Assert.Throws<ArgumentOutOfRangeException>(() => model.GetLoraPlusLrMultipliers(0f));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.GetLoraPlusLrMultipliers(-4f));
            Assert.Throws<ArgumentOutOfRangeException>(() => model.GetLoraPlusLrMultipliers(float.PositiveInfinity));
        }

        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierLoraPlusArch_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            // 2. LFM3 ShortConv Hybrid
            string lfmPath = Path.Combine(tempDir, "lfm3.gguf");
            Lfm3TuneTests.WriteSyntheticLfm3Gguf(lfmPath, new Lfm3TuneTests.Lfm3Spec
            {
                HiddenDim = 32,
                FfnDim = 64,
                HeadCount = 2,
                HeadCountKv = 1,
                HeadDim = 16,
                UseQ4_0 = false
            });
            using (var model = GgufLoraModel.Load(lfmPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 7 }, device: "cpu"))
            {
                VerifyLoraPlusMultipliers(model, ratio);
            }

            // 3. Gemma 4 Dense
            string g4Path = Path.Combine(tempDir, "gemma4.gguf");
            Gemma4DenseTuneTests.WriteSyntheticGemma4DenseGguf(g4Path, new Gemma4DenseTuneTests.Gemma4DenseSpec
            {
                HiddenDim = 32,
                FfnDim = 64,
                HeadCount = 2,
                HeadCountKvSwa = 1,
                HeadCountKvGlobal = 1,
                HeadDimSwa = 16,
                HeadDimGlobal = 16,
                PleDim = 16,
                UseQ4_0 = false
            });
            using (var model = GgufLoraModel.Load(g4Path, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 7 }, device: "cpu"))
            {
                VerifyLoraPlusMultipliers(model, ratio);
            }

            // 4. Qwen 3.5 GDN Hybrid
            string gdnPath = Path.Combine(tempDir, "qwen35.gguf");
            SyntheticGgufBuilder.WriteQwen35HybridGguf(gdnPath, new SyntheticGgufBuilder.Qwen35Spec
            {
                BlockCount = 2,
                HiddenDim = 16,
                FfnDim = 24,
                HeadCount = 2,
                HeadCountKv = 1,
                HeadDim = 8,
                RopeDim = 4
            });
            using (var model = GgufLoraModel.Load(gdnPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 7 }, device: "cpu"))
            {
                VerifyLoraPlusMultipliers(model, ratio);
            }
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public void LoraPlus_SftAndDpoTrainers_WireMultipliersAndConverge()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierLoraPlusTrain_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string ggufPath = Path.Combine(tempDir, "lfm3_sft.gguf");
            Lfm3TuneTests.WriteSyntheticLfm3Gguf(ggufPath, new Lfm3TuneTests.Lfm3Spec
            {
                HiddenDim = 32,
                FfnDim = 64,
                HeadCount = 2,
                HeadCountKv = 1,
                HeadDim = 16,
                UseQ4_0 = false
            });

            string sftJsonl = Path.Combine(tempDir, "sft.jsonl");
            File.WriteAllLines(sftJsonl,
            [
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"ok\"}]}",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"},{\"role\":\"assistant\",\"content\":\"yes\"}]}"
            ]);

            // SFT with LoRA+ ratio = 16
            using (var model = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 }, device: "cpu"))
            using (var trainer = new LoraTrainer(model, new TrainingArguments
            {
                LearningRate = 1e-3f,
                LoraPlusLrRatio = 16.0f,
                Epochs = 8,
                WarmupRatio = 0.0f,
                SaveSteps = 0,
                OutputDir = Path.Combine(tempDir, "sft")
            }))
            {
                Assert.NotNull(trainer.Optimizer.ParameterLrMultipliers);
                Assert.Equal(16.0f, trainer.Optimizer.ParameterLrMultipliers![1]);

                var dataset = ChatMlDataset.FromFile(sftJsonl, model.Tokenizer, maxSeqLength: 64);
                Assert.True(dataset.Count >= 2);

                var losses = new List<float>();
                trainer.Train(dataset, r => losses.Add(r.Loss));
                Assert.True(losses.Count >= 8);
                Assert.True(losses[^1] < losses[0] * 0.5f, $"LoRA+ SFT did not converge: {losses[0]:F4} -> {losses[^1]:F4}");
            }

            // DPO with LoRA+ ratio = 8
            using (var policy = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 }, device: "cpu"))
            using (var reference = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 }, device: "cpu"))
            using (var dpo = new DpoTrainer(policy, new DpoTrainingArguments
            {
                LearningRate = 5e-4f,
                LoraPlusLrRatio = 8.0f,
                Beta = 0.2,
                Epochs = 4,
                WarmupRatio = 0.0f,
                SaveSteps = 0,
                OutputDir = Path.Combine(tempDir, "dpo")
            }, reference))
            {
                Assert.NotNull(dpo.Optimizer.ParameterLrMultipliers);
                Assert.Equal(8.0f, dpo.Optimizer.ParameterLrMultipliers![1]);

                var pairs = new List<TokenizedPreferencePair>
                {
                    new([1, 4, 7, 11, 15], [-100, -100, 11, 15, 2], [1, 4, 7, 22, 25], [-100, -100, 22, 25, 2])
                };

                var steps = new List<DpoStepResult>();
                dpo.Train(pairs, s => steps.Add(s));
                Assert.Equal(4, steps.Count);
                Assert.True(steps[^1].Loss < steps[0].Loss, $"LoRA+ DPO loss did not decrease: {steps[0].Loss:F4} -> {steps[^1].Loss:F4}");
            }
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    // =========================================================================
    // 2. PiSSA Principal SVD Initialization & Frozen Residual Math
    // =========================================================================

    [Theory]
    [InlineData(GgufType.F32, 64, 48, 4, 1e-4)]
    [InlineData(GgufType.Q8_0, 64, 64, 4, 2e-2)]
    [InlineData(GgufType.Q4_0, 64, 64, 4, 1.5e-1)]
    [InlineData(GgufType.Q4_K, 256, 64, 4, 1.5e-1)]
    public void PissaInitializer_ComputeTopRSvd_RecoversDominantLowRankSubspace(
        GgufType quantType,
        int inFeatures,
        int outFeatures,
        int rank,
        double maxRelFrobError)
    {
        var rng = new Random(2026);
        // Construct exact rank-r matrix W [outFeatures, inFeatures] with well-separated singular values
        float[] u = new float[outFeatures * rank];
        float[] v = new float[inFeatures * rank];
        for (int i = 0; i < u.Length; i++) u[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < v.Length; i++) v[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        float[] wFp32 = new float[outFeatures * inFeatures];
        float[] sigma = [5.0f, 3.0f, 1.8f, 1.0f];
        for (int o = 0; o < outFeatures; o++)
        {
            for (int c = 0; c < inFeatures; c++)
            {
                float acc = 0f;
                for (int r = 0; r < rank; r++)
                {
                    acc += sigma[r] * u[o * rank + r] * v[c * rank + r];
                }
                wFp32[o * inFeatures + c] = acc;
            }
        }

        byte[] weightBytes = QuantizeMatrix(wFp32, inFeatures, outFeatures, quantType);
        float[] a = new float[inFeatures * rank];
        float[] b = new float[rank * outFeatures];
        const float scaling = 2.0f;

        fixed (byte* pW = weightBytes)
        fixed (float* pA = a, pB = b)
        {
            PissaInitializer.ComputeTopRSvd(
                quantType, pW, inFeatures, outFeatures, rank, scaling, pA, pB,
                seed: 123, powerIterations: 3, oversampling: 8);
        }

        // Reconstruct scaling * (A * B)^T and compare against dequantized W
        float[] rowDequant = new float[inFeatures];
        double errSq = 0.0;
        double refSq = 0.0;
        fixed (byte* pW = weightBytes)
        fixed (float* pRow = rowDequant)
        {
            for (int o = 0; o < outFeatures; o++)
            {
                QuantKernels.ExtractEmbedding(quantType, pW, o, pRow, inFeatures);
                for (int c = 0; c < inFeatures; c++)
                {
                    double ab = 0.0;
                    for (int r = 0; r < rank; r++)
                    {
                        ab += (double)a[c * rank + r] * b[r * outFeatures + o];
                    }
                    double approx = scaling * ab;
                    double diff = approx - pRow[c];
                    errSq += diff * diff;
                    refSq += (double)pRow[c] * pRow[c];
                }
            }
        }

        double relErr = Math.Sqrt(errSq / Math.Max(refSq, 1e-12));
        _output.WriteLine($"[PiSSA SVD {quantType,-4} {inFeatures}x{outFeatures} r={rank}] relFrobErr={relErr:E4}");
        Assert.True(relErr < maxRelFrobError, $"PiSSA SVD {quantType} relative Frobenius error {relErr:E4} >= {maxRelFrobError:E4}");
    }

    [Fact]
    public void Pissa_StepZeroEquivalence_NonZeroGradA_AndExactAnalyticalGradients()
    {
        using var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
            layerCount: 2, hiddenDim: 32, ffnDim: 64, nHeadsQ: 2, nHeadsKv: 1, vocabSize: 32, rank: 4, alpha: 8f, weightType: GgufType.F32, zeroMeanWeights: true);

        int[] inputTokens = [1, 4, 8, 12, 16];
        int[] targetTokens = [-100, 8, 12, 16, 20];

        float[] baseLogits;
        float stdGradANorm;
        using (var stdModel = fixture.CreateLoraModel(new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Standard, Seed = 42 }, device: "cpu"))
        {
            using var logits = stdModel.ForwardLogits(inputTokens);
            baseLogits = logits.AsSpan().ToArray();
            stdModel.ForwardLossAndBackward(inputTokens, targetTokens);
            stdGradANorm = L2Norm(stdModel.Blocks[0].QProj.AdapterA.Grad!.AsSpan());
        }

        // Standard LoRA has zero gradient on A at step 0 because B == 0
        Assert.Equal(0f, stdGradANorm);

        using var pissaModel = fixture.CreateLoraModel(new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Pissa, Seed = 42 }, device: "cpu");
        Assert.True(pissaModel.Blocks[0].QProj.HasPissaResidual);

        // 1. Step-0 forward logits must match base model exactly (W + s*(A0*B0 - A0*B0) == W)
        using (var pissaLogits = pissaModel.ForwardLogits(inputTokens))
        {
            float maxDiff = MaxAbsDiff(baseLogits, pissaLogits.AsSpan());
            _output.WriteLine($"[PiSSA Step-0 Logit MaxDiff vs Base] {maxDiff:E4}");
            Assert.True(maxDiff < 2e-5f, $"PiSSA step-0 logits perturbed base output: maxDiff={maxDiff:E4}");
        }

        // 2. Step-0 backward must produce non-zero gradients on BOTH A and B!
        float loss = pissaModel.ForwardLossAndBackward(inputTokens, targetTokens);
        Assert.True(float.IsFinite(loss) && loss > 0f);
        float pissaGradANorm = L2Norm(pissaModel.Blocks[0].QProj.AdapterA.Grad!.AsSpan());
        float pissaGradBNorm = L2Norm(pissaModel.Blocks[0].QProj.AdapterB.Grad!.AsSpan());
        _output.WriteLine($"[PiSSA Step-0 GradNorms] ||dA||={pissaGradANorm:E4}, ||dB||={pissaGradBNorm:E4}");
        Assert.True(pissaGradANorm > 1e-4f, $"PiSSA step-0 ||dA|| unexpectedly zero: {pissaGradANorm}");
        Assert.True(pissaGradBNorm > 1e-4f, $"PiSSA step-0 ||dB|| unexpectedly zero: {pissaGradBNorm}");

        // 3. Finite-difference verification of PiSSA forward + backward (dA, dB, AND dX including -s*(dY*B0^T)*A0^T!)
        const int seqLen = 3;
        const int inF = 12;
        const int outF = 10;
        const int rank = 3;
        var rng = new Random(99);
        float[] wBase = new float[outF * inF];
        for (int i = 0; i < wBase.Length; i++) wBase[i] = (float)(rng.NextDouble() * 0.6 - 0.3);

        using var adapter = new LoraAdapter(inF, outF, rank, alpha: 6f, seed: 11, target: GpuTarget.Cpu);
        fixed (float* pW = wBase)
        {
            adapter.InitializePissa(GgufType.F32, (byte*)pW, seed: 55, powerIterations: 2, oversampling: 4);
            // Perturb A and B away from (A0, B0) so residual delta != 0
            for (int i = 0; i < adapter.AdapterA.ElementCount; i++) adapter.AdapterA.AsSpan()[i] += 0.05f * ((i % 3) - 1);
            for (int i = 0; i < adapter.AdapterB.ElementCount; i++) adapter.AdapterB.AsSpan()[i] -= 0.04f * ((i % 5) - 2);

            using var x = new Tensor<float>(seqLen, inF);
            using var dY = new Tensor<float>(seqLen, outF);
            using var y = new Tensor<float>(seqLen, outF);
            using var dX = new Tensor<float>(seqLen, inF);
            for (int i = 0; i < x.ElementCount; i++) x.AsSpan()[i] = (float)(rng.NextDouble() - 0.5);
            for (int i = 0; i < dY.ElementCount; i++) dY.AsSpan()[i] = (float)(rng.NextDouble() - 0.5);

            adapter.Forward(GgufType.F32, (byte*)pW, null, x, y, seqLen);
            adapter.Backward(GgufType.F32, (byte*)pW, dY, x, dX);

            const float eps = 1e-3f;
            float* pWPtr = pW;
            float EvalScalar()
            {
                using var yTmp = new Tensor<float>(seqLen, outF);
                adapter.Forward(GgufType.F32, (byte*)pWPtr, null, x, yTmp, seqLen);
                double dot = 0.0;
                for (int k = 0; k < yTmp.ElementCount; k++) dot += (double)yTmp.AsSpan()[k] * dY.AsSpan()[k];
                return (float)dot;
            }

            // Check dX
            for (int i = 0; i < x.ElementCount; i++)
            {
                float orig = x.AsSpan()[i];
                x.AsSpan()[i] = orig + eps;
                float lp = EvalScalar();
                x.AsSpan()[i] = orig - eps;
                float lm = EvalScalar();
                x.AsSpan()[i] = orig;
                float num = (lp - lm) / (2f * eps);
                Assert.True(MathF.Abs(num - dX.AsSpan()[i]) < 5e-4f, $"PiSSA dX[{i}] mismatch: num={num:E5}, ana={dX.AsSpan()[i]:E5}");
            }

            // Check dA
            for (int i = 0; i < adapter.AdapterA.ElementCount; i++)
            {
                float orig = adapter.AdapterA.AsSpan()[i];
                adapter.AdapterA.AsSpan()[i] = orig + eps;
                float lp = EvalScalar();
                adapter.AdapterA.AsSpan()[i] = orig - eps;
                float lm = EvalScalar();
                adapter.AdapterA.AsSpan()[i] = orig;
                float num = (lp - lm) / (2f * eps);
                Assert.True(MathF.Abs(num - adapter.AdapterA.Grad!.AsSpan()[i]) < 5e-4f, $"PiSSA dA[{i}] mismatch: num={num:E5}, ana={adapter.AdapterA.Grad!.AsSpan()[i]:E5}");
            }

            // Check dB
            for (int i = 0; i < adapter.AdapterB.ElementCount; i++)
            {
                float orig = adapter.AdapterB.AsSpan()[i];
                adapter.AdapterB.AsSpan()[i] = orig + eps;
                float lp = EvalScalar();
                adapter.AdapterB.AsSpan()[i] = orig - eps;
                float lm = EvalScalar();
                adapter.AdapterB.AsSpan()[i] = orig;
                float num = (lp - lm) / (2f * eps);
                Assert.True(MathF.Abs(num - adapter.AdapterB.Grad!.AsSpan()[i]) < 5e-4f, $"PiSSA dB[{i}] mismatch: num={num:E5}, ana={adapter.AdapterB.Grad!.AsSpan()[i]:E5}");
            }
        }
    }

    [Fact]
    public void Pissa_SaveLoadAndGgufMerger_ExactRoundTrip_AcrossDenseLfm3AndGemma4()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierPissaRoundTrip_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            // 1. Dense Q4_0
            using (var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
                layerCount: 2, hiddenDim: 64, ffnDim: 128, nHeadsQ: 2, nHeadsKv: 1, vocabSize: 32, rank: 4, alpha: 8f, weightType: GgufType.Q4_0, zeroMeanWeights: true))
            {
                VerifyPissaTrainSaveLoadMerge(fixture.GgufPath, Path.Combine(tempDir, "dense"), [1, 4, 8, 12, 16], [-100, 8, 12, 16, 20]);
            }

            // 2. LFM3 ShortConv Hybrid Q4_0
            string lfmPath = Path.Combine(tempDir, "lfm3_q4_0.gguf");
            Lfm3TuneTests.WriteSyntheticLfm3Gguf(lfmPath, new Lfm3TuneTests.Lfm3Spec
            {
                HiddenDim = 64,
                FfnDim = 128,
                HeadCount = 4,
                HeadCountKv = 2,
                HeadDim = 16,
                UseQ4_0 = true
            });
            VerifyPissaTrainSaveLoadMerge(lfmPath, Path.Combine(tempDir, "lfm3"), [1, 4, 8, 12, 16], [-100, 8, 12, 16, 20]);

            // 3. Gemma 4 Dense Q4_0 (with PLE & Shared KV)
            string g4Path = Path.Combine(tempDir, "gemma4_q4_0.gguf");
            Gemma4DenseTuneTests.WriteSyntheticGemma4DenseGguf(g4Path, new Gemma4DenseTuneTests.Gemma4DenseSpec
            {
                HiddenDim = 64,
                FfnDim = 128,
                HeadCount = 4,
                HeadCountKvSwa = 2,
                HeadCountKvGlobal = 1,
                HeadDimSwa = 16,
                HeadDimGlobal = 32,
                PleDim = 32,
                UseQ4_0 = true
            });
            VerifyPissaTrainSaveLoadMerge(g4Path, Path.Combine(tempDir, "gemma4"), [1, 4, 8, 12, 16], [-100, 8, 12, 16, 20]);
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Pissa_And_LoraPlus_GpuHardwareParity_MatchesCpuAcrossResidentAndNonResidentPaths()
    {
        string? gpuDevice = null;
        if (GpuLoraEngine.IsMetalSupported) gpuDevice = "metal";
        else if (Glacier.Inference.Gpu.NativeGpuDriver.IsCudaSupported) gpuDevice = "cuda";
        else if (Glacier.Inference.Gpu.NativeGpuDriver.IsHipSupported) gpuDevice = "amd";

        if (gpuDevice == null)
        {
            _output.WriteLine("Skipping live GPU PiSSA parity test: no CUDA, ROCm/HIP, or Metal device available.");
            return;
        }

        // 1. Resident Dense Q4_0 (exercises BeginResidentStep DPissaA/DPissaB + LaunchLoraForward + LaunchLoraBackward PiSSA residual)
        using (var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
            layerCount: 2, hiddenDim: 64, ffnDim: 128, nHeadsQ: 2, nHeadsKv: 1, vocabSize: 64, rank: 8, alpha: 16f, weightType: GgufType.Q4_0, zeroMeanWeights: true))
        {
            VerifyGpuPissaParity(fixture.GgufPath, gpuDevice, "Dense-Q4_0-Resident", [1, 5, 9, 13, 17, 21], [-100, 9, 13, 17, 21, 30]);
        }

        // 2. Non-resident LFM3 Q4_0 + Gemma 4 Dense Q4_0 (exercises AddLoraDeltaHost + LoraAdapter GPU path)
        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierGpuPissa_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string lfmPath = Path.Combine(tempDir, "lfm3_q4_0.gguf");
            Lfm3TuneTests.WriteSyntheticLfm3Gguf(lfmPath, new Lfm3TuneTests.Lfm3Spec
            {
                HiddenDim = 64,
                FfnDim = 128,
                HeadCount = 4,
                HeadCountKv = 2,
                HeadDim = 16,
                UseQ4_0 = true
            });
            VerifyGpuPissaParity(lfmPath, gpuDevice, "LFM3-Q4_0", [1, 5, 9, 13, 17, 21], [-100, 9, 13, 17, 21, 30]);

            string g4Path = Path.Combine(tempDir, "gemma4_q4_0.gguf");
            Gemma4DenseTuneTests.WriteSyntheticGemma4DenseGguf(g4Path, new Gemma4DenseTuneTests.Gemma4DenseSpec
            {
                HiddenDim = 64,
                FfnDim = 128,
                HeadCount = 4,
                HeadCountKvSwa = 2,
                HeadCountKvGlobal = 1,
                HeadDimSwa = 16,
                HeadDimGlobal = 32,
                PleDim = 32,
                UseQ4_0 = true
            });
            VerifyGpuPissaParity(g4Path, gpuDevice, "Gemma4-Q4_0", [1, 5, 9, 13, 17, 21], [-100, 9, 13, 17, 21, 30]);
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private void VerifyGpuPissaParity(string ggufPath, string gpuDevice, string label, int[] inputTokens, int[] targetTokens)
    {
        var pissaCfg = new LoraConfig { Rank = 8, Alpha = 16f, InitMethod = LoraInitMethod.Pissa, Seed = 101 };

        float lossCpuStep0;
        float lossCpuStep1;
        float[] cpuLogitsAfterStep;
        List<float[]> cpuGrads = [];

        using (var cpuModel = GgufLoraModel.Load(ggufPath, pissaCfg, device: "cpu"))
        using (var cpuOpt = new StatefulAdamW(cpuModel.TrainableParameters, lr: 2e-3f, weightDecay: 0f, parameterLrMultipliers: cpuModel.GetLoraPlusLrMultipliers(8.0f)))
        {
            lossCpuStep0 = cpuModel.ForwardLossAndBackward(inputTokens, targetTokens);
            cpuOpt.Step();
            cpuOpt.ZeroGrad();

            using (var logits = cpuModel.ForwardLogits(inputTokens))
            {
                cpuLogitsAfterStep = logits.AsSpan().ToArray();
            }

            lossCpuStep1 = cpuModel.ForwardLossAndBackward(inputTokens, targetTokens);
            foreach (var p in cpuModel.TrainableParameters)
            {
                cpuGrads.Add(p.Grad!.AsSpan().ToArray());
            }
        }

        float lossGpuStep0;
        float lossGpuStep1;
        float[] gpuLogitsAfterStep;
        List<float[]> gpuGrads = [];

        using (var gpuModel = GgufLoraModel.Load(ggufPath, pissaCfg, device: gpuDevice))
        using (var gpuOpt = new StatefulAdamW(gpuModel.TrainableParameters, lr: 2e-3f, weightDecay: 0f, parameterLrMultipliers: gpuModel.GetLoraPlusLrMultipliers(8.0f)))
        {
            Assert.True(gpuModel.IsGpuAccelerated);
            lossGpuStep0 = gpuModel.ForwardLossAndBackward(inputTokens, targetTokens);
            gpuOpt.Step();
            gpuOpt.ZeroGrad();

            using (var logits = gpuModel.ForwardLogits(inputTokens))
            {
                gpuLogitsAfterStep = logits.AsSpan().ToArray();
            }

            lossGpuStep1 = gpuModel.ForwardLossAndBackward(inputTokens, targetTokens);
            foreach (var p in gpuModel.TrainableParameters)
            {
                gpuGrads.Add(p.Grad!.AsSpan().ToArray());
            }
        }

        double logitCos = ComputeCosineSimilarity(cpuLogitsAfterStep, gpuLogitsAfterStep, out float logitMaxDiff);
        double minGradCos = ComputeMinGradCosine(cpuGrads, gpuGrads, out float gradMaxDiff);
        _output.WriteLine($"[GPU PiSSA+LoRA+ {gpuDevice} {label}] step0LossDiff={MathF.Abs(lossCpuStep0 - lossGpuStep0):E3} | step1LossDiff={MathF.Abs(lossCpuStep1 - lossGpuStep1):E3} ({lossGpuStep0:F4}->{lossGpuStep1:F4}) | logitCos={logitCos:F7} (maxDiff={logitMaxDiff:E3}) | minGradCos={minGradCos:F7} (maxDiff={gradMaxDiff:E3})");

        Assert.True(lossGpuStep1 < lossGpuStep0, $"{label} PiSSA+LoRA+ loss did not drop on {gpuDevice}: {lossGpuStep0:F4} -> {lossGpuStep1:F4}");
        Assert.True(MathF.Abs(lossCpuStep0 - lossGpuStep0) < 5e-4f, $"{label} step0 loss mismatch: CPU={lossCpuStep0}, GPU={lossGpuStep0}");
        Assert.True(MathF.Abs(lossCpuStep1 - lossGpuStep1) < 5e-4f, $"{label} step1 loss mismatch: CPU={lossCpuStep1}, GPU={lossGpuStep1}");
        Assert.True(logitCos >= 0.9999, $"{label} PiSSA logit cosine {logitCos:F7} < 0.9999");
        Assert.True(minGradCos >= 0.9995, $"{label} PiSSA grad cosine {minGradCos:F7} < 0.9995");
    }

    private void VerifyPissaTrainSaveLoadMerge(string ggufPath, string workDir, int[] inputTokens, int[] targetTokens)
    {
        Directory.CreateDirectory(workDir);
        string adapterDir = Path.Combine(workDir, "pissa_adapter");
        string stdAdapterDir = Path.Combine(workDir, "std_adapter");
        string mergedPath = Path.Combine(workDir, "merged_pissa.gguf");

        float[] trainedLogits;
        using (var model = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Pissa, Seed = 77 }, device: "cpu"))
        using (var opt = new StatefulAdamW(model.TrainableParameters, lr: 5e-4f, weightDecay: 0f, parameterLrMultipliers: model.GetLoraPlusLrMultipliers(8.0f)))
        {
            float loss0 = model.ForwardLossAndBackward(inputTokens, targetTokens);
            opt.Step();
            opt.ZeroGrad();
            float loss1 = model.ForwardLossAndBackward(inputTokens, targetTokens);
            opt.Step();
            opt.ZeroGrad();
            float loss2 = model.ForwardLossAndBackward(inputTokens, targetTokens);
            opt.Step();
            Assert.True(loss2 < loss0, $"PiSSA loss did not decrease: {loss0:F4} -> {loss1:F4} -> {loss2:F4}");

            using (var logits = model.ForwardLogits(inputTokens))
            {
                trainedLogits = logits.AsSpan().ToArray();
            }

            model.SaveAdapter(adapterDir);
        }

        string cfgJson = File.ReadAllText(Path.Combine(adapterDir, "adapter_config.json"));
        Assert.Contains("\"init_lora_weights\": \"pissa\"", cfgJson);

        // Load saved PiSSA adapter into a Standard-initialized model -> must match trained logits exactly
        using (var reloaded = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Standard, Seed = 1 }, device: "cpu"))
        {
            reloaded.LoadAdapter(adapterDir);
            using var reloadedLogits = reloaded.ForwardLogits(inputTokens);
            float reloadMaxDiff = MaxAbsDiff(trainedLogits, reloadedLogits.AsSpan());
            Assert.True(reloadMaxDiff < 1e-5f, $"PiSSA Save/Load logit mismatch: maxDiff={reloadMaxDiff:E4}");
        }

        // Loading a Standard adapter into a PiSSA-initialized model must clear PiSSA residuals cleanly
        float[] stdExpectedLogits;
        using (var stdSrc = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Standard, Seed = 9 }, device: "cpu"))
        {
            stdSrc.SaveAdapter(stdAdapterDir);
            using var logits = stdSrc.ForwardLogits(inputTokens);
            stdExpectedLogits = logits.AsSpan().ToArray();
        }
        using (var pissaTarget = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Pissa, Seed = 77 }, device: "cpu"))
        {
            pissaTarget.LoadAdapter(stdAdapterDir);
            using var logits = pissaTarget.ForwardLogits(inputTokens);
            float stdDiff = MaxAbsDiff(stdExpectedLogits, logits.AsSpan());
            Assert.True(stdDiff < 1e-5f, $"Loading standard adapter into PiSSA model left stale residual: maxDiff={stdDiff:E4}");
        }

        // Merge PiSSA adapter into standalone GGUF (F32 for lossless precision verification)
        var mergeResult = GgufMerger.Merge(
            ggufPath,
            Path.Combine(adapterDir, "adapter_model.bin"),
            mergedPath,
            new GgufMerger.MergeOptions { TargetQuantization = TargetQuantization.F32, ProgressCallback = _ => { } });
        Assert.True(mergeResult.AdaptedTensorCount > 0);

        using (var mergedModel = GgufLoraModel.Load(mergedPath, new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Standard, Seed = 1 }, device: "cpu"))
        using (var mergedLogits = mergedModel.ForwardLogits(inputTokens))
        {
            double cos = ComputeCosineSimilarity(trainedLogits, mergedLogits.AsSpan(), out float mergeMaxDiff);
            _output.WriteLine($"[PiSSA Merge {Path.GetFileName(workDir)}] adapted={mergeResult.AdaptedTensorCount} | cos={cos:F7} | maxDiff={mergeMaxDiff:E4}");
            Assert.True(cos >= 0.99999, $"PiSSA merged GGUF cosine {cos:F7} < 0.99999");
            Assert.True(mergeMaxDiff < 2e-4f, $"PiSSA merged GGUF maxDiff {mergeMaxDiff:E4} >= 2e-4");
        }
    }

    private static void VerifyLoraPlusMultipliers(GgufLoraModel model, float ratio)
    {
        float[] mults = model.GetLoraPlusLrMultipliers(ratio);
        Assert.Equal(model.TrainableParameters.Count, mults.Length);
        Assert.True(mults.Length >= 2 && mults.Length % 2 == 0);
        for (int i = 0; i < mults.Length; i += 2)
        {
            Assert.Equal(1.0f, mults[i]);
            Assert.Equal(ratio, mults[i + 1]);
        }
    }

    private static byte[] QuantizeMatrix(float[] wFp32, int inDim, int outDim, GgufType quantType)
    {
        int rowBytes = quantType switch
        {
            GgufType.F32 => inDim * sizeof(float),
            GgufType.Q8_0 => (inDim / 32) * sizeof(BlockQ8_0),
            GgufType.Q4_0 => (inDim / 32) * sizeof(BlockQ4_0),
            GgufType.Q4_K => (inDim / 256) * sizeof(BlockQ4_K),
            _ => throw new NotSupportedException(quantType.ToString())
        };

        byte[] dst = new byte[outDim * rowBytes];
        fixed (float* pSrc = wFp32)
        fixed (byte* pDst = dst)
        {
            for (int r = 0; r < outDim; r++)
            {
                float* rowSrc = pSrc + r * inDim;
                byte* rowDst = pDst + r * rowBytes;
                switch (quantType)
                {
                    case GgufType.F32:
                        Buffer.MemoryCopy(rowSrc, rowDst, (ulong)rowBytes, (ulong)rowBytes);
                        break;
                    case GgufType.Q8_0:
                        GgufMerger.QuantizeRowQ8_0(rowSrc, (BlockQ8_0*)rowDst, inDim);
                        break;
                    case GgufType.Q4_0:
                        GgufMerger.QuantizeRowQ4_0(rowSrc, (BlockQ4_0*)rowDst, inDim);
                        break;
                    case GgufType.Q4_K:
                        GgufMerger.QuantizeRowQ4_K(rowSrc, (BlockQ4_K*)rowDst, inDim);
                        break;
                }
            }
        }
        return dst;
    }

    private static float L2Norm(ReadOnlySpan<float> v)
    {
        double sum = 0.0;
        for (int i = 0; i < v.Length; i++) sum += (double)v[i] * v[i];
        return (float)Math.Sqrt(sum);
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > max) max = d;
        }
        return max;
    }

    private static double ComputeCosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b, out float maxDiff)
    {
        double dot = 0.0, normA = 0.0, normB = 0.0;
        maxDiff = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            normA += (double)a[i] * a[i];
            normB += (double)b[i] * b[i];
            float d = MathF.Abs(a[i] - b[i]);
            if (d > maxDiff) maxDiff = d;
        }
        if (normA < 1e-18 && normB < 1e-18) return 1.0;
        return dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
    }

    private static double ComputeMinGradCosine(List<float[]> aList, List<float[]> bList, out float maxDiff)
    {
        double minCos = 1.0;
        maxDiff = 0f;
        for (int i = 0; i < aList.Count; i++)
        {
            double c = ComputeCosineSimilarity(aList[i], bList[i], out float md);
            if (md > maxDiff) maxDiff = md;
            if (c < minCos) minCos = c;
        }
        return minCos;
    }

    private static void TryDeleteDir(string path)
    {
        try { if (Directory.Exists(path)) Directory.Delete(path, recursive: true); }
        catch { /* best-effort temp cleanup */ }
    }
}
