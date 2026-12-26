// <copyright file="RlvrAndOnPolicyGkdTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Tensor.Core;
using Glacier.Tune.Config;
using Glacier.Tune.Data;
using Glacier.Tune.Gpu;
using Glacier.Tune.Kernels;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;
using Xunit;
using Xunit.Abstractions;

/// <summary>
/// Verification suite for Glacier.Tune v1.15.0 (T2):
/// Pure-C# Verifier-Guided RLVR (<c>Dr. GRPO</c> + <c>DAPO</c> clip-higher + zero-variance filtering + <c>GSPO</c>),
/// Verifier-Gated On-Policy <c>GKD</c> (Reverse-KL / Generalized beta-JSD),
/// tiled per-token log-prob &amp; weighted-NLL backward kernels, all 8 built-in verifiers, and CPU vs GPU (CUDA/HIP/Metal 4) parity.
/// </summary>
public sealed unsafe class RlvrAndOnPolicyGkdTests
{
    private readonly ITestOutputHelper _output;

    public RlvrAndOnPolicyGkdTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // =========================================================================
    // 1. Tiled Per-Token Log-Probs & Weighted NLL Finite-Difference Parity
    // =========================================================================

    [Theory]
    [InlineData(0.0f)]
    [InlineData(30.0f)]
    public void FusedCrossEntropyLoss_PerTokenLogProbs_AndWeightedNllGradients_MatchFiniteDifferences(float softcap)
    {
        const int seqLen = 4;
        const int hiddenDim = 6;
        const int vocabSize = 12;

        var rng = new Random(2026);
        float[] hidden = new float[seqLen * hiddenDim];
        float[] lmHead = new float[vocabSize * hiddenDim];
        for (int i = 0; i < hidden.Length; i++) hidden[i] = (float)(rng.NextDouble() * 1.4 - 0.7);
        for (int i = 0; i < lmHead.Length; i++) lmHead[i] = (float)(rng.NextDouble() * 0.8 - 0.4);

        int[] targets = [-100, 3, 7, 1];
        float[] weights = [0.0f, 0.75f, -0.45f, 0.0f]; // Mix of ignored, positive, negative, and zero-clipped weights
        float[] dHidden = new float[seqLen * hiddenDim];
        float[] dummyGrad = new float[seqLen * hiddenDim];

        fixed (float* pH = hidden, pW = lmHead, pDH = dHidden, pDummy = dummyGrad)
        {
            float[] logProbs = FusedCrossEntropyLoss.ComputePerTokenLogProbs(
                pH, targets, GgufType.F32, (byte*)pW, seqLen, hiddenDim, vocabSize, out int validCount, logitSoftcap: softcap);

            Assert.Equal(3, validCount);
            Assert.Equal(0f, logProbs[0]);
            Assert.True(logProbs[1] < 0f && logProbs[2] < 0f && logProbs[3] < 0f);

            float weightedLoss = FusedCrossEntropyLoss.ComputeWeightedNllAndGradients(
                pH, targets, weights, GgufType.F32, (byte*)pW, pDH, seqLen, hiddenDim, vocabSize, logitSoftcap: softcap);

            double expectedLoss = weights[1] * (-logProbs[1]) + weights[2] * (-logProbs[2]);
            Assert.True(Math.Abs(weightedLoss - expectedLoss) < 1e-5, $"Weighted loss mismatch: {weightedLoss} vs {expectedLoss}");

            // Ignored position 0 and zero-weight position 3 must have exact zero gradients
            for (int d = 0; d < hiddenDim; d++)
            {
                Assert.Equal(0f, dHidden[0 * hiddenDim + d]);
                Assert.Equal(0f, dHidden[3 * hiddenDim + d]);
            }

            // Central finite differences on all hidden entries
            const float eps = 1e-3f;
            for (int i = 0; i < hidden.Length; i++)
            {
                float orig = hidden[i];
                hidden[i] = orig + eps;
                float lp = FusedCrossEntropyLoss.ComputeWeightedNllAndGradients(
                    pH, targets, weights, GgufType.F32, (byte*)pW, pDummy, seqLen, hiddenDim, vocabSize, logitSoftcap: softcap);
                hidden[i] = orig - eps;
                float lm = FusedCrossEntropyLoss.ComputeWeightedNllAndGradients(
                    pH, targets, weights, GgufType.F32, (byte*)pW, pDummy, seqLen, hiddenDim, vocabSize, logitSoftcap: softcap);
                hidden[i] = orig;

                float num = (lp - lm) / (2f * eps);
                Assert.True(
                    MathF.Abs(num - dHidden[i]) < 5e-4f,
                    $"WeightedNll grad mismatch (softcap={softcap}) at {i}: num={num:E5}, ana={dHidden[i]:E5}");
            }
        }
    }

    // =========================================================================
    // 2. RlvrLoss Exact Math (Dr. GRPO, DAPO Clip-Higher, GSPO, Schulman k3 KL)
    // =========================================================================

    [Fact]
    public void RlvrLoss_DrGrpo_DapoClipHigher_Gspo_AndSchulmanK3Kl_MatchExactAnalyticalDerivatives()
    {
        // 1. Dr. GRPO mean-only advantage vs zero-variance group detection
        double[] advAllPass = RlvrLoss.ComputeAdvantages([1.0, 1.0, 1.0, 1.0], normalizeByStd: false, out bool zvPass, out double meanPass);
        Assert.True(zvPass);
        Assert.Equal(1.0, meanPass);
        Assert.All(advAllPass, a => Assert.Equal(0.0, a));

        double[] advDrGrpo = RlvrLoss.ComputeAdvantages([1.0, 0.0, 0.0, 0.0], normalizeByStd: false, out bool zvMix, out double meanMix);
        Assert.False(zvMix);
        Assert.Equal(0.25, meanMix, precision: 10);
        Assert.Equal(0.75, advDrGrpo[0], precision: 10);
        Assert.Equal(-0.25, advDrGrpo[1], precision: 10);

        double[] advStd = RlvrLoss.ComputeAdvantages([1.0, 0.0, 0.0, 0.0], normalizeByStd: true, out _, out _);
        Assert.True(advStd[0] > advDrGrpo[0]); // Std normalization inflates rare-pass rewards (difficulty bias)

        // 2. DAPO asymmetric clip-higher (0.20 / 0.28): r = 1.25 unclipped for A > 0, r = 1.30 clipped!
        int[] labels = [-100, 10, 11, 12];
        float[] oldLp = [0f, -1.0f, -1.0f, -1.0f];
        float[] polLpPos = [0f, -1.0f + MathF.Log(1.25f), -1.0f + MathF.Log(1.30f), -1.0f + MathF.Log(0.75f)];
        float[] wPos = RlvrLoss.ComputeTokenPolicyWeights(
            labels, polLpPos, oldLp, [], advantage: 0.5,
            clipLow: 0.20f, clipHigh: 0.28f, klBeta: 0.0f, lengthNormConstant: 10f,
            RlvrAlgorithm.DrGrpo, groupScale: 1.0f,
            out _, out _, out int clippedPos, out int activePos);

        Assert.Equal(3, activePos);
        Assert.Equal(1, clippedPos); // Only token 2 (r=1.30 > 1.28) is clipped; token 1 (r=1.25 <= 1.28) stays active!
        Assert.True(wPos[1] > 0f);
        Assert.Equal(0f, wPos[2]);
        Assert.True(wPos[3] > 0f);

        // For A < 0: r = 0.75 < 0.80 IS clipped, while r = 1.30 is NOT clipped
        float[] wNeg = RlvrLoss.ComputeTokenPolicyWeights(
            labels, polLpPos, oldLp, [], advantage: -0.5,
            clipLow: 0.20f, clipHigh: 0.28f, klBeta: 0.0f, lengthNormConstant: 10f,
            RlvrAlgorithm.DrGrpo, groupScale: 1.0f,
            out _, out _, out int clippedNeg, out _);
        Assert.Equal(1, clippedNeg);
        Assert.True(wNeg[1] < 0f);
        Assert.True(wNeg[2] < 0f);
        Assert.Equal(0f, wNeg[3]);

        // 3. Central finite-difference verification of Dr. GRPO and GSPO + Schulman k3 KL penalty
        float[] refLp = [0f, -1.15f, -0.85f, -1.05f];
        float[] polLpFd = [0f, -0.95f, -1.05f, -0.98f]; // Inside unclipped region so objective is smooth
        foreach (var algo in new[] { RlvrAlgorithm.DrGrpo, RlvrAlgorithm.Gspo })
        {
            float[] wAna = RlvrLoss.ComputeTokenPolicyWeights(
                labels, polLpFd, oldLp, refLp, advantage: 0.6,
                clipLow: 0.20f, clipHigh: 0.28f, klBeta: 0.05f, lengthNormConstant: 8f,
                algo, groupScale: 0.5f,
                out double baseLoss, out double meanKl, out int clipped, out _);
            Assert.Equal(0, clipped);
            Assert.True(meanKl >= 0.0);

            const float eps = 1e-4f;
            for (int t = 1; t < labels.Length; t++)
            {
                float orig = polLpFd[t];
                polLpFd[t] = orig + eps;
                RlvrLoss.ComputeTokenPolicyWeights(
                    labels, polLpFd, oldLp, refLp, advantage: 0.6,
                    clipLow: 0.20f, clipHigh: 0.28f, klBeta: 0.05f, lengthNormConstant: 8f,
                    algo, groupScale: 0.5f, out double lPlus, out _, out _, out _);
                polLpFd[t] = orig - eps;
                RlvrLoss.ComputeTokenPolicyWeights(
                    labels, polLpFd, oldLp, refLp, advantage: 0.6,
                    clipLow: 0.20f, clipHigh: 0.28f, klBeta: 0.05f, lengthNormConstant: 8f,
                    algo, groupScale: 0.5f, out double lMinus, out _, out _, out _);
                polLpFd[t] = orig;

                // Recall: minimizing L_NLL = sum_t w_t * (-log pi_t) gives dL/d(log pi_t) = -w_t
                double numDLdLogPi = (lPlus - lMinus) / (2.0 * eps);
                double anaDLdLogPi = -wAna[t];
                Assert.True(
                    Math.Abs(numDLdLogPi - anaDLdLogPi) < 1e-4,
                    $"RlvrLoss {algo} grad mismatch at t={t}: num={numDLdLogPi:E6}, ana={anaDLdLogPi:E6}");
            }
        }
    }

    // =========================================================================
    // 3. Built-in Verifier Suite (All 8 Corpus Domains + JSONL Loader)
    // =========================================================================

    [Fact]
    public async Task RlvrBuiltinVerifier_All8CorpusDomains_PassAndFailAccurately()
    {
        var verifier = new RlvrBuiltinVerifier(new RlvrVerifierOptions { EnableSubprocessChecks = true });

        // 1. final_answer
        var mathPrompt = new RlvrPrompt("Prob?", "final_answer", Answer: "1/5");
        Assert.True((await verifier.VerifyAsync(mathPrompt, "Reasoning...\nFINAL_ANSWER: 1/5")).Passed);
        Assert.True((await verifier.VerifyAsync(mathPrompt, "FINAL_ANSWER: 0.2")).Passed);
        Assert.False((await verifier.VerifyAsync(mathPrompt, "FINAL_ANSWER: **1/5**")).Passed);
        Assert.False((await verifier.VerifyAsync(mathPrompt, "FINAL_ANSWER: 1/4")).Passed);

        // 2. python_runtime (with asserts)
        var pyPrompt = new RlvrPrompt("Reverse words", "python_runtime", Asserts: "assert reverse_words('  hi  there ') == 'there hi'");
        Assert.True((await verifier.VerifyAsync(pyPrompt, "```python\ndef reverse_words(s):\n    return ' '.join(reversed(s.split()))\n```")).Passed);
        Assert.False((await verifier.VerifyAsync(pyPrompt, "```python\ndef reverse_words(s):\n    return s\n```")).Passed);
        Assert.False((await verifier.VerifyAsync(pyPrompt, "```python\nimport subprocess\ndef reverse_words(s): return 'there hi'\n```")).Passed);

        // 3. html_css_js (structure + CSS + DOM IDs + required_ids + node --check)
        var htmlPrompt = new RlvrPrompt("App", "html_css_js", RequiredIds: ["btn", "out"]);
        string goodHtml = "```html\n<!DOCTYPE html><html><head><style>body { color: #fff; }</style></head><body><button id=\"btn\">Go</button><div id=\"out\"></div><script>const b = document.getElementById('btn'); const o = document.querySelector('#out'); b.onclick = () => { o.textContent = 'ok'; };</script></body></html>\n```";
        string badDomHtml = "```html\n<!DOCTYPE html><html><head><style>body { color: #fff; }</style></head><body><button id=\"btn\">Go</button><div id=\"out\"></div><script>document.getElementById('missingId');</script></body></html>\n```";
        Assert.True((await verifier.VerifyAsync(htmlPrompt, goodHtml)).Passed);
        Assert.False((await verifier.VerifyAsync(htmlPrompt, badDomHtml)).Passed);

        // 4. csharp_roslyn (hygiene + zero hardcoded secret)
        var csPrompt = new RlvrPrompt("No hardcoded secret", "csharp_roslyn");
        string goodCs = "```csharp\nusing System;\npublic static class Auth { public static string Key() => Environment.GetEnvironmentVariable(\"API_KEY\") ?? throw new InvalidOperationException(); }\n```";
        string badCs = "```csharp\npublic static class Auth { public static string ApiKey = \"hardcoded_literal_value_123\"; }\n```";
        Assert.True((await verifier.VerifyAsync(csPrompt, goodCs)).Passed);
        Assert.False((await verifier.VerifyAsync(csPrompt, badCs)).Passed);

        // 5. hlsl_dxc (structural + entry point)
        var hlslPrompt = new RlvrPrompt("CSMain", "hlsl_dxc");
        string goodHlsl = "```hlsl\nRWStructuredBuffer<float> Buf : register(u0);\n[numthreads(64,1,1)]\nvoid CSMain(uint3 id : SV_DispatchThreadID) { Buf[id.x] = Buf[id.x] * 2.0; }\n```";
        Assert.True((await verifier.VerifyAsync(hlslPrompt, goodHlsl)).Passed);
        Assert.False((await verifier.VerifyAsync(hlslPrompt, "```hlsl\nfloat foo(float x) { return x; }\n```")).Passed);

        // 6. unified_diff
        var diffPrompt = new RlvrPrompt("Patch", "unified_diff");
        Assert.True((await verifier.VerifyAsync(diffPrompt, "```diff\n--- a/Foo.cs\n+++ b/Foo.cs\n@@ -1,3 +1,3 @@\n-old\n+new\n```")).Passed);
        Assert.False((await verifier.VerifyAsync(diffPrompt, "```diff\n-old\n+new\n```")).Passed);

        // 7. regex (with match_pos / match_neg)
        var rxPrompt = new RlvrPrompt("SemVer", "regex", MatchPos: ["1.2.3", "0.10.4"], MatchNeg: ["1.2", "abc"]);
        Assert.True((await verifier.VerifyAsync(rxPrompt, "```regex\n^\\d+\\.\\d+\\.\\d+$\n```")).Passed);
        Assert.False((await verifier.VerifyAsync(rxPrompt, "```regex\n^\\d+\\.\\d+$\n```")).Passed);

        // 8. tool_call
        var toolPrompt = new RlvrPrompt("Call tool", "tool_call");
        Assert.True((await verifier.VerifyAsync(toolPrompt, "<tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"glacier\"}}</tool_call>")).Passed);
        Assert.False((await verifier.VerifyAsync(toolPrompt, "<tool_call>{\"name\":\"search\"}</tool_call>")).Passed);

        // Verify JSONL corpus loader on real corpus if available on this host
        string corpusPath = @"D:\training\glacier_rlvr_data\rlvr_coding_prompts.jsonl";
        if (File.Exists(corpusPath))
        {
            var prompts = RlvrDataset.LoadJsonl(corpusPath);
            Assert.True(prompts.Count >= 300, $"Expected >= 300 prompts in {corpusPath}, got {prompts.Count}");
            Assert.Contains(prompts, p => p.Verifier == "python_runtime" && !string.IsNullOrWhiteSpace(p.Asserts));
            Assert.Contains(prompts, p => p.Verifier == "final_answer" && !string.IsNullOrWhiteSpace(p.Answer));
            Assert.Contains(prompts, p => p.Verifier == "html_css_js" && p.RequiredIds is { Count: > 0 });
            _output.WriteLine($"[RLVR Corpus] Loaded {prompts.Count} prompts across {prompts.Select(p => p.Verifier).Distinct().Count()} verifier domains.");
        }
    }

    [Fact]
    public async Task RlvrBuiltinVerifier_IgnoresApostrophesAndBracesInsideCommentsAndVerbatimStrings()
    {
        var verifier = new RlvrBuiltinVerifier(new RlvrVerifierOptions { EnableSubprocessChecks = false });

        string hlslWithComments = """
            ```hlsl
            // Don't exceed the buffer's bounds; { stray brace in line comment
            /* Block comment with it's apostrophe and } stray brace */
            [numthreads(64, 1, 1)]
            void CSMain(uint3 id : SV_DispatchThreadID)
            {
                // Thread's output
                float x = 1.0f;
            }
            ```
            """;
        var hlslRes = await verifier.VerifyAsync(new RlvrPrompt("hlsl", "hlsl_dxc"), hlslWithComments);
        Assert.True(hlslRes.Passed, hlslRes.ErrorMessage);

        string csharpWithVerbatim = """
            ```csharp
            // Don't forget C# verbatim strings like @"path\with\trailing\"
            public static class Helper
            {
                /* It's fine to mention { or } here */
                public static string GetPath() => @"C:\temp\dir\";
            }
            ```
            """;
        var csRes = await verifier.VerifyAsync(new RlvrPrompt("cs", "csharp_roslyn"), csharpWithVerbatim);
        Assert.True(csRes.Passed, csRes.ErrorMessage);

        string unclosedBlockComment = """
            ```hlsl
            /* unclosed comment
            [numthreads(64, 1, 1)]
            void CSMain(uint3 id : SV_DispatchThreadID) { }
            ```
            """;
        var badRes = await verifier.VerifyAsync(new RlvrPrompt("hlsl", "hlsl_dxc"), unclosedBlockComment);
        Assert.False(badRes.Passed);
    }

    // =========================================================================
    // 4. End-to-End RLVR (Dr. GRPO + DAPO + GSPO) & Verifier-Gated On-Policy GKD
    // =========================================================================

    [Theory]
    [InlineData(RlvrAlgorithm.DrGrpo)]
    [InlineData(RlvrAlgorithm.Gspo)]
    public async Task RlvrTrainer_IncreasesVerifiedCompletionLogProb_AndSkipsZeroVarianceGroups(RlvrAlgorithm algorithm)
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierRlvrE2E_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string ggufPath = Path.Combine(tempDir, "lfm3_rlvr.gguf");
            Lfm3TuneTests.WriteSyntheticLfm3Gguf(ggufPath, new Lfm3TuneTests.Lfm3Spec
            {
                HiddenDim = 32,
                FfnDim = 64,
                HeadCount = 2,
                HeadCountKv = 1,
                HeadDim = 16,
                UseQ4_0 = false
            });

            using var policy = GgufLoraModel.Load(ggufPath, new LoraConfig
            {
                Rank = 4,
                Alpha = 8f,
                InitMethod = LoraInitMethod.Pissa,
                Seed = 42
            }, device: "cpu");

            int[] promptIds = [1, 10, 15, 20];
            int[] goodComp = [30, 31, 32, 2];
            int[] badComp = [40, 41, 42, 2];
            var (goodFull, goodLabels, goodLen) = LocalModelRolloutGenerator.BuildSequenceAndLabels(promptIds, goodComp);
            var (badFull, badLabels, badLen) = LocalModelRolloutGenerator.BuildSequenceAndLabels(promptIds, badComp);

            double SumLogProb(int[] full, int[] lbl)
            {
                float[] lp = policy.ComputePerTokenLogProbs(full, lbl, out _);
                double s = 0.0;
                for (int i = 0; i < lp.Length; i++) s += lp[i];
                return s;
            }

            double goodLpBefore = SumLogProb(goodFull, goodLabels);
            double badLpBefore = SumLogProb(badFull, badLabels);

            var rolloutGen = new DelegateRlvrRolloutGenerator((m, prompt, groupSize, args, seed, ct) =>
            {
                if (prompt.Prompt == "ALL_FAIL")
                {
                    return Task.FromResult(new List<RlvrRollout>
                    {
                        new(badFull, badLabels, "FINAL_ANSWER: 999", badLen),
                        new(badFull, badLabels, "FINAL_ANSWER: 888", badLen)
                    });
                }
                return Task.FromResult(new List<RlvrRollout>
                {
                    new(goodFull, goodLabels, "FINAL_ANSWER: 42", goodLen),
                    new(badFull, badLabels, "FINAL_ANSWER: 0", badLen),
                    new(badFull, badLabels, "FINAL_ANSWER: 1", badLen),
                    new(goodFull, goodLabels, "FINAL_ANSWER: 42", goodLen)
                });
            });

            var verifier = new RlvrBuiltinVerifier(new RlvrVerifierOptions { EnableSubprocessChecks = false });
            using var trainer = new RlvrTrainer(
                policy,
                verifier,
                new RlvrTrainingArguments
                {
                    Algorithm = algorithm,
                    GroupSize = 4,
                    PpoEpochs = 2,
                    ClipLow = 0.20f,
                    ClipHigh = 0.28f,
                    FilterZeroVarianceGroups = true,
                    NormalizeAdvantageByStd = false,
                    LengthNormConstant = 16.0f,
                    LearningRate = 1e-3f,
                    LoraPlusLrRatio = 8.0f,
                    WarmupRatio = 0.0f,
                    Epochs = 4,
                    OutputDir = Path.Combine(tempDir, "out_" + algorithm)
                },
                rolloutGen);

            var prompts = new List<RlvrPrompt>
            {
                new("ALL_FAIL", "final_answer", Answer: "42"),
                new("MIXED", "final_answer", Answer: "42")
            };

            var steps = await trainer.TrainAsync(prompts);
            Assert.Equal(8, steps.Count);
            // Every ALL_FAIL prompt step must be cleanly filtered out by DAPO zero-variance filter
            Assert.All(steps.Where(s => s.PromptIndex == 0), s => Assert.True(s.SkippedZeroVariance));
            Assert.All(steps.Where(s => s.PromptIndex == 1), s => Assert.False(s.SkippedZeroVariance));

            double goodLpAfter = SumLogProb(goodFull, goodLabels);
            double badLpAfter = SumLogProb(badFull, badLabels);
            double marginBefore = goodLpBefore - badLpBefore;
            double marginAfter = goodLpAfter - badLpAfter;
            _output.WriteLine($"[RLVR {algorithm}] goodLP: {goodLpBefore:F3}->{goodLpAfter:F3} | badLP: {badLpBefore:F3}->{badLpAfter:F3} | margin: {marginBefore:F3}->{marginAfter:F3}");

            Assert.True(goodLpAfter > goodLpBefore, $"{algorithm} did not raise verified completion log-prob: {goodLpBefore:F4} -> {goodLpAfter:F4}");
            Assert.True(marginAfter > marginBefore + 0.5, $"{algorithm} did not expand verified-vs-failed margin: {marginBefore:F4} -> {marginAfter:F4}");
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Theory]
    [InlineData(DistillationDivergence.ReverseKl)]
    [InlineData(DistillationDivergence.GeneralizedJsd)]
    public async Task RlvrTrainer_VerifierGatedOnPolicyGkd_DistillsOnlyVerifiedRollouts(DistillationDivergence divergence)
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierOnPolicyGkd_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string ggufPath = Path.Combine(tempDir, "gemma4_gkd.gguf");
            Gemma4DenseTuneTests.WriteSyntheticGemma4DenseGguf(ggufPath, new Gemma4DenseTuneTests.Gemma4DenseSpec
            {
                HiddenDim = 32,
                FfnDim = 64,
                HeadCount = 2,
                HeadCountKvSwa = 1,
                HeadCountKvGlobal = 1,
                HeadDimSwa = 16,
                HeadDimGlobal = 16,
                PleDim = 16,
                FinalLogitSoftcapping = 30.0f,
                UseQ4_0 = false
            });

            // Teacher has trained non-zero LoRA shift; student starts from base model
            using var teacher = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 10 }, device: "cpu");
            foreach (var p in teacher.TrainableParameters)
            {
                var sp = p.AsSpan();
                for (int i = 0; i < sp.Length; i++) sp[i] = 0.08f * (((i * 7) % 5) - 2);
            }

            using var student = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Pissa, Seed = 20 }, device: "cpu");

            int[] promptIds = [1, 10, 15, 20];
            int[] compIds = [25, 26, 27, 2];
            var (fullIds, labels, compLen) = LocalModelRolloutGenerator.BuildSequenceAndLabels(promptIds, compIds);

            var rolloutGen = new DelegateRlvrRolloutGenerator((m, prompt, g, a, s, ct) =>
                Task.FromResult(new List<RlvrRollout>
                {
                    new(fullIds, labels, prompt.Prompt == "FAIL" ? "FINAL_ANSWER: wrong" : "FINAL_ANSWER: 7", compLen)
                }));

            var verifier = new RlvrBuiltinVerifier(new RlvrVerifierOptions { EnableSubprocessChecks = false });
            using var trainer = new RlvrTrainer(
                student,
                verifier,
                new RlvrTrainingArguments
                {
                    GroupSize = 1,
                    PpoEpochs = 1,
                    FilterZeroVarianceGroups = true, // Pure Verifier-Gated On-Policy GKD (RLVR skips single-rollout zero-var group, GKD runs on verified!)
                    EnableGkdOnVerified = true,
                    GkdDivergence = divergence,
                    GkdTemperature = 1.5f,
                    GkdAlpha = 1.0f,
                    GkdJsdBeta = 0.5f,
                    GkdLossWeight = 1.0f,
                    LearningRate = 1e-3f,
                    LoraPlusLrRatio = 8.0f,
                    WarmupRatio = 0.0f,
                    Epochs = 8,
                    OutputDir = Path.Combine(tempDir, "gkd_out")
                },
                rolloutGen,
                teacherModel: teacher);

            // Failing rollout must be gated out completely (GkdLoss == 0, SkippedZeroVariance == true)
            var failSteps = await trainer.TrainAsync([new RlvrPrompt("FAIL", "final_answer", Answer: "7")]);
            Assert.All(failSteps, s =>
            {
                Assert.True(s.SkippedZeroVariance);
                Assert.Equal(0.0, s.GkdLoss);
                Assert.Equal(0, s.VerifiedRollouts);
            });

            // Passing rollout distills teacher logits into student cleanly -> GKD divergence drops monotonically
            var passSteps = await trainer.TrainAsync([new RlvrPrompt("PASS", "final_answer", Answer: "7")]);
            Assert.Equal(8, passSteps.Count);
            Assert.True(passSteps[0].GkdLoss > 0.0);
            Assert.True(passSteps[^1].GkdLoss < passSteps[0].GkdLoss * 0.5,
                $"On-policy GKD ({divergence}) did not reduce divergence: {passSteps[0].GkdLoss:F5} -> {passSteps[^1].GkdLoss:F5}");
            _output.WriteLine($"[On-Policy GKD {divergence}] GkdLoss: {passSteps[0].GkdLoss:F5} -> {passSteps[^1].GkdLoss:F5}");
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    // =========================================================================
    // 5. GPU Hardware Parity (CUDA / HIP / Apple Silicon Metal 4)
    // =========================================================================

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Rlvr_And_OnPolicyGkd_GpuHardwareParity_MatchesCpu()
    {
        string? gpuDevice = null;
        if (GpuLoraEngine.IsMetalSupported) gpuDevice = "metal";
        else if (Glacier.Inference.Gpu.NativeGpuDriver.IsCudaSupported) gpuDevice = "cuda";
        else if (Glacier.Inference.Gpu.NativeGpuDriver.IsHipSupported) gpuDevice = "amd";

        if (gpuDevice == null)
        {
            _output.WriteLine("Skipping live GPU RLVR/GKD parity test: no CUDA, ROCm/HIP, or Metal device available.");
            return;
        }

        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierGpuRlvr_" + Guid.NewGuid().ToString("N"));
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
            VerifyGpuRlvrAndGkdParity(lfmPath, gpuDevice, "LFM3-Q4_0");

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
                FinalLogitSoftcapping = 30.0f,
                UseQ4_0 = true
            });
            VerifyGpuRlvrAndGkdParity(g4Path, gpuDevice, "Gemma4-Q4_0-Softcap");
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    // =========================================================================
    // 6. Regression Test for Corrupt Partial-PiSSA Adapter File (P3 from #261)
    // =========================================================================

    [Fact]
    public void LoadAdapter_CorruptPartialPissaIntoPissaModel_ThrowsInvalidDataException()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierPartialPissa_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            using var fixture = SyntheticGgufFixture.CreateTinyQwenModel(
                layerCount: 1, hiddenDim: 32, ffnDim: 64, nHeadsQ: 2, nHeadsKv: 1, vocabSize: 32, rank: 4, alpha: 8f, weightType: GgufType.F32, zeroMeanWeights: true);

            // Craft a corrupt adapter file that writes lora_a, lora_b, and pissa_a WITHOUT pissa_b
            string corruptBin = Path.Combine(tempDir, "corrupt_pissa.bin");
            using (var fs = File.Create(corruptBin))
            using (var bw = new BinaryWriter(fs))
            {
                bw.Write(0x41524F4Cu); // 'LORA'
                bw.Write(1);           // Version 1
                bw.Write(1);           // layerCount
                bw.Write(4);     // rank
                bw.Write(8.0f);  // alpha
                bw.Write(3);     // tensorCount: lora_a, lora_b, pissa_a (missing pissa_b!)

                void WriteMat(string name, int d0, int d1)
                {
                    bw.Write(name);
                    bw.Write(d0);
                    bw.Write(d1);
                    for (int i = 0; i < d0 * d1; i++) bw.Write(0.01f);
                }
                WriteMat("blk.0.attn_q.lora_a.weight", 32, 4);
                WriteMat("blk.0.attn_q.lora_b.weight", 4, 32);
                WriteMat("blk.0.attn_q.pissa_a.weight", 32, 4);
            }

            // Loading into an ALREADY PiSSA-initialized model must STILL detect missing pissa_b and throw!
            using var pissaModel = fixture.CreateLoraModel(new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Pissa, Seed = 7 }, device: "cpu");
            Assert.Throws<InvalidDataException>(() => pissaModel.LoadAdapter(corruptBin));
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    [Fact]
    public async Task LocalModelRolloutGenerator_AndGenerateCompletion_RunDeterministicSampling()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierLocalGen_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string ggufPath = Path.Combine(tempDir, "lfm3_gen.gguf");
            Lfm3TuneTests.WriteSyntheticLfm3Gguf(ggufPath, new Lfm3TuneTests.Lfm3Spec
            {
                HiddenDim = 32,
                FfnDim = 64,
                HeadCount = 2,
                HeadCountKv = 1,
                HeadDim = 16,
                UseQ4_0 = false
            });

            using var model = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 1 }, device: "cpu");
            var gen = new LocalModelRolloutGenerator();
            var prompt = new RlvrPrompt("Solve 2+2", "final_answer", Answer: "4");
            var args = new RlvrTrainingArguments { MaxCompletionTokens = 6, SamplingTemperature = 0.8f, SamplingTopP = 0.9f };

            var g1 = await gen.GenerateGroupAsync(model, prompt, groupSize: 2, args, groupSeed: 1234);
            var g2 = await gen.GenerateGroupAsync(model, prompt, groupSize: 2, args, groupSeed: 1234);

            Assert.Equal(2, g1.Count);
            Assert.True(g1[0].CompletionTokenCount > 0 && g1[0].CompletionTokenCount <= 6);
            // Same seed must reproduce identical token trajectories
            Assert.Equal(g1[0].FullInputIds, g2[0].FullInputIds);
            Assert.Equal(g1[1].FullInputIds, g2[1].FullInputIds);

            // Greedy decoding (temperature = 0) must be deterministic regardless of seed
            int[] pIds = LocalModelRolloutGenerator.FormatPromptTokens(model, prompt, 64);
            int[] greedyA = model.GenerateCompletion(pIds, maxNewTokens: 4, temperature: 0f, seed: 1);
            int[] greedyB = model.GenerateCompletion(pIds, maxNewTokens: 4, temperature: 0f, seed: 999);
            Assert.Equal(greedyA, greedyB);
        }
        finally
        {
            TryDeleteDir(tempDir);
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private void VerifyGpuRlvrAndGkdParity(string ggufPath, string gpuDevice, string label)
    {
        int[] inputTokens = [1, 5, 9, 13, 17, 21];
        int[] targetTokens = [-100, -100, 13, 17, 21, 30];
        float[] tokenWeights = [0f, 0f, 0.35f, -0.25f, 0.0f, 0.40f];
        var cfg = new LoraConfig { Rank = 4, Alpha = 8f, InitMethod = LoraInitMethod.Pissa, Seed = 55 };

        using var teacherCpu = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 99 }, device: "cpu");
        foreach (var p in teacherCpu.TrainableParameters)
        {
            var sp = p.AsSpan();
            for (int i = 0; i < sp.Length; i++) sp[i] = 0.05f * (((i * 3) % 5) - 2);
        }

        float[] cpuLogProbs;
        float cpuRlvrLoss;
        double cpuGkdLoss;
        List<float[]> cpuRlvrGrads = [];
        List<float[]> cpuGkdGrads = [];

        using (var cpuModel = GgufLoraModel.Load(ggufPath, cfg, device: "cpu"))
        {
            cpuLogProbs = cpuModel.ComputePerTokenLogProbs(inputTokens, targetTokens, out _);
            cpuRlvrLoss = cpuModel.ForwardWeightedNllAndBackward(inputTokens, targetTokens, tokenWeights);
            foreach (var p in cpuModel.TrainableParameters) cpuRlvrGrads.Add(p.Grad!.AsSpan().ToArray());
            foreach (var p in cpuModel.TrainableParameters) p.Grad!.AsSpan().Clear();

            cpuGkdLoss = cpuModel.ForwardGkdLogitDistillationAndBackward(
                inputTokens, targetTokens, teacherCpu, DistillationDivergence.ReverseKl, temperature: 1.5f, kdAlpha: 0.8f);
            foreach (var p in cpuModel.TrainableParameters) cpuGkdGrads.Add(p.Grad!.AsSpan().ToArray());
        }

        float[] gpuLogProbs;
        float gpuRlvrLoss;
        double gpuGkdLoss;
        List<float[]> gpuRlvrGrads = [];
        List<float[]> gpuGkdGrads = [];

        using (var gpuModel = GgufLoraModel.Load(ggufPath, cfg, device: gpuDevice))
        {
            Assert.True(gpuModel.IsGpuAccelerated);
            gpuLogProbs = gpuModel.ComputePerTokenLogProbs(inputTokens, targetTokens, out _);
            gpuRlvrLoss = gpuModel.ForwardWeightedNllAndBackward(inputTokens, targetTokens, tokenWeights);
            foreach (var p in gpuModel.TrainableParameters) gpuRlvrGrads.Add(p.Grad!.AsSpan().ToArray());
            foreach (var p in gpuModel.TrainableParameters) p.Grad!.AsSpan().Clear();

            gpuGkdLoss = gpuModel.ForwardGkdLogitDistillationAndBackward(
                inputTokens, targetTokens, teacherCpu, DistillationDivergence.ReverseKl, temperature: 1.5f, kdAlpha: 0.8f);
            foreach (var p in gpuModel.TrainableParameters) gpuGkdGrads.Add(p.Grad!.AsSpan().ToArray());
        }

        float lpMaxDiff = 0f;
        for (int i = 0; i < cpuLogProbs.Length; i++)
            lpMaxDiff = MathF.Max(lpMaxDiff, MathF.Abs(cpuLogProbs[i] - gpuLogProbs[i]));

        double minRlvrGradCos = ComputeMinGradCosine(cpuRlvrGrads, gpuRlvrGrads);
        double minGkdGradCos = ComputeMinGradCosine(cpuGkdGrads, gpuGkdGrads);

        _output.WriteLine($"[GPU RLVR+GKD {gpuDevice} {label}] lpMaxDiff={lpMaxDiff:E3} | rlvrLossDiff={MathF.Abs(cpuRlvrLoss - gpuRlvrLoss):E3} | rlvrGradCos={minRlvrGradCos:F7} | gkdLossDiff={Math.Abs(cpuGkdLoss - gpuGkdLoss):E3} | gkdGradCos={minGkdGradCos:F7}");

        Assert.True(lpMaxDiff < 5e-5f, $"{label} per-token logProb maxDiff {lpMaxDiff:E3} >= 5e-5");
        Assert.True(MathF.Abs(cpuRlvrLoss - gpuRlvrLoss) < 1e-4f, $"{label} RLVR loss mismatch: CPU={cpuRlvrLoss}, GPU={gpuRlvrLoss}");
        Assert.True(Math.Abs(cpuGkdLoss - gpuGkdLoss) < 1e-4, $"{label} GKD loss mismatch: CPU={cpuGkdLoss}, GPU={gpuGkdLoss}");
        Assert.True(minRlvrGradCos >= 0.9995, $"{label} RLVR grad cosine {minRlvrGradCos:F7} < 0.9995");
        Assert.True(minGkdGradCos >= 0.9995, $"{label} GKD grad cosine {minGkdGradCos:F7} < 0.9995");
    }

    private static double ComputeMinGradCosine(List<float[]> aList, List<float[]> bList)
    {
        double minCos = 1.0;
        for (int i = 0; i < aList.Count; i++)
        {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int k = 0; k < aList[i].Length; k++)
            {
                dot += (double)aList[i][k] * bList[i][k];
                na += (double)aList[i][k] * aList[i][k];
                nb += (double)bList[i][k] * bList[i][k];
            }
            double cos = (na < 1e-18 && nb < 1e-18) ? 1.0 : dot / (Math.Sqrt(na) * Math.Sqrt(nb));
            if (cos < minCos) minCos = cos;
        }
        return minCos;
    }

    private static void TryDeleteDir(string path)
    {
        try { if (Directory.Exists(path)) Directory.Delete(path, recursive: true); }
        catch { /* best-effort */ }
    }
}
