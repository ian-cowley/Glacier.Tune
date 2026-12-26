// <copyright file="RlvrTrainer.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Trainer;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Tune.Data;
using Glacier.Tune.Diagnostics;
using Glacier.Tune.Kernels;
using Glacier.Tune.Model;

/// <summary>
/// Policy-gradient clipping and importance-ratio formulation for <see cref="RlvrTrainer"/>.
/// </summary>
public enum RlvrAlgorithm
{
    /// <summary>
    /// <c>Dr. GRPO</c> (arXiv:2503.20783) length-unbiased mean-only advantage + <c>DAPO</c> (arXiv:2503.14476)
    /// asymmetric clip-higher (<c>eps_low = 0.20, eps_high = 0.28</c>) with token-level importance ratios.
    /// </summary>
    DrGrpo = 0,

    /// <summary>
    /// <c>GSPO</c> (arXiv:2507.18071) sequence-level geometric-mean importance ratio clipping
    /// <c>r_seq = exp((1 / L) * sum_t (log pi_theta(y_t) - log pi_old(y_t)))</c>.
    /// </summary>
    Gspo = 1
}

/// <summary>
/// Hyperparameters for <see cref="RlvrTrainer"/> (Dr. GRPO / DAPO / GSPO + optional Verifier-Gated On-Policy GKD).
/// </summary>
public sealed class RlvrTrainingArguments
{
    public RlvrAlgorithm Algorithm { get; set; } = RlvrAlgorithm.DrGrpo;

    /// <summary>Number of on-policy completions sampled per prompt group (<c>G</c>).</summary>
    public int GroupSize { get; set; } = 4;

    /// <summary>Number of inner policy-gradient optimization epochs per prompt batch (<c>&gt;= 1</c>).</summary>
    public int PpoEpochs { get; set; } = 1;

    /// <summary>DAPO lower clipping threshold (<c>1 - ClipLow</c>, default <c>0.20</c>).</summary>
    public float ClipLow { get; set; } = 0.20f;

    /// <summary>DAPO upper clip-higher threshold (<c>1 + ClipHigh</c>, default <c>0.28</c>).</summary>
    public float ClipHigh { get; set; } = 0.28f;

    /// <summary>
    /// Dr. GRPO eliminates difficulty bias by NOT dividing advantages by group reward std (<c>false</c> by default).
    /// </summary>
    public bool NormalizeAdvantageByStd { get; set; } = false;

    /// <summary>
    /// DAPO dynamic sampling: skip prompt groups where all rollouts have identical reward (zero variance).
    /// </summary>
    public bool FilterZeroVarianceGroups { get; set; } = true;

    /// <summary>
    /// Dr. GRPO constant response-length denominator (eliminates variable-length reward dilution).
    /// Set <c>&lt;= 0</c> to fall back to per-response completion token count.
    /// </summary>
    public float LengthNormConstant { get; set; } = 256.0f;

    /// <summary>Optional Schulman k3 KL-to-reference penalty weight (<c>0.0</c> by default per DAPO/Dr. GRPO).</summary>
    public float KlBeta { get; set; } = 0.0f;

    /// <summary>Maximum new tokens generated per rollout when using <see cref="LocalModelRolloutGenerator"/>.</summary>
    public int MaxCompletionTokens { get; set; } = 256;

    /// <summary>Maximum prompt sequence length before completion.</summary>
    public int MaxPromptTokens { get; set; } = 1024;

    public float SamplingTemperature { get; set; } = 0.7f;
    public float SamplingTopP { get; set; } = 0.95f;
    public int Seed { get; set; } = 42;

    // Optimizer & schedule
    public float LearningRate { get; set; } = 1e-5f;
    public float LoraPlusLrRatio { get; set; } = 8.0f;
    public float Beta1 { get; set; } = 0.9f;
    public float Beta2 { get; set; } = 0.999f;
    public float Eps { get; set; } = 1e-8f;
    public float WeightDecay { get; set; } = 0.01f;
    public float MaxGradNorm { get; set; } = 1.0f;
    public float WarmupRatio { get; set; } = 0.05f;
    public int Epochs { get; set; } = 1;
    public int? MaxSteps { get; set; } = null;
    public bool CheckpointActivations { get; set; } = false;
    public int SaveSteps { get; set; } = 0;
    public int LoggingSteps { get; set; } = 1;
    public string OutputDir { get; set; } = "rlvr_adapter";

    // Verifier-Gated On-Policy GKD (arXiv:2306.13649)
    public bool EnableGkdOnVerified { get; set; } = false;
    public DistillationDivergence GkdDivergence { get; set; } = DistillationDivergence.ReverseKl;
    public float GkdTemperature { get; set; } = 1.0f;
    public float GkdAlpha { get; set; } = 1.0f;
    public float GkdJsdBeta { get; set; } = 0.5f;
    public float GkdLossWeight { get; set; } = 0.5f;
}

/// <summary>
/// A single sampled rollout sequence ready for verification and RLVR/GKD backpropagation.
/// </summary>
public sealed record RlvrRollout(
    int[] FullInputIds,
    int[] Labels,
    string CompletionText,
    int CompletionTokenCount);

/// <summary>
/// Per-step telemetry returned by <see cref="RlvrTrainer"/>.
/// </summary>
public sealed record RlvrStepResult(
    int Step,
    int PromptIndex,
    bool SkippedZeroVariance,
    double MeanReward,
    double PassRate,
    double SurrogateLoss,
    double GkdLoss,
    double MeanKl,
    double ClippedFraction,
    int VerifiedRollouts,
    int TotalRollouts,
    double StepDurationMs);

/// <summary>
/// Pluggable rollout generator interface. Implementations can decode locally via <see cref="LocalModelRolloutGenerator"/>
/// or delegate to an external fast inference server (e.g. <c>Glacier.Serve</c> / <c>strix-serve</c>).
/// </summary>
public interface IRlvrRolloutGenerator
{
    Task<List<RlvrRollout>> GenerateGroupAsync(
        GgufLoraModel policyModel,
        RlvrPrompt prompt,
        int groupSize,
        RlvrTrainingArguments args,
        int groupSeed,
        CancellationToken ct = default);
}

/// <summary>
/// Delegate rollout generator for external servers or deterministic unit tests.
/// </summary>
public sealed class DelegateRlvrRolloutGenerator : IRlvrRolloutGenerator
{
    private readonly Func<GgufLoraModel, RlvrPrompt, int, RlvrTrainingArguments, int, CancellationToken, Task<List<RlvrRollout>>> _fn;

    public DelegateRlvrRolloutGenerator(
        Func<GgufLoraModel, RlvrPrompt, int, RlvrTrainingArguments, int, CancellationToken, Task<List<RlvrRollout>>> fn)
    {
        _fn = fn ?? throw new ArgumentNullException(nameof(fn));
    }

    public Task<List<RlvrRollout>> GenerateGroupAsync(
        GgufLoraModel policyModel,
        RlvrPrompt prompt,
        int groupSize,
        RlvrTrainingArguments args,
        int groupSeed,
        CancellationToken ct = default)
        => _fn(policyModel, prompt, groupSize, args, groupSeed, ct);
}

/// <summary>
/// Pure-C# local autoregressive rollout generator backed directly by <see cref="GgufLoraModel.GenerateCompletion"/>.
/// </summary>
public sealed class LocalModelRolloutGenerator : IRlvrRolloutGenerator
{
    public Task<List<RlvrRollout>> GenerateGroupAsync(
        GgufLoraModel policyModel,
        RlvrPrompt prompt,
        int groupSize,
        RlvrTrainingArguments args,
        int groupSeed,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(policyModel);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(args);

        int[] promptIds = FormatPromptTokens(policyModel, prompt, args.MaxPromptTokens);
        var rollouts = new List<RlvrRollout>(groupSize);

        for (int g = 0; g < groupSize; g++)
        {
            ct.ThrowIfCancellationRequested();
            int rolloutSeed = unchecked(groupSeed + g * 7919);
            int[] completionIds = policyModel.GenerateCompletion(
                promptIds,
                args.MaxCompletionTokens,
                args.SamplingTemperature,
                args.SamplingTopP,
                seed: rolloutSeed);

            string completionText = policyModel.Tokenizer.Decode(completionIds);
            var (fullInputIds, labels, validCompletionCount) = BuildSequenceAndLabels(promptIds, completionIds);
            rollouts.Add(new RlvrRollout(fullInputIds, labels, completionText, validCompletionCount));
        }

        return Task.FromResult(rollouts);
    }

    public static int[] FormatPromptTokens(GgufLoraModel model, RlvrPrompt prompt, int maxPromptTokens)
    {
        var tokenizer = model.Tokenizer;
        bool isGemma4 = model.Weights.ArchitectureFamily == Glacier.Inference.Model.UniversalArchitecture.Gemma4;

        var sb = new System.Text.StringBuilder();
        if (prompt.Messages is { Count: > 0 })
        {
            foreach (var msg in prompt.Messages)
            {
                if (isGemma4)
                {
                    string role = string.Equals(msg.Role, "assistant", StringComparison.OrdinalIgnoreCase) ? "model" : msg.Role;
                    sb.Append("<|turn>").Append(role).Append('\n').Append(msg.Content).Append("<turn|>\n");
                }
                else
                {
                    sb.Append("<|im_start|>").Append(msg.Role).Append('\n').Append(msg.Content).Append("<|im_end|>\n");
                }
            }
        }
        else
        {
            if (isGemma4)
            {
                sb.Append("<|turn>user\n").Append(prompt.Prompt).Append("<turn|>\n");
            }
            else
            {
                sb.Append("<|im_start|>user\n").Append(prompt.Prompt).Append("<|im_end|>\n");
            }
        }

        sb.Append(isGemma4 ? "<|turn>model\n" : "<|im_start|>assistant\n");
        int[] encoded = tokenizer.Encode(sb.ToString());
        if (encoded.Length > maxPromptTokens && maxPromptTokens > 0)
        {
            int[] trimmed = new int[maxPromptTokens];
            Array.Copy(encoded, encoded.Length - maxPromptTokens, trimmed, 0, maxPromptTokens);
            return trimmed;
        }
        return encoded.Length > 0 ? encoded : [Math.Max(0, tokenizer.BosTokenId)];
    }

    /// <summary>
    /// Concatenates <paramref name="promptIds"/> and <paramref name="completionIds"/> into causal LM
    /// <c>(FullInputIds, ShiftedLabels)</c> where prompt positions are masked (<c>-100</c>) and only
    /// completion token predictions are supervised.
    /// </summary>
    public static (int[] FullInputIds, int[] Labels, int ValidCompletionCount) BuildSequenceAndLabels(
        ReadOnlySpan<int> promptIds,
        ReadOnlySpan<int> completionIds)
    {
        int totalLen = promptIds.Length + completionIds.Length;
        if (totalLen < 2 || completionIds.IsEmpty)
        {
            return (promptIds.ToArray(), CreateIgnoredLabels(promptIds.Length), 0);
        }

        int[] inputIds = new int[totalLen];
        promptIds.CopyTo(inputIds);
        completionIds.CopyTo(inputIds.AsSpan(promptIds.Length));

        int[] labels = CreateIgnoredLabels(totalLen);
        int validCount = 0;
        // Token at index (promptLen - 1 + k) predicts completionIds[k] for k in [0, completionIds.Length)
        int firstPredictPos = Math.Max(0, promptIds.Length - 1);
        for (int t = firstPredictPos; t < totalLen - 1; t++)
        {
            labels[t] = inputIds[t + 1];
            validCount++;
        }

        return (inputIds, labels, validCount);
    }

    private static int[] CreateIgnoredLabels(int length)
    {
        int[] labels = new int[length];
        Array.Fill(labels, ChatMlDataset.IgnoreIndex);
        return labels;
    }
}

/// <summary>
/// Exact analytical objective and policy-gradient weight math for
/// <c>Dr. GRPO</c> (length-unbiased mean-only advantage), <c>DAPO</c> (asymmetric clip-higher <c>0.20/0.28</c> +
/// zero-variance group filtering), <c>GSPO</c> (sequence geometric-mean ratio clipping), and Schulman k3 KL penalty.
/// </summary>
public static class RlvrLoss
{
    private const double MinRatioLogDelta = -20.0;
    private const double MaxRatioLogDelta = 20.0;

    /// <summary>
    /// Computes group advantages. By default (<paramref name="normalizeByStd"/> = <c>false</c>, Dr. GRPO),
    /// computes mean-only <c>A_i = R_i - mean(R)</c> without dividing by <c>std(R)</c>.
    /// </summary>
    public static double[] ComputeAdvantages(
        ReadOnlySpan<double> rewards,
        bool normalizeByStd,
        out bool isZeroVariance,
        out double meanReward)
    {
        int n = rewards.Length;
        if (n == 0)
        {
            isZeroVariance = true;
            meanReward = 0.0;
            return [];
        }

        double sum = 0.0;
        double minR = double.PositiveInfinity;
        double maxR = double.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            double r = rewards[i];
            if (!double.IsFinite(r))
                throw new ArgumentOutOfRangeException(nameof(rewards), $"Non-finite reward at index {i}: {r}");
            sum += r;
            if (r < minR) minR = r;
            if (r > maxR) maxR = r;
        }

        meanReward = sum / n;
        isZeroVariance = (maxR - minR) <= 1e-12;

        double[] adv = new double[n];
        if (isZeroVariance)
        {
            return adv; // all zeros
        }

        double invStd = 1.0;
        if (normalizeByStd)
        {
            double varSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double d = rewards[i] - meanReward;
                varSum += d * d;
            }
            double std = Math.Sqrt(varSum / n);
            invStd = 1.0 / (std + 1e-8);
        }

        for (int i = 0; i < n; i++)
        {
            adv[i] = (rewards[i] - meanReward) * invStd;
        }
        return adv;
    }

    /// <summary>
    /// Computes exact per-token NLL weights <c>w_t</c> for <see cref="FusedCrossEntropyLoss.ComputeWeightedNllAndGradients"/>
    /// such that minimizing <c>sum_t w_t * (-log pi_theta(y_t))</c> produces the exact analytical gradient of:
    /// <list type="bullet">
    ///   <item><description><c>Dr. GRPO / DAPO</c>: <c>L = -(1 / normDenom) * sum_t min(r_t A, clip(r_t, 1-eps_low, 1+eps_high) A) + (beta / normDenom) * sum_t k3_KL_t</c></description></item>
    ///   <item><description><c>GSPO</c>: <c>L = -(L_seq / normDenom) * min(r_seq A, clip(r_seq, 1-eps_low, 1+eps_high) A) + (beta / normDenom) * sum_t k3_KL_t</c>, where <c>r_seq = exp((1 / L_seq) * sum_t (log pi_theta(y_t) - log pi_old(y_t)))</c></description></item>
    /// </list>
    /// </summary>
    public static float[] ComputeTokenPolicyWeights(
        ReadOnlySpan<int> labels,
        ReadOnlySpan<float> policyLogProbs,
        ReadOnlySpan<float> oldLogProbs,
        ReadOnlySpan<float> refLogProbs,
        double advantage,
        float clipLow,
        float clipHigh,
        float klBeta,
        float lengthNormConstant,
        RlvrAlgorithm algorithm,
        float groupScale,
        out double surrogateLoss,
        out double meanKl,
        out int clippedTokens,
        out int activeTokens)
    {
        if (clipLow < 0f || !float.IsFinite(clipLow))
            throw new ArgumentOutOfRangeException(nameof(clipLow), "ClipLow must be finite and non-negative.");
        if (clipHigh < 0f || !float.IsFinite(clipHigh))
            throw new ArgumentOutOfRangeException(nameof(clipHigh), "ClipHigh must be finite and non-negative.");
        if (klBeta < 0f || !float.IsFinite(klBeta))
            throw new ArgumentOutOfRangeException(nameof(klBeta), "KlBeta must be finite and non-negative.");

        int seqLen = labels.Length;
        float[] weights = new float[seqLen];
        activeTokens = 0;
        for (int t = 0; t < seqLen; t++)
        {
            if (labels[t] >= 0) activeTokens++;
        }

        if (activeTokens == 0)
        {
            surrogateLoss = 0.0;
            meanKl = 0.0;
            clippedTokens = 0;
            return weights;
        }

        double denom = lengthNormConstant > 0f ? (double)lengthNormConstant : (double)activeTokens;
        double invDenom = groupScale / denom;
        double lowBound = Math.Max(0.0, 1.0 - clipLow);
        double highBound = 1.0 + clipHigh;

        double pgLossSum = 0.0;
        double klSum = 0.0;
        clippedTokens = 0;
        bool hasRef = klBeta > 0f && !refLogProbs.IsEmpty;

        if (algorithm == RlvrAlgorithm.Gspo)
        {
            // Sequence-level geometric mean ratio: r_seq = exp((1 / L) * sum_t (log pi - log pi_old))
            double meanLogRatio = 0.0;
            for (int t = 0; t < seqLen; t++)
            {
                if (labels[t] < 0) continue;
                meanLogRatio += (double)policyLogProbs[t] - (double)oldLogProbs[t];
            }
            meanLogRatio /= activeTokens;
            double rSeq = Math.Exp(Math.Clamp(meanLogRatio, MinRatioLogDelta, MaxRatioLogDelta));
            double rClip = Math.Clamp(rSeq, lowBound, highBound);

            double unclippedObj = rSeq * advantage;
            double clippedObj = rClip * advantage;
            bool isClipped = (advantage > 0.0 && rSeq > highBound) || (advantage < 0.0 && rSeq < lowBound);
            if (isClipped) clippedTokens = activeTokens;

            // Total sequence objective = L * min(r_seq * A, r_clip * A); derivative wrt each token log pi_t is r_seq * A (if unclipped)
            pgLossSum = -activeTokens * Math.Min(unclippedObj, clippedObj);
            double tokenPgWeight = isClipped ? 0.0 : (rSeq * advantage);

            for (int t = 0; t < seqLen; t++)
            {
                if (labels[t] < 0) continue;
                double w = tokenPgWeight;
                if (hasRef)
                {
                    double delta = Math.Clamp((double)refLogProbs[t] - (double)policyLogProbs[t], MinRatioLogDelta, MaxRatioLogDelta);
                    double expDelta = Math.Exp(delta);
                    klSum += expDelta - delta - 1.0;
                    // d(k3_KL)/d(log pi) = 1 - exp(delta) => NLL weight = -dL/d(log pi) = exp(delta) - 1
                    w += klBeta * (expDelta - 1.0);
                }
                weights[t] = (float)(w * invDenom);
            }
        }
        else
        {
            // Token-level Dr. GRPO + DAPO asymmetric clip-higher
            for (int t = 0; t < seqLen; t++)
            {
                if (labels[t] < 0) continue;
                double logRatio = Math.Clamp((double)policyLogProbs[t] - (double)oldLogProbs[t], MinRatioLogDelta, MaxRatioLogDelta);
                double r = Math.Exp(logRatio);
                double rClip = Math.Clamp(r, lowBound, highBound);

                double unclippedObj = r * advantage;
                double clippedObj = rClip * advantage;
                bool isClipped = (advantage > 0.0 && r > highBound) || (advantage < 0.0 && r < lowBound);
                if (isClipped) clippedTokens++;

                pgLossSum += -Math.Min(unclippedObj, clippedObj);
                double w = isClipped ? 0.0 : (r * advantage);

                if (hasRef)
                {
                    double delta = Math.Clamp((double)refLogProbs[t] - (double)policyLogProbs[t], MinRatioLogDelta, MaxRatioLogDelta);
                    double expDelta = Math.Exp(delta);
                    klSum += expDelta - delta - 1.0;
                    w += klBeta * (expDelta - 1.0);
                }

                weights[t] = (float)(w * invDenom);
            }
        }

        surrogateLoss = (pgLossSum + klBeta * klSum) * invDenom;
        meanKl = klSum / activeTokens;
        return weights;
    }
}

/// <summary>
/// Pure-C# Verifier-Guided Reinforcement Learning (RLVR) trainer for <see cref="GgufLoraModel"/>
/// supporting <c>Dr. GRPO</c> (length-unbiased mean-only advantage), <c>DAPO</c> (asymmetric clip-higher <c>0.20/0.28</c> +
/// zero-variance group filtering), optional <c>GSPO</c> (sequence-level geometric-mean ratio clipping),
/// <c>LoRA+</c> asymmetric AdamW updates, and optional Verifier-Gated On-Policy <c>GKD</c> (Reverse-KL / Generalized beta-JSD).
/// </summary>
public sealed class RlvrTrainer : IDisposable
{
    private readonly GgufLoraModel _policyModel;
    private readonly IRlvrVerifier _verifier;
    private readonly IRlvrRolloutGenerator _rolloutGenerator;
    private readonly RlvrTrainingArguments _args;
    private readonly GgufLoraModel? _referenceModel;
    private readonly GgufLoraModel? _teacherModel;
    private readonly StatefulAdamW _optimizer;
    private bool _disposed;

    public GgufLoraModel PolicyModel => _policyModel;
    public RlvrTrainingArguments Args => _args;
    public StatefulAdamW Optimizer => _optimizer;

    public RlvrTrainer(
        GgufLoraModel policyModel,
        IRlvrVerifier verifier,
        RlvrTrainingArguments args,
        IRlvrRolloutGenerator? rolloutGenerator = null,
        GgufLoraModel? referenceModel = null,
        GgufLoraModel? teacherModel = null)
    {
        _policyModel = policyModel ?? throw new ArgumentNullException(nameof(policyModel));
        _verifier = verifier ?? throw new ArgumentNullException(nameof(verifier));
        _args = args ?? throw new ArgumentNullException(nameof(args));
        _rolloutGenerator = rolloutGenerator ?? new LocalModelRolloutGenerator();
        _referenceModel = referenceModel;
        _teacherModel = teacherModel;

        if (_args.GroupSize < 1)
            throw new ArgumentOutOfRangeException(nameof(args), "GroupSize must be >= 1.");
        if (_args.PpoEpochs < 1)
            throw new ArgumentOutOfRangeException(nameof(args), "PpoEpochs must be >= 1.");
        if (_args.EnableGkdOnVerified && _teacherModel == null)
            throw new ArgumentException("EnableGkdOnVerified is true, but teacherModel is null.", nameof(teacherModel));

        float[]? lrMults = _args.LoraPlusLrRatio != 1.0f
            ? _policyModel.GetLoraPlusLrMultipliers(_args.LoraPlusLrRatio)
            : null;
        _optimizer = new StatefulAdamW(
            _policyModel.TrainableParameters,
            lr: _args.LearningRate,
            beta1: _args.Beta1,
            beta2: _args.Beta2,
            eps: _args.Eps,
            weightDecay: _args.WeightDecay,
            parameterLrMultipliers: lrMults);
    }

    /// <summary>
    /// Executes RLVR (and optional Verifier-Gated On-Policy GKD) training over <paramref name="prompts"/>.
    /// </summary>
    public async Task<List<RlvrStepResult>> TrainAsync(
        IReadOnlyList<RlvrPrompt> prompts,
        Action<RlvrStepResult>? onStep = null,
        CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(prompts);
        if (prompts.Count == 0) return [];

        int plannedSteps = _args.MaxSteps.HasValue && _args.MaxSteps.Value > 0
            ? _args.MaxSteps.Value
            : Math.Max(1, _args.Epochs * prompts.Count);
        var results = new List<RlvrStepResult>(plannedSteps);
        int globalStep = 0;

        for (int epoch = 0; epoch < _args.Epochs; epoch++)
        {
            if (_args.MaxSteps.HasValue && globalStep >= _args.MaxSteps.Value) break;

            for (int pIdx = 0; pIdx < prompts.Count; pIdx++)
            {
                ct.ThrowIfCancellationRequested();
                if (_args.MaxSteps.HasValue && globalStep >= _args.MaxSteps.Value) break;

                var swStep = Stopwatch.StartNew();
                var prompt = prompts[pIdx];
                int groupSeed = unchecked(_args.Seed + epoch * 100003 + pIdx * 1009);

                // 1. Sample G on-policy rollouts
                var rollouts = await _rolloutGenerator.GenerateGroupAsync(
                    _policyModel, prompt, _args.GroupSize, _args, groupSeed, ct).ConfigureAwait(false);

                int gCount = rollouts.Count;
                if (gCount == 0) continue;

                // 2. Score every rollout via verifier
                var verifications = new RlvrVerificationResult[gCount];
                var rewards = new double[gCount];
                int verifiedCount = 0;
                for (int g = 0; g < gCount; g++)
                {
                    ct.ThrowIfCancellationRequested();
                    verifications[g] = await _verifier.VerifyAsync(prompt, rollouts[g].CompletionText, ct).ConfigureAwait(false);
                    rewards[g] = verifications[g].Reward;
                    if (verifications[g].Passed) verifiedCount++;
                }

                // 3. Compute Dr. GRPO advantages & check zero-variance group filter
                double[] advantages = RlvrLoss.ComputeAdvantages(
                    rewards, _args.NormalizeAdvantageByStd, out bool isZeroVariance, out double meanReward);
                double passRate = (double)verifiedCount / gCount;

                bool runRlvrUpdate = !(isZeroVariance && _args.FilterZeroVarianceGroups);
                bool runGkdUpdate = _args.EnableGkdOnVerified && _teacherModel != null && verifiedCount > 0;

                if (!runRlvrUpdate && !runGkdUpdate)
                {
                    swStep.Stop();
                    globalStep++;
                    var skipped = new RlvrStepResult(
                        globalStep, pIdx, SkippedZeroVariance: true, meanReward, passRate,
                        SurrogateLoss: 0.0, GkdLoss: 0.0, MeanKl: 0.0, ClippedFraction: 0.0,
                        verifiedCount, gCount, swStep.Elapsed.TotalMilliseconds);
                    results.Add(skipped);
                    onStep?.Invoke(skipped);
                    continue;
                }

                // 4. Snapshot old policy log-probs (and optional ref log-probs) once before inner PPO epochs
                float[][] oldLogProbs = new float[gCount][];
                float[][]? refLogProbs = (_args.KlBeta > 0f && _referenceModel != null) ? new float[gCount][] : null;
                if (runRlvrUpdate)
                {
                    for (int g = 0; g < gCount; g++)
                    {
                        var r = rollouts[g];
                        oldLogProbs[g] = r.CompletionTokenCount > 0
                            ? _policyModel.ComputePerTokenLogProbs(r.FullInputIds, r.Labels, out _)
                            : [];
                        if (refLogProbs != null)
                        {
                            refLogProbs[g] = r.CompletionTokenCount > 0
                                ? _referenceModel!.ComputePerTokenLogProbs(r.FullInputIds, r.Labels, out _)
                                : [];
                        }
                    }
                }

                // 5. Inner PPO/DAPO/GSPO update epochs (+ Verifier-Gated On-Policy GKD on epoch 0)
                double lastSurrogateLoss = 0.0;
                double lastGkdLoss = 0.0;
                double lastMeanKl = 0.0;
                double lastClippedFrac = 0.0;
                int innerEpochs = runRlvrUpdate ? _args.PpoEpochs : 1;

                for (int ppoEpoch = 0; ppoEpoch < innerEpochs; ppoEpoch++)
                {
                    _optimizer.ZeroGrad();
                    double epochPgLoss = 0.0;
                    double epochKlSum = 0.0;
                    int epochClipped = 0;
                    int epochActive = 0;
                    bool anyGradAccumulated = false;

                    if (runRlvrUpdate)
                    {
                        float groupScale = 1.0f / gCount;
                        for (int g = 0; g < gCount; g++)
                        {
                            var r = rollouts[g];
                            if (r.CompletionTokenCount <= 0) continue;
                            if (Math.Abs(advantages[g]) < 1e-12 && _args.KlBeta <= 0f) continue;

                            float[] curLogProbs = ppoEpoch == 0
                                ? oldLogProbs[g]
                                : _policyModel.ComputePerTokenLogProbs(r.FullInputIds, r.Labels, out _);

                            ReadOnlySpan<float> refSpan = refLogProbs != null ? refLogProbs[g] : ReadOnlySpan<float>.Empty;
                            float[] weights = RlvrLoss.ComputeTokenPolicyWeights(
                                r.Labels,
                                curLogProbs,
                                oldLogProbs[g],
                                refSpan,
                                advantages[g],
                                _args.ClipLow,
                                _args.ClipHigh,
                                _args.KlBeta,
                                _args.LengthNormConstant,
                                _args.Algorithm,
                                groupScale,
                                out double rollSurrogateLoss,
                                out double rollMeanKl,
                                out int rollClipped,
                                out int rollActive);

                            epochPgLoss += rollSurrogateLoss;
                            epochKlSum += rollMeanKl * rollActive;
                            epochClipped += rollClipped;
                            epochActive += rollActive;

                            if (rollActive > 0)
                            {
                                _policyModel.ForwardWeightedNllAndBackward(
                                    r.FullInputIds, r.Labels, weights, _args.CheckpointActivations);
                                anyGradAccumulated = true;
                            }
                        }
                    }

                    if (runGkdUpdate && ppoEpoch == 0)
                    {
                        double gkdSum = 0.0;
                        float gkdPerRolloutScale = _args.GkdLossWeight / verifiedCount;
                        for (int g = 0; g < gCount; g++)
                        {
                            if (!verifications[g].Passed || rollouts[g].CompletionTokenCount <= 0) continue;
                            double gkdL = _policyModel.ForwardGkdLogitDistillationAndBackward(
                                rollouts[g].FullInputIds,
                                rollouts[g].Labels,
                                _teacherModel!,
                                _args.GkdDivergence,
                                _args.GkdTemperature,
                                _args.GkdAlpha,
                                _args.GkdJsdBeta,
                                lossScale: gkdPerRolloutScale,
                                checkpointActivations: _args.CheckpointActivations);
                            gkdSum += gkdL;
                            anyGradAccumulated = true;
                        }
                        lastGkdLoss = gkdSum / verifiedCount;
                    }

                    if (anyGradAccumulated)
                    {
                        _optimizer.LearningRate = LoraTrainer.ComputeCosineLr(
                            globalStep + 1,
                            plannedSteps,
                            _args.LearningRate,
                            _args.WarmupRatio,
                            minLr: _args.LearningRate * 0.1f);
                        StatefulAdamW.ClipGradients(_policyModel.TrainableParameters, _args.MaxGradNorm);
                        _optimizer.Step();
                    }

                    lastSurrogateLoss = epochPgLoss;
                    lastMeanKl = epochActive > 0 ? epochKlSum / epochActive : 0.0;
                    lastClippedFrac = epochActive > 0 ? (double)epochClipped / epochActive : 0.0;
                }

                swStep.Stop();
                globalStep++;
                var stepRes = new RlvrStepResult(
                    globalStep, pIdx, SkippedZeroVariance: false, meanReward, passRate,
                    lastSurrogateLoss, lastGkdLoss, lastMeanKl, lastClippedFrac,
                    verifiedCount, gCount, swStep.Elapsed.TotalMilliseconds);
                results.Add(stepRes);
                onStep?.Invoke(stepRes);

                if (_args.LoggingSteps <= 1 || globalStep % _args.LoggingSteps == 0 || globalStep == plannedSteps)
                {
                    GlacierDiagnostics.LogInformation(
                        $"[RLVR/{_args.Algorithm}] Step {globalStep}/{plannedSteps} | Pass={passRate:P0} ({verifiedCount}/{gCount}) | Loss={lastSurrogateLoss:F4} | GKD={lastGkdLoss:F4} | Clip={lastClippedFrac:P1} | KL={lastMeanKl:F4} | {swStep.Elapsed.TotalMilliseconds:F0}ms");
                }

                if (_args.SaveSteps > 0 && globalStep % _args.SaveSteps == 0 && !string.IsNullOrWhiteSpace(_args.OutputDir))
                {
                    string ckptDir = Path.Combine(_args.OutputDir, $"checkpoint-{globalStep}");
                    _policyModel.SaveAdapter(ckptDir);
                    _optimizer.SaveState(LoraTrainer.GetOptimizerStatePath(ckptDir));
                }
            }
        }

        if (!string.IsNullOrWhiteSpace(_args.OutputDir))
        {
            _policyModel.SaveAdapter(_args.OutputDir);
            _optimizer.SaveState(LoraTrainer.GetOptimizerStatePath(_args.OutputDir));
        }

        return results;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _optimizer.Dispose();
        }
    }
}
