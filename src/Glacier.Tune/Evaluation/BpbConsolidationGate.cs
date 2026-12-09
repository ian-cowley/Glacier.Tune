namespace Glacier.Tune.Evaluation;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;
using System.Threading;
using Glacier.Inference.Compression;
using Glacier.Inference.Engine;

/// <summary>
/// Configuration for <see cref="BpbConsolidationGate"/>, a label-free MDL / compression-ratio
/// anti-forgetting gate for continual learning (Pillar 16 Sleep / HOPE consolidation).
/// </summary>
public sealed class BpbGateOptions
{
    /// <summary>
    /// Minimum required reduction in held-out domain bits-per-byte (<c>BaselineDomainBpb - CandidateDomainBpb</c>)
    /// for a consolidated candidate to be accepted. Default: <c>0.02</c> bpb.
    /// </summary>
    public double MinDomainBpbImprovement { get; set; } = 0.02;

    /// <summary>
    /// Maximum tolerated regression in general anchor bits-per-byte (<c>CandidateAnchorBpb - BaselineAnchorBpb</c>)
    /// before rejecting the candidate for catastrophic forgetting. Default: <c>0.03</c> bpb.
    /// </summary>
    public double MaxAnchorBpbRegression { get; set; } = 0.03;

    /// <summary>Whether to feed the model's BOS token (when available) before each sample.</summary>
    public bool UseBosToken { get; set; } = true;

    /// <summary>
    /// When false (default), evaluates exact Shannon bits-per-byte (<c>-log2 P</c>).
    /// When true, evaluates fixed-point quantized CDF bits-per-byte.
    /// </summary>
    public bool UseQuantizedBpb { get; set; } = false;

    /// <summary>Optional explicit CDF precision bits (defaults to recommended power-of-two for vocab size).</summary>
    public int? PrecisionBits { get; set; } = null;

    /// <summary>
    /// Optional online adaptation settings (defaults to <see cref="OnlineAdaptationOptions.Disabled"/>
    /// so the gate measures pure weight-level consolidation gain).
    /// </summary>
    public OnlineAdaptationOptions? AdaptationOptions { get; set; } = null;
}

/// <summary>
/// Pre-tokenized evaluation sample with its exact UTF-8 byte count for byte-weighted MDL bpb scoring.
/// </summary>
public sealed record BpbTokenSample(int[] Tokens, int Utf8ByteCount, string? Label = null);

/// <summary>
/// Decision report emitted by <see cref="BpbConsolidationGate"/>.
/// </summary>
public sealed record BpbConsolidationGateReport
{
    public required bool Accepted { get; init; }
    public required string DecisionReason { get; init; }
    public required double BaselineDomainBpb { get; init; }
    public required double CandidateDomainBpb { get; init; }
    public required double BaselineAnchorBpb { get; init; }
    public required double CandidateAnchorBpb { get; init; }
    public required int DomainSampleCount { get; init; }
    public required int AnchorSampleCount { get; init; }
    public required long DomainBytesEvaluated { get; init; }
    public required long AnchorBytesEvaluated { get; init; }
    public required TimeSpan Elapsed { get; init; }

    /// <summary>Positive when candidate compresses held-out domain traces better than baseline.</summary>
    public double DomainBpbImprovement => BaselineDomainBpb - CandidateDomainBpb;

    /// <summary>Positive when candidate regresses (forgets) on the general anchor set.</summary>
    public double AnchorBpbRegression => CandidateAnchorBpb - BaselineAnchorBpb;

    /// <summary>Relative domain compression ratio multiplier (&gt; 1.0 means better compression).</summary>
    public double DomainCompressionRatioMultiplier =>
        CandidateDomainBpb > 0.0 && BaselineDomainBpb > 0.0 ? BaselineDomainBpb / CandidateDomainBpb : 1.0;

    public string FormatSummary()
    {
        var sb = new StringBuilder();
        sb.AppendLine("================================================================================");
        sb.AppendLine("            GLACIER.TUNE: BPB CONTINUAL-LEARNING CONSOLIDATION GATE             ");
        sb.AppendLine("================================================================================");
        sb.AppendLine($"  Decision:          {(Accepted ? "ACCEPTED" : "REJECTED")} ({DecisionReason})");
        sb.AppendLine($"  Domain Holdout:    {BaselineDomainBpb:F4} -> {CandidateDomainBpb:F4} bpb (gain={DomainBpbImprovement:+0.0000;-0.0000} bpb, {DomainCompressionRatioMultiplier:F3}x, {DomainSampleCount} samples / {DomainBytesEvaluated:N0} B)");
        sb.AppendLine($"  General Anchor:    {BaselineAnchorBpb:F4} -> {CandidateAnchorBpb:F4} bpb (regression={AnchorBpbRegression:+0.0000;-0.0000} bpb, {AnchorSampleCount} samples / {AnchorBytesEvaluated:N0} B)");
        sb.AppendLine($"  Elapsed:           {Elapsed.TotalMilliseconds:F1} ms");
        return sb.ToString();
    }
}

/// <summary>
/// Label-free continual-learning acceptance gate grounded in "Prediction = Compression" (MDL).
/// Evaluates a baseline model vs. a tuned/sleep-consolidated candidate model using
/// <see cref="TokenSurprisalScorer"/> on a held-out domain trace set and a general anchor set.
/// Accepts the candidate if and only if held-out domain bits-per-byte drops by at least
/// <see cref="BpbGateOptions.MinDomainBpbImprovement"/> without regressing on general anchor traces
/// by more than <see cref="BpbGateOptions.MaxAnchorBpbRegression"/>.
/// </summary>
public sealed class BpbConsolidationGate
{
    private readonly BpbGateOptions _options;

    public BpbConsolidationGate(BpbGateOptions? options = null)
    {
        _options = options ?? new BpbGateOptions();
        ValidateOptions(_options);
    }

    public BpbGateOptions Options => _options;

    /// <summary>
    /// Evaluates <paramref name="baselineModel"/> vs <paramref name="candidateModel"/> on pre-tokenized
    /// held-out domain samples and general anchor samples.
    /// </summary>
    public BpbConsolidationGateReport EvaluateTokens(
        INextTokenLogitProvider baselineModel,
        INextTokenLogitProvider candidateModel,
        IReadOnlyList<BpbTokenSample> domainSamples,
        IReadOnlyList<BpbTokenSample> anchorSamples,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(baselineModel);
        ArgumentNullException.ThrowIfNull(candidateModel);
        ArgumentNullException.ThrowIfNull(domainSamples);
        ArgumentNullException.ThrowIfNull(anchorSamples);

        if (domainSamples.Count == 0)
            throw new ArgumentException("At least one held-out domain sample is required.", nameof(domainSamples));
        if (anchorSamples.Count == 0)
            throw new ArgumentException("At least one general anchor sample is required.", nameof(anchorSamples));

        var sw = Stopwatch.StartNew();
        var adaptOpts = _options.AdaptationOptions ?? OnlineAdaptationOptions.Disabled;

        var baseScorer = new TokenSurprisalScorer(
            new NeuralProbabilityProvider(baselineModel, _options.PrecisionBits, adaptOpts));
        var candScorer = new TokenSurprisalScorer(
            new NeuralProbabilityProvider(candidateModel, _options.PrecisionBits, adaptOpts));

        (double baseDomainBpb, long domainBytes) = ScoreCorpusBpb(baseScorer, domainSamples, ct);
        (double candDomainBpb, _) = ScoreCorpusBpb(candScorer, domainSamples, ct);

        (double baseAnchorBpb, long anchorBytes) = ScoreCorpusBpb(baseScorer, anchorSamples, ct);
        (double candAnchorBpb, _) = ScoreCorpusBpb(candScorer, anchorSamples, ct);

        sw.Stop();
        return BuildDecisionReport(
            baseDomainBpb,
            candDomainBpb,
            baseAnchorBpb,
            candAnchorBpb,
            domainSamples.Count,
            anchorSamples.Count,
            domainBytes,
            anchorBytes,
            sw.Elapsed);
    }

    /// <summary>
    /// Evaluates two <see cref="ISpeculativeTarget"/> instances (e.g., <see cref="InferenceSession"/>
    /// before and after LoRA / Sleep consolidation) on raw UTF-8 text corpora.
    /// </summary>
    public BpbConsolidationGateReport EvaluateText(
        ISpeculativeTarget baselineTarget,
        ISpeculativeTarget candidateTarget,
        IReadOnlyList<string> domainTraces,
        IReadOnlyList<string> anchorTraces,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(baselineTarget);
        ArgumentNullException.ThrowIfNull(candidateTarget);
        ArgumentNullException.ThrowIfNull(domainTraces);
        ArgumentNullException.ThrowIfNull(anchorTraces);

        if (domainTraces.Count == 0)
            throw new ArgumentException("At least one held-out domain trace is required.", nameof(domainTraces));
        if (anchorTraces.Count == 0)
            throw new ArgumentException("At least one general anchor trace is required.", nameof(anchorTraces));

        var domainSamples = TokenizeTraces(baselineTarget, domainTraces);
        var anchorSamples = TokenizeTraces(baselineTarget, anchorTraces);

        return EvaluateTokens(
            new InferenceSessionLogitProvider(baselineTarget),
            new InferenceSessionLogitProvider(candidateTarget),
            domainSamples,
            anchorSamples,
            ct);
    }

    private (double Bpb, long TotalBytes) ScoreCorpusBpb(
        TokenSurprisalScorer scorer,
        IReadOnlyList<BpbTokenSample> samples,
        CancellationToken ct)
    {
        double totalBits = 0.0;
        long totalBytes = 0;

        for (int i = 0; i < samples.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            BpbTokenSample s = samples[i];
            if (s.Tokens.Length == 0 || s.Utf8ByteCount <= 0)
                continue;

            TokenSurprisalResult res = scorer.ScoreTokens(s.Tokens, s.Utf8ByteCount, _options.UseBosToken, ct);
            double bits = _options.UseQuantizedBpb ? res.TotalQuantizedBits : res.TotalExactBits;
            if (!double.IsFinite(bits))
                return (double.PositiveInfinity, totalBytes + s.Utf8ByteCount);

            totalBits += bits;
            totalBytes += s.Utf8ByteCount;
        }

        double bpb = totalBytes > 0 ? totalBits / totalBytes : 0.0;
        return (bpb, totalBytes);
    }

    private BpbConsolidationGateReport BuildDecisionReport(
        double baseDomainBpb,
        double candDomainBpb,
        double baseAnchorBpb,
        double candAnchorBpb,
        int domainCount,
        int anchorCount,
        long domainBytes,
        long anchorBytes,
        TimeSpan elapsed)
    {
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
        else if (anchorRegression > _options.MaxAnchorBpbRegression)
        {
            accepted = false;
            reason = $"REJECTED (Anchor Forgetting): Anchor regression {anchorRegression:+0.0000} bpb exceeds max allowed {_options.MaxAnchorBpbRegression:F4} bpb.";
        }
        else if (domainGain < _options.MinDomainBpbImprovement)
        {
            accepted = false;
            reason = $"REJECTED (Insufficient Domain Gain): Domain bpb improvement {domainGain:+0.0000} bpb is below minimum {_options.MinDomainBpbImprovement:F4} bpb.";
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
            DomainSampleCount = domainCount,
            AnchorSampleCount = anchorCount,
            DomainBytesEvaluated = domainBytes,
            AnchorBytesEvaluated = anchorBytes,
            Elapsed = elapsed
        };
    }

    private static List<BpbTokenSample> TokenizeTraces(ISpeculativeTarget target, IReadOnlyList<string> traces)
    {
        var list = new List<BpbTokenSample>(traces.Count);
        for (int i = 0; i < traces.Count; i++)
        {
            string text = traces[i] ?? string.Empty;
            int bytes = Encoding.UTF8.GetByteCount(text);
            int[] tokens = text.Length == 0 ? Array.Empty<int>() : target.Tokenizer.Encode(text);
            list.Add(new BpbTokenSample(tokens, bytes));
        }
        return list;
    }

    private static void ValidateOptions(BpbGateOptions opts)
    {
        if (!double.IsFinite(opts.MinDomainBpbImprovement) || opts.MinDomainBpbImprovement < 0.0)
            throw new ArgumentOutOfRangeException(nameof(opts.MinDomainBpbImprovement));
        if (!double.IsFinite(opts.MaxAnchorBpbRegression) || opts.MaxAnchorBpbRegression < 0.0)
            throw new ArgumentOutOfRangeException(nameof(opts.MaxAnchorBpbRegression));
    }
}
