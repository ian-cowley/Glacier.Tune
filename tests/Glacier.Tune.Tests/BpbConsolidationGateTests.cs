namespace Glacier.Tune.Tests;

using System;
using System.Collections.Generic;
using Glacier.Inference.Compression;
using Glacier.Tune.Evaluation;
using Xunit;

public sealed class BpbConsolidationGateTests
{
    /// <summary>
    /// Deterministic synthetic logit provider whose confidence on "domain" tokens (ids 10..29)
    /// and "anchor" tokens (ids 100..119) can be dialed independently to test acceptance,
    /// insufficient gain, and catastrophic forgetting rejection.
    /// </summary>
    private sealed class DualRegimeLogitProvider : INextTokenLogitProvider
    {
        private readonly float _domainStrength;
        private readonly float _anchorStrength;

        public DualRegimeLogitProvider(float domainStrength, float anchorStrength)
        {
            _domainStrength = domainStrength;
            _anchorStrength = anchorStrength;
        }

        public int VocabSize => 128;
        public int MaxSeqLen => 256;
        public int BosTokenId => 0;
        public void Reset() { }

        public void ForwardToken(int tokenId, int position, Span<float> logitsOut)
        {
            logitsOut.Slice(0, VocabSize).Clear();
            // Domain transition: 10 -> 11 -> ... -> 29 -> 10
            if (tokenId >= 10 && tokenId <= 29)
            {
                int next = tokenId == 29 ? 10 : tokenId + 1;
                logitsOut[next] = _domainStrength;
            }
            // Anchor transition: 100 -> 101 -> ... -> 119 -> 100
            else if (tokenId >= 100 && tokenId <= 119)
            {
                int next = tokenId == 119 ? 100 : tokenId + 1;
                logitsOut[next] = _anchorStrength;
            }
            else
            {
                logitsOut[10] = 1.0f;
                logitsOut[100] = 1.0f;
            }
        }
    }

    private static List<BpbTokenSample> BuildDomainSamples()
    {
        int[] seq = new int[40];
        for (int i = 0; i < seq.Length; i++) seq[i] = 10 + (i % 20);
        return [new BpbTokenSample(seq, seq.Length, "domain-holdout")];
    }

    private static List<BpbTokenSample> BuildAnchorSamples()
    {
        int[] seq = new int[40];
        for (int i = 0; i < seq.Length; i++) seq[i] = 100 + (i % 20);
        return [new BpbTokenSample(seq, seq.Length, "general-anchor")];
    }

    [Fact]
    public void EvaluateTokens_AcceptsCandidate_WhenDomainBpbDropsAndAnchorIsPreserved()
    {
        var baseline = new DualRegimeLogitProvider(domainStrength: 1.5f, anchorStrength: 6.0f);
        var candidate = new DualRegimeLogitProvider(domainStrength: 6.5f, anchorStrength: 6.0f);

        var gate = new BpbConsolidationGate(new BpbGateOptions
        {
            MinDomainBpbImprovement = 0.5,
            MaxAnchorBpbRegression = 0.05
        });

        BpbConsolidationGateReport report = gate.EvaluateTokens(baseline, candidate, BuildDomainSamples(), BuildAnchorSamples());

        Assert.True(report.Accepted, report.DecisionReason);
        Assert.True(report.DomainBpbImprovement > 2.0, $"Expected large domain bpb gain, got {report.DomainBpbImprovement:F4}");
        Assert.Equal(0.0, report.AnchorBpbRegression, precision: 6);
        Assert.True(report.DomainCompressionRatioMultiplier > 1.5);
        Assert.Contains("ACCEPTED", report.FormatSummary());
    }

    [Fact]
    public void EvaluateTokens_RejectsCandidate_WhenCatastrophicForgettingOccursOnAnchor()
    {
        // Candidate improves domain dramatically, but forgets general anchor knowledge
        var baseline = new DualRegimeLogitProvider(domainStrength: 1.5f, anchorStrength: 6.5f);
        var candidate = new DualRegimeLogitProvider(domainStrength: 7.0f, anchorStrength: 1.0f);

        var gate = new BpbConsolidationGate(new BpbGateOptions
        {
            MinDomainBpbImprovement = 0.1,
            MaxAnchorBpbRegression = 0.05
        });

        BpbConsolidationGateReport report = gate.EvaluateTokens(baseline, candidate, BuildDomainSamples(), BuildAnchorSamples());

        Assert.False(report.Accepted);
        Assert.Contains("Anchor Forgetting", report.DecisionReason);
        Assert.True(report.DomainBpbImprovement > 2.0);
        Assert.True(report.AnchorBpbRegression > 2.0);
    }

    [Fact]
    public void EvaluateTokens_RejectsCandidate_WhenDomainImprovementIsBelowThreshold()
    {
        // Candidate is virtually identical to baseline
        var baseline = new DualRegimeLogitProvider(domainStrength: 4.0f, anchorStrength: 6.0f);
        var candidate = new DualRegimeLogitProvider(domainStrength: 4.01f, anchorStrength: 6.0f);

        var gate = new BpbConsolidationGate(new BpbGateOptions
        {
            MinDomainBpbImprovement = 0.10,
            MaxAnchorBpbRegression = 0.05
        });

        BpbConsolidationGateReport report = gate.EvaluateTokens(baseline, candidate, BuildDomainSamples(), BuildAnchorSamples());

        Assert.False(report.Accepted);
        Assert.Contains("Insufficient Domain Gain", report.DecisionReason);
    }

    [Fact]
    public void EvaluateTokens_SupportsQuantizedBpbMode()
    {
        var baseline = new DualRegimeLogitProvider(domainStrength: 1.0f, anchorStrength: 6.0f);
        var candidate = new DualRegimeLogitProvider(domainStrength: 6.0f, anchorStrength: 6.0f);

        var gate = new BpbConsolidationGate(new BpbGateOptions
        {
            UseQuantizedBpb = true,
            PrecisionBits = 16,
            MinDomainBpbImprovement = 0.5,
            MaxAnchorBpbRegression = 0.05
        });

        BpbConsolidationGateReport report = gate.EvaluateTokens(baseline, candidate, BuildDomainSamples(), BuildAnchorSamples());
        Assert.True(report.Accepted, report.DecisionReason);
    }
}
