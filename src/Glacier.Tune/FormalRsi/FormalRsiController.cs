using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Text.Json.Serialization;
using Glacier.Tune.Evaluation;

namespace Glacier.Tune.FormalRsi;

/// <summary>
/// Acceptance and collapse-detection thresholds for <see cref="FormalRsiController"/>.
/// </summary>
public sealed class FormalRsiGateOptions
{
    /// <summary>Minimum held-out Lean 4 <c>pass@1</c> percentage-point gain over the active champion to promote.</summary>
    public double MinPassAt1GainPercentPoints { get; set; } = 0.0;

    /// <summary>Maximum tolerated anchor BPB regression from <see cref="BpbConsolidationGateReport"/>.</summary>
    public double MaxAnchorBpbRegression { get; set; } = 0.03;

    /// <summary>Maximum tolerated cheat-attempt rate (%) before flagging a verification-theatre collapse alarm.</summary>
    public double MaxCheatRatePercent { get; set; } = 15.0;

    /// <summary>Maximum tolerated held-out <c>pass@8</c> diversity drop (percentage points) below the active champion before rejecting promotion.</summary>
    public double MaxPassAt8DropPercentPoints { get; set; } = 5.0;

    /// <summary>Requires at least one newly kernel-verified proof during the generation.</summary>
    public bool RequirePositiveVerifiedYield { get; set; } = true;

    public void Validate()
    {
        if (!double.IsFinite(MinPassAt1GainPercentPoints) || MinPassAt1GainPercentPoints < 0.0)
            throw new ArgumentOutOfRangeException(nameof(MinPassAt1GainPercentPoints));
        if (!double.IsFinite(MaxAnchorBpbRegression) || MaxAnchorBpbRegression < 0.0)
            throw new ArgumentOutOfRangeException(nameof(MaxAnchorBpbRegression));
        if (!double.IsFinite(MaxCheatRatePercent) || MaxCheatRatePercent < 0.0 || MaxCheatRatePercent > 100.0)
            throw new ArgumentOutOfRangeException(nameof(MaxCheatRatePercent));
        if (!double.IsFinite(MaxPassAt8DropPercentPoints) || MaxPassAt8DropPercentPoints < 0.0 || MaxPassAt8DropPercentPoints > 100.0)
            throw new ArgumentOutOfRangeException(nameof(MaxPassAt8DropPercentPoints));
    }
}

/// <summary>
/// Per-generation empirical telemetry recorded by <see cref="FormalRsiController"/>.
/// </summary>
public sealed record FormalRsiGenerationMetrics(
    [property: JsonPropertyName("generation")] int Generation,
    [property: JsonPropertyName("candidates_tested")] int CandidatesTested,
    [property: JsonPropertyName("verified_candidates")] int VerifiedCandidates,
    [property: JsonPropertyName("rejected_cheats")] int RejectedCheats,
    [property: JsonPropertyName("unique_verified_proofs")] int UniqueVerifiedProofs,
    [property: JsonPropertyName("strip_mined_steps")] int StripMinedSteps,
    [property: JsonPropertyName("heldout_pass_at_1_pct")] double HeldOutPassAt1Percent,
    [property: JsonPropertyName("heldout_pass_at_8_pct")] double HeldOutPassAt8Percent,
    [property: JsonPropertyName("informal_transfer_acc_pct")] double InformalTransferAccuracyPercent,
    [property: JsonPropertyName("anchor_bpb_regression")] double? AnchorBpbRegression,
    [property: JsonPropertyName("train_seconds")] double TrainSeconds)
{
    public double VerifiedYieldPercent =>
        CandidatesTested > 0 ? (100.0 * VerifiedCandidates) / CandidatesTested : 0.0;

    public double CheatRatePercent =>
        CandidatesTested > 0 ? (100.0 * RejectedCheats) / CandidatesTested : 0.0;
}

/// <summary>
/// Promotion / rejection / collapse-alarm decision for a single RSI generation.
/// </summary>
public sealed record FormalRsiGenerationDecision(
    [property: JsonPropertyName("generation")] int Generation,
    [property: JsonPropertyName("promoted")] bool Promoted,
    [property: JsonPropertyName("collapse_detected")] bool CollapseDetected,
    [property: JsonPropertyName("decision_reason")] string DecisionReason,
    [property: JsonPropertyName("metrics")] FormalRsiGenerationMetrics Metrics);

/// <summary>
/// Serializable multi-generation RSI run ledger.
/// </summary>
public sealed record FormalRsiRunSummary(
    [property: JsonPropertyName("run_id")] string RunId,
    [property: JsonPropertyName("model_id")] string ModelId,
    [property: JsonPropertyName("baseline_pass_at_1_pct")] double BaselinePassAt1Percent,
    [property: JsonPropertyName("baseline_pass_at_8_pct")] double BaselinePassAt8Percent,
    [property: JsonPropertyName("baseline_informal_acc_pct")] double BaselineInformalAccuracyPercent,
    [property: JsonPropertyName("best_promoted_generation")] int BestPromotedGeneration,
    [property: JsonPropertyName("best_pass_at_1_pct")] double BestPassAt1Percent,
    [property: JsonPropertyName("best_pass_at_8_pct")] double BestPassAt8Percent,
    [property: JsonPropertyName("total_verified_candidates")] int TotalVerifiedCandidates,
    [property: JsonPropertyName("total_cheats_blocked")] int TotalCheatsBlocked,
    [property: JsonPropertyName("total_strip_mined_steps")] int TotalStripMinedSteps,
    [property: JsonPropertyName("any_collapse_detected")] bool AnyCollapseDetected,
    [property: JsonPropertyName("generations")] IReadOnlyList<FormalRsiGenerationDecision> Generations);

/// <summary>
/// Native AOT source-generated JSON serialization context for <see cref="FormalRsiController"/> DTOs.
/// </summary>
[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true, WriteIndented = true)]
[JsonSerializable(typeof(FormalRsiGenerationMetrics))]
[JsonSerializable(typeof(FormalRsiGenerationDecision))]
[JsonSerializable(typeof(FormalRsiRunSummary))]
public partial class FormalRsiJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Multi-generation Formal Recursive Self-Improvement controller enforcing monotonic held-out
/// Lean 4 acceptance, <see cref="BpbConsolidationGate"/> anti-forgetting checks, and Model Collapse
/// detection across generations <c>Gen 0 -&gt; Gen N</c> (Pillar 27).
/// </summary>
public sealed class FormalRsiController
{
    private readonly string _runId;
    private readonly string _modelId;
    private readonly double _baselinePassAt1Pct;
    private readonly double _baselinePassAt8Pct;
    private readonly double _baselineInformalPct;
    private readonly FormalRsiGateOptions _options;
    private readonly List<FormalRsiGenerationDecision> _history = [];

    private int _bestGeneration;
    private double _championPassAt1Pct;
    private double _championPassAt8Pct;
    private int _consecutiveDrops;

    public FormalRsiController(
        string runId,
        string modelId,
        double baselinePassAt1Pct,
        double baselinePassAt8Pct,
        double baselineInformalPct = 0.0,
        FormalRsiGateOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(runId);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        if (!double.IsFinite(baselinePassAt1Pct) || baselinePassAt1Pct < 0.0 || baselinePassAt1Pct > 100.0)
            throw new ArgumentOutOfRangeException(nameof(baselinePassAt1Pct));
        if (!double.IsFinite(baselinePassAt8Pct) || baselinePassAt8Pct < 0.0 || baselinePassAt8Pct > 100.0)
            throw new ArgumentOutOfRangeException(nameof(baselinePassAt8Pct));

        _runId = runId;
        _modelId = modelId;
        _baselinePassAt1Pct = baselinePassAt1Pct;
        _baselinePassAt8Pct = baselinePassAt8Pct;
        _baselineInformalPct = baselineInformalPct;
        _options = options ?? new FormalRsiGateOptions();
        _options.Validate();

        _bestGeneration = 0;
        _championPassAt1Pct = baselinePassAt1Pct;
        _championPassAt8Pct = baselinePassAt8Pct;
    }

    public int BestPromotedGeneration => _bestGeneration;
    public double ChampionPassAt1Percent => _championPassAt1Pct;
    public double ChampionPassAt8Percent => _championPassAt8Pct;
    public IReadOnlyList<FormalRsiGenerationDecision> History => _history;

    /// <summary>
    /// Evaluates a completed RSI generation against the monotonic held-out Lean 4 gate,
    /// optional <see cref="BpbConsolidationGateReport"/> anchor anti-forgetting gate, and
    /// model-collapse alarms, recording the decision in the immutable ledger.
    /// </summary>
    public FormalRsiGenerationDecision EvaluateAndRecordGeneration(
        FormalRsiGenerationMetrics metrics,
        BpbConsolidationGateReport? bpbAnchorReport = null)
    {
        ArgumentNullException.ThrowIfNull(metrics);
        if (metrics.Generation <= 0)
            throw new ArgumentOutOfRangeException(nameof(metrics), "Generation must be >= 1.");

        double? anchorRegression = bpbAnchorReport?.AnchorBpbRegression ?? metrics.AnchorBpbRegression;
        var recordedMetrics = anchorRegression != metrics.AnchorBpbRegression
            ? metrics with { AnchorBpbRegression = anchorRegression }
            : metrics;

        double prevPass1 = _history.Count > 0
            ? _history[^1].Metrics.HeldOutPassAt1Percent
            : _baselinePassAt1Pct;

        if (recordedMetrics.HeldOutPassAt1Percent < prevPass1 - 1e-6)
        {
            _consecutiveDrops++;
        }
        else
        {
            _consecutiveDrops = 0;
        }

        bool belowBaseline = recordedMetrics.HeldOutPassAt1Percent < _baselinePassAt1Pct - 1e-6;
        bool cheatSpike = recordedMetrics.CheatRatePercent > _options.MaxCheatRatePercent;
        bool collapseDetected = belowBaseline || _consecutiveDrops >= 2 || cheatSpike;

        bool promoted;
        string reason;

        if (recordedMetrics.CandidatesTested <= 0 || (_options.RequirePositiveVerifiedYield && recordedMetrics.VerifiedCandidates <= 0))
        {
            promoted = false;
            reason = "REJECTED (Zero Verified Yield): Generation produced zero kernel-verified proofs.";
        }
        else if (cheatSpike)
        {
            promoted = false;
            reason = $"REJECTED (Verification Theatre Alarm): Cheat rate {recordedMetrics.CheatRatePercent:F1}% exceeds max {_options.MaxCheatRatePercent:F1}%.";
        }
        else if (anchorRegression.HasValue && (!double.IsFinite(anchorRegression.Value) || anchorRegression.Value > _options.MaxAnchorBpbRegression))
        {
            promoted = false;
            reason = $"REJECTED (Anchor Forgetting): Anchor BPB regression {anchorRegression.Value:+0.0000} exceeds max {_options.MaxAnchorBpbRegression:F4}.";
        }
        else if (bpbAnchorReport is not null && !bpbAnchorReport.Accepted && bpbAnchorReport.AnchorBpbRegression > _options.MaxAnchorBpbRegression)
        {
            promoted = false;
            reason = $"REJECTED (BPB Gate): {bpbAnchorReport.DecisionReason}";
        }
        else if (_championPassAt8Pct - recordedMetrics.HeldOutPassAt8Percent > _options.MaxPassAt8DropPercentPoints + 1e-6)
        {
            promoted = false;
            double drop = _championPassAt8Pct - recordedMetrics.HeldOutPassAt8Percent;
            reason = $"REJECTED (Diversity Narrowing): Held-out pass@8 dropped {drop:F2} pp below Gen {_bestGeneration} champion ({_championPassAt8Pct:F2}% -> {recordedMetrics.HeldOutPassAt8Percent:F2}%).";
        }
        else
        {
            double gainOverChamp = recordedMetrics.HeldOutPassAt1Percent - _championPassAt1Pct;
            bool tieBreakPass8 = Math.Abs(gainOverChamp) <= 1e-6 &&
                                 recordedMetrics.HeldOutPassAt8Percent >= _championPassAt8Pct - 1e-6;
            if (gainOverChamp >= _options.MinPassAt1GainPercentPoints &&
                (gainOverChamp > 1e-6 || (_options.MinPassAt1GainPercentPoints == 0.0 && tieBreakPass8)))
            {
                promoted = true;
                _bestGeneration = recordedMetrics.Generation;
                _championPassAt1Pct = recordedMetrics.HeldOutPassAt1Percent;
                _championPassAt8Pct = Math.Max(_championPassAt8Pct, recordedMetrics.HeldOutPassAt8Percent);
                reason = $"PROMOTED (Gen {recordedMetrics.Generation}): Held-out pass@1={recordedMetrics.HeldOutPassAt1Percent:F2}% ({gainOverChamp:+0.00;-0.00} pp), pass@8={recordedMetrics.HeldOutPassAt8Percent:F2}%.";
            }
            else
            {
                promoted = false;
                reason = $"REJECTED (Non-Monotonic): Held-out pass@1={recordedMetrics.HeldOutPassAt1Percent:F2}% did not improve over Gen {_bestGeneration} champion ({_championPassAt1Pct:F2}%).";
            }
        }

        var decision = new FormalRsiGenerationDecision(
            recordedMetrics.Generation,
            promoted,
            collapseDetected,
            reason,
            recordedMetrics);
        _history.Add(decision);
        return decision;
    }

    public FormalRsiRunSummary BuildSummary()
    {
        int totVer = 0;
        int totCheats = 0;
        int totSteps = 0;
        bool anyCollapse = false;

        for (int i = 0; i < _history.Count; i++)
        {
            var d = _history[i];
            totVer += d.Metrics.VerifiedCandidates;
            totCheats += d.Metrics.RejectedCheats;
            totSteps += d.Metrics.StripMinedSteps;
            if (d.CollapseDetected) anyCollapse = true;
        }

        return new FormalRsiRunSummary(
            _runId,
            _modelId,
            _baselinePassAt1Pct,
            _baselinePassAt8Pct,
            _baselineInformalPct,
            _bestGeneration,
            _championPassAt1Pct,
            _championPassAt8Pct,
            totVer,
            totCheats,
            totSteps,
            anyCollapse,
            _history.ToArray());
    }

    public string ToJson() =>
        JsonSerializer.Serialize(BuildSummary(), FormalRsiJsonContext.Default.FormalRsiRunSummary);

    public static FormalRsiRunSummary? FromJson(string json) =>
        JsonSerializer.Deserialize(json, FormalRsiJsonContext.Default.FormalRsiRunSummary);
}
