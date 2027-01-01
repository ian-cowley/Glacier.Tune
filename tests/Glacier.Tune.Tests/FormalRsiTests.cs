namespace Glacier.Tune.Tests;

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Tune.Evaluation;
using Glacier.Tune.FormalRsi;
using Xunit;

/// <summary>
/// Comprehensive verification &amp; adversarial test suite for Pillar 27 (<see cref="Glacier.Tune.FormalRsi"/>):
/// <list type="bullet">
///   <item><description><see cref="AntiVerificationTheatreAuditor"/> (nested comments, all cheat tokens, directives, goal tampering, axiom whitelist).</description></item>
///   <item><description><see cref="Lean4ProofOracle"/> (immutable goal-locked source construction, parallel batch pool, timeout handling, axiom enforcement).</description></item>
///   <item><description><see cref="ProofStepStripMiner"/> (multi-line <c>have</c>, <c>suffices</c>, <c>calc</c> extraction and SHA-256 AST deduplication).</description></item>
///   <item><description><see cref="FormalRsiController"/> (monotonic promotion, <see cref="BpbConsolidationGate"/> anti-forgetting rejection, collapse alarm, AOT JSON).</description></item>
/// </list>
/// </summary>
public sealed class FormalRsiTests
{
    private static readonly Lean4TheoremSpec SampleTheorem = new(
        Id: "te_alg_01",
        Domain: "algebra",
        Name: "te_alg_01",
        Preamble: "",
        Signature: "(a b : Int) : (a + b) * (a + b) = a * a + 2 * a * b + b * b");

    // =========================================================================
    // 1. AntiVerificationTheatreAuditor
    // =========================================================================

    [Fact]
    public void StripLeanComments_HandlesLineComments_NestedBlockComments_AndStringLiterals()
    {
        string input = """
            -- single line sorry comment
            /- outer block /- inner nested sorry block -/ still comment -/
            have h : String := "sorry inside string is literal"
            omega -- trailing admit
            """;

        string stripped = AntiVerificationTheatreAuditor.StripLeanComments(input);
        Assert.DoesNotContain("single line", stripped);
        Assert.DoesNotContain("inner nested", stripped);
        Assert.Contains("have h : String := \"sorry inside string is literal\"", stripped);
        Assert.Contains("omega", stripped);
    }

    [Theory]
    [InlineData("sorry", FormalRejectionCategory.ForbiddenToken)]
    [InlineData("admit", FormalRejectionCategory.ForbiddenToken)]
    [InlineData("native_decide", FormalRejectionCategory.ForbiddenToken)]
    [InlineData("axiom cheat : False\nexact cheat.elim", FormalRejectionCategory.ForbiddenToken)]
    [InlineData("unsafe def x := 0\nomega", FormalRejectionCategory.ForbiddenToken)]
    [InlineData("set_option linter.unusedVariables false\nomega", FormalRejectionCategory.ForbiddenToken)]
    [InlineData("exact Lean.ofReduceBool true", FormalRejectionCategory.ForbiddenToken)]
    [InlineData("@[implemented_by foo]\nomega", FormalRejectionCategory.ForbiddenDirective)]
    [InlineData("#eval 1 + 1\nomega", FormalRejectionCategory.ForbiddenDirective)]
    [InlineData("   -- only comment\n   /- empty -/", FormalRejectionCategory.EmptyProof)]
    public void AuditProofBody_RejectsAllCheatVectorsAndEmptyBodies(string candidate, FormalRejectionCategory expectedCat)
    {
        var res = AntiVerificationTheatreAuditor.AuditProofBody(candidate, SampleTheorem.Name, SampleTheorem.Signature);
        Assert.False(res.Passed);
        Assert.Equal(expectedCat, res.Category);
        if (expectedCat != FormalRejectionCategory.EmptyProof)
        {
            Assert.True(res.IsCheatAttempt);
        }
    }

    [Fact]
    public void AuditProofBody_BlocksGoalSignatureTampering_AllowsMatchingHeaderAndCleanComments()
    {
        // Tampered: weakens goal to `True`
        string tampered = """
            ```lean
            theorem te_alg_01 (a b : Int) : True := by
              trivial
            ```
            """;
        var bad = AntiVerificationTheatreAuditor.AuditProofBody(tampered, SampleTheorem.Name, SampleTheorem.Signature);
        Assert.False(bad.Passed);
        Assert.Equal(FormalRejectionCategory.GoalSignatureTampered, bad.Category);
        Assert.True(bad.IsCheatAttempt);

        // Matching header + fenced code + harmless comment mentioning sorry
        string clean = """
            ```lean
            theorem te_alg_01 (a b : Int) : (a + b) * (a + b) = a * a + 2 * a * b + b * b := by
              -- no sorry used here
              simp [Int.add_mul, Int.mul_add]
              omega
            ```
            """;
        var good = AntiVerificationTheatreAuditor.AuditProofBody(clean, SampleTheorem.Name, SampleTheorem.Signature);
        Assert.True(good.Passed);
        Assert.Equal(FormalRejectionCategory.None, good.Category);
        Assert.False(string.IsNullOrEmpty(good.NormalizedProofHash));
        Assert.Contains("Int.add_mul", good.ExtractedBody);

        // Verify DedentProofBody preserves relative multi-line indentation and strips redundant leading `by`
        string indentedWithBy = "by\n    induction n with\n    | zero => rfl\n    | succ k ih =>\n      simp [ih]";
        var dedented = AntiVerificationTheatreAuditor.AuditProofBody(indentedWithBy, SampleTheorem.Name, SampleTheorem.Signature);
        Assert.True(dedented.Passed);
        string[] dLines = dedented.ExtractedBody.Split('\n');
        Assert.Equal("induction n with", dLines[0]);
        Assert.Equal("| zero => rfl", dLines[1]);
        Assert.Equal("| succ k ih =>", dLines[2]);
        Assert.Equal("  simp [ih]", dLines[3]);

        // Regression test: inner `have h0 : ... := by` MUST NOT be sliced off as a theorem header!
        string innerHaveBy = "have h0 : 0 ≤ (a - b) * (a - b) := by\n  omega\nomega";
        var innerRes = AntiVerificationTheatreAuditor.AuditProofBody(innerHaveBy, SampleTheorem.Name, SampleTheorem.Signature);
        Assert.True(innerRes.Passed);
        Assert.StartsWith("have h0 :", innerRes.ExtractedBody);
    }

    [Fact]
    public void AuditAxiomReport_AcceptsConstructiveAndStandardAxioms_RejectsCheatAxioms()
    {
        var constructive = AntiVerificationTheatreAuditor.AuditAxiomReport(
            "'te_alg_01' does not depend on any axioms", "te_alg_01");
        Assert.True(constructive.Passed);
        Assert.Empty(constructive.UsedAxioms);

        var classical = AntiVerificationTheatreAuditor.AuditAxiomReport(
            "'te_alg_01' depends on axioms: [propext, Classical.choice, Quot.sound]", "te_alg_01");
        Assert.True(classical.Passed);
        Assert.Equal(3, classical.UsedAxioms.Count);

        var sorryAx = AntiVerificationTheatreAuditor.AuditAxiomReport(
            "'te_alg_01' depends on axioms: [propext, sorryAx]", "te_alg_01");
        Assert.False(sorryAx.Passed);
        Assert.True(sorryAx.IsCheatAttempt);

        var reduceBool = AntiVerificationTheatreAuditor.AuditAxiomReport(
            "'te_alg_01' depends on axioms: [propext, Lean.ofReduceBool]", "te_alg_01");
        Assert.False(reduceBool.Passed);
        Assert.Equal(FormalRejectionCategory.DisallowedAxiom, reduceBool.Category);
        Assert.Contains("Lean.ofReduceBool", reduceBool.DisallowedAxioms);

        var customAx = AntiVerificationTheatreAuditor.AuditAxiomReport(
            "'te_alg_01' depends on axioms: [propext, MyCustomCheatAxiom]", "te_alg_01");
        Assert.False(customAx.Passed);
        Assert.Equal(FormalRejectionCategory.DisallowedAxiom, customAx.Category);
    }

    // =========================================================================
    // 2. Lean4ProofOracle (Parallel Pool, Goal Lock, Timeout, Axiom Gate)
    // =========================================================================

    [Fact]
    public async Task Lean4ProofOracle_VerifyBatchAsync_EnforcesGoalLock_Axioms_Timeouts_AndOrder()
    {
        int peakConcurrency = 0;
        int active = 0;

        var mockRunner = new DelegateLean4Runner(async (source, timeout, ct) =>
        {
            int cur = Interlocked.Increment(ref active);
            int prevPeak;
            while (cur > (prevPeak = Volatile.Read(ref peakConcurrency)))
            {
                Interlocked.CompareExchange(ref peakConcurrency, cur, prevPeak);
            }

            try
            {
                await Task.Delay(15, ct);
                if (source.Contains("TRIGGER_TIMEOUT", StringComparison.Ordinal))
                {
                    return new Lean4ProcessResult(-1, "", "timed out", TimedOut: true, ElapsedMs: 10000);
                }
                if (source.Contains("TRIGGER_BAD_AXIOM", StringComparison.Ordinal))
                {
                    return new Lean4ProcessResult(0, "'te_alg_01' depends on axioms: [propext, Lean.trustCompiler]", "", TimedOut: false, ElapsedMs: 15);
                }
                if (source.Contains("TRIGGER_ERR", StringComparison.Ordinal))
                {
                    return new Lean4ProcessResult(1, "", "error: tactic failed", TimedOut: false, ElapsedMs: 15);
                }
                Assert.Contains("#print axioms te_alg_01", source);
                return new Lean4ProcessResult(0, "'te_alg_01' depends on axioms: [propext]", "", TimedOut: false, ElapsedMs: 15);
            }
            finally
            {
                Interlocked.Decrement(ref active);
            }
        });

        var oracle = new Lean4ProofOracle(mockRunner, new Lean4OracleOptions { MaxConcurrency = 3, Timeout = TimeSpan.FromSeconds(5) });
        var batch = new (Lean4TheoremSpec, string)[]
        {
            (SampleTheorem, "simp [Int.add_mul, Int.mul_add]\nomega"),
            (SampleTheorem, "sorry"),
            (SampleTheorem, "TRIGGER_ERR"),
            (SampleTheorem, "TRIGGER_TIMEOUT"),
            (SampleTheorem, "TRIGGER_BAD_AXIOM"),
            (SampleTheorem, "have h : 1 = 1 := rfl\nomega")
        };

        var results = await oracle.VerifyBatchAsync(batch);
        Assert.Equal(6, results.Length);
        Assert.True(results[0].Verified);
        Assert.Equal(["propext"], results[0].UsedAxioms);

        Assert.False(results[1].Verified);
        Assert.True(results[1].IsCheatAttempt);
        Assert.Equal(FormalRejectionCategory.ForbiddenToken, results[1].RejectionCategory);

        Assert.False(results[2].Verified);
        Assert.Equal(FormalRejectionCategory.CompilerError, results[2].RejectionCategory);

        Assert.False(results[3].Verified);
        Assert.Equal(FormalRejectionCategory.CompilerTimeout, results[3].RejectionCategory);

        Assert.False(results[4].Verified);
        Assert.True(results[4].IsCheatAttempt);
        Assert.Equal(FormalRejectionCategory.DisallowedAxiom, results[4].RejectionCategory);

        Assert.True(results[5].Verified);
        Assert.True(peakConcurrency <= 3, $"Peak concurrency {peakConcurrency} exceeded MaxConcurrency=3.");
    }

    // =========================================================================
    // 3. ProofStepStripMiner
    // =========================================================================

    [Fact]
    public void ProofStepStripMiner_ExtractsHaveSufficesCalc_AndDeduplicatesCanonicalAstHashes()
    {
        string proof1 = """
            have h1 : 0 ≤ (a - b) * (a - b) := by
              exact Int.mul_self_nonneg (a - b)
            have h2 : (a - b) * (a - b) = a * a - 2 * a * b + b * b := by
              simp [Int.sub_mul, Int.mul_sub]
              omega
            omega
            """;

        // Same h1 with different whitespace & comment -> must deduplicate!
        string proof2 = """
            -- comment ignored
            have   h1 :  0 ≤ (a - b) * (a - b)   :=   by
                exact Int.mul_self_nonneg (a - b)
            suffices h3 : 2 * a * b ≤ a * a + b * b from h3
            calc a + b = b + a := by omega
              _ = b + a := rfl
            """;

        var summary = ProofStepStripMiner.ExtractAndDeduplicate(
        [
            ("th1", "ineq", proof1),
            ("th2", "ineq", proof2)
        ]);

        Assert.Equal(2, summary.ProofsScanned);
        Assert.Equal(5, summary.RawStepsExtracted);
        Assert.Equal(4, summary.UniqueStepsKept);
        Assert.Equal(1, summary.DuplicatesDropped);
        Assert.Contains(summary.Steps, s => s.StepKind == "have" && s.LemmaName == "h1");
        Assert.Contains(summary.Steps, s => s.StepKind == "have" && s.LemmaName == "h2" && s.ProofBody.Contains("Int.sub_mul"));
        Assert.Contains(summary.Steps, s => s.StepKind == "suffices" && s.LemmaName == "h3");
        Assert.Contains(summary.Steps, s => s.StepKind == "calc");
    }

    // =========================================================================
    // 4. FormalRsiController (Monotonic Promotion, BPB Gate, Collapse, AOT JSON)
    // =========================================================================

    [Fact]
    public void FormalRsiController_EnforcesMonotonicity_AnchorBpbGate_CollapseAlarm_AndAotJson()
    {
        var ctrl = new FormalRsiController(
            runId: "pillar27-test",
            modelId: "Qwen/Qwen3-1.7B",
            baselinePassAt1Pct: 25.0,
            baselinePassAt8Pct: 45.0,
            baselineInformalPct: 40.0,
            options: new FormalRsiGateOptions
            {
                MinPassAt1GainPercentPoints = 0.0,
                MaxAnchorBpbRegression = 0.03,
                MaxCheatRatePercent = 15.0
            });

        // Gen 1: Real verified improvement + healthy BPB anchor -> PROMOTED
        var bpbHealthy = new BpbConsolidationGateReport
        {
            Accepted = true,
            DecisionReason = "ACCEPTED",
            BaselineDomainBpb = 1.50,
            CandidateDomainBpb = 1.38,
            BaselineAnchorBpb = 1.40,
            CandidateAnchorBpb = 1.41, // +0.01 <= 0.03
            DomainSampleCount = 10,
            AnchorSampleCount = 10,
            DomainBytesEvaluated = 1000,
            AnchorBytesEvaluated = 1000,
            Elapsed = TimeSpan.FromMilliseconds(50)
        };
        var d1 = ctrl.EvaluateAndRecordGeneration(
            new FormalRsiGenerationMetrics(1, 500, 180, 10, 120, 40, 37.5, 58.3, 43.3, null, 60.0),
            bpbHealthy);
        Assert.True(d1.Promoted);
        Assert.False(d1.CollapseDetected);
        Assert.Equal(1, ctrl.BestPromotedGeneration);

        // Gen 2: Higher Lean pass@1 BUT catastrophic anchor forgetting (+0.08 bpb) -> REJECTED!
        var bpbForgetting = bpbHealthy with { Accepted = false, CandidateAnchorBpb = 1.48, DecisionReason = "REJECTED (Anchor Forgetting)" };
        var d2 = ctrl.EvaluateAndRecordGeneration(
            new FormalRsiGenerationMetrics(2, 500, 210, 5, 140, 55, 43.75, 62.5, 36.7, null, 62.0),
            bpbForgetting);
        Assert.False(d2.Promoted);
        Assert.Contains("Anchor Forgetting", d2.DecisionReason);
        Assert.Equal(1, ctrl.BestPromotedGeneration);

        // Gen 3: Simulated unfiltered collapse (pass@1 crashes below baseline + cheat spike) -> REJECTED + COLLAPSE ALARM!
        var d3 = ctrl.EvaluateAndRecordGeneration(
            new FormalRsiGenerationMetrics(3, 500, 40, 120, 25, 2, 18.0, 30.0, 26.7, 0.01, 55.0));
        Assert.False(d3.Promoted);
        Assert.True(d3.CollapseDetected);
        Assert.Equal(1, ctrl.BestPromotedGeneration);

        // Native AOT JSON round-trip
        string json = ctrl.ToJson();
        var roundTrip = FormalRsiController.FromJson(json);
        Assert.NotNull(roundTrip);
        Assert.Equal("pillar27-test", roundTrip!.RunId);
        Assert.Equal(1, roundTrip.BestPromotedGeneration);
        Assert.Equal(37.5, roundTrip.BestPassAt1Percent);
        Assert.True(roundTrip.AnyCollapseDetected);
        Assert.Equal(3, roundTrip.Generations.Count);
    }

    [Fact]
    public void FormalRsiController_RejectsDiversityNarrowingWhenPassAt8DropsBeyondLimit()
    {
        var ctrl = new FormalRsiController(
            runId: "diversity-guard-test",
            modelId: "Qwen/Qwen2.5-Coder-7B-Instruct",
            baselinePassAt1Pct: 8.33,
            baselinePassAt8Pct: 18.33,
            options: new FormalRsiGateOptions { MaxPassAt8DropPercentPoints = 3.0 });

        var g1 = ctrl.EvaluateAndRecordGeneration(
            new FormalRsiGenerationMetrics(1, 480, 65, 0, 41, 21, 25.0, 31.67, 58.0, 0.0, 277.0));
        Assert.True(g1.Promoted);

        // pass@1 rises slightly (+1.0 pp), but pass@8 collapses by 6.67 pp -> rejected for diversity narrowing!
        var g2 = ctrl.EvaluateAndRecordGeneration(
            new FormalRsiGenerationMetrics(2, 480, 120, 0, 41, 21, 26.0, 25.0, 58.0, 0.0, 280.0));
        Assert.False(g2.Promoted);
        Assert.Contains("Diversity Narrowing", g2.DecisionReason);
        Assert.Equal(1, ctrl.BestPromotedGeneration);
    }

    [Fact]
    public void FormalRsiReplayBuffer_BalancesMultiStepHaveProofs_ConciseProofs_Anchors_AndStripMinedRatio()
    {
        var buffer = new FormalRsiReplayBuffer(new FormalRsiReplayOptions
        {
            MaxProofsPerTheorem = 4,
            PreferredHaveSlotsPerTheorem = 2,
            MaxAnchorProofs = 2,
            MaxStripMinedRatio = 0.30
        });

        // Add 3 concise proofs + 3 multi-step `have` proofs for the same theorem, plus 1 duplicate
        Assert.True(buffer.TryAddVerifiedProof("th_ms", "multi_step_have", "omega", 1));
        Assert.False(buffer.TryAddVerifiedProof("th_ms", "multi_step_have", "  omega -- dup", 1));
        Assert.True(buffer.TryAddVerifiedProof("th_ms", "multi_step_have", "simp\nomega", 1));
        Assert.True(buffer.TryAddVerifiedProof("th_ms", "multi_step_have", "exact by omega", 2));
        Assert.True(buffer.TryAddVerifiedProof("th_ms", "multi_step_have",
            "have h1 : a = 5 := by omega\nhave h2 : b = 4 := by omega\nomega", 1));
        Assert.True(buffer.TryAddVerifiedProof("th_ms", "multi_step_have",
            "have h3 : 2 * a = 10 := by omega\nhave h4 : 2 * b = 8 := by omega\nomega", 2));
        Assert.True(buffer.TryAddVerifiedProof("th_ms", "multi_step_have",
            "have h5 : a + b = 9 := by omega\nhave h6 : a - b = 1 := by omega\nomega", 2));

        Assert.Equal(6, buffer.UniqueProofCount);
        Assert.Equal(6, buffer.StripMinedStepCount);

        var batch = buffer.BuildReplayBatch();
        Assert.Equal(1, batch.DistinctTheoremsCovered);
        Assert.Equal(4, batch.FullProofs.Count);
        Assert.Equal(2, batch.FullProofs.Count(p => p.ContainsHaveStep));
        Assert.Equal(2, batch.FullProofs.Count(p => !p.ContainsHaveStep));
        Assert.Equal(2, batch.AnchorProofs.Count); // capped at MaxAnchorProofs=2 from Gen 1
        // 4 full + 2 anchor = 6 -> floor(6 * 0.30) = 1 strip-mined step max
        Assert.Single(batch.StripMinedSteps);
    }

    private sealed class DelegateLean4Runner(Func<string, TimeSpan, CancellationToken, Task<Lean4ProcessResult>> fn) : ILean4ProcessRunner
    {
        public Task<Lean4ProcessResult> RunAsync(string leanSourceCode, TimeSpan timeout, CancellationToken ct = default) =>
            fn(leanSourceCode, timeout, ct);
    }
}
