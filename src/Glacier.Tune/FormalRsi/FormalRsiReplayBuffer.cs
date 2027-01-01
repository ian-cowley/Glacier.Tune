using System;
using System.Collections.Generic;
using System.Linq;

namespace Glacier.Tune.FormalRsi;

/// <summary>
/// A single kernel-verified Lean 4 proof stored in <see cref="FormalRsiReplayBuffer"/>.
/// </summary>
public sealed record VerifiedProofEntry(
    string TheoremId,
    string Domain,
    string ProofHash,
    string ProofBody,
    int DiscoveredGeneration,
    bool ContainsHaveStep);

/// <summary>
/// Snapshot of a balanced, diversity-preserving training batch assembled by <see cref="FormalRsiReplayBuffer"/>.
/// </summary>
public sealed record FormalRsiReplayBatch(
    IReadOnlyList<VerifiedProofEntry> FullProofs,
    IReadOnlyList<VerifiedProofEntry> AnchorProofs,
    IReadOnlyList<StripMinedProofStep> StripMinedSteps,
    int DistinctTheoremsCovered);

/// <summary>
/// Configuration for <see cref="FormalRsiReplayBuffer"/> diversity preservation.
/// </summary>
public sealed class FormalRsiReplayOptions
{
    /// <summary>Maximum distinct AST-verified proofs kept per theorem (default: 4).</summary>
    public int MaxProofsPerTheorem { get; set; } = 4;

    /// <summary>Reserved slots per theorem for multi-step <c>have</c> proofs so concise one-liners do not crowd out compositional reasoning (default: 2).</summary>
    public int PreferredHaveSlotsPerTheorem { get; set; } = 2;

    /// <summary>Maximum Gen-1 anchor proofs replayed to prevent later-generation mode collapse (default: 24).</summary>
    public int MaxAnchorProofs { get; set; } = 24;

    /// <summary>Maximum fraction of strip-mined intermediate subgoals relative to full proofs (default: 0.30).</summary>
    public double MaxStripMinedRatio { get; set; } = 0.30;

    public void Validate()
    {
        if (MaxProofsPerTheorem <= 0) throw new ArgumentOutOfRangeException(nameof(MaxProofsPerTheorem));
        if (PreferredHaveSlotsPerTheorem < 0 || PreferredHaveSlotsPerTheorem > MaxProofsPerTheorem)
            throw new ArgumentOutOfRangeException(nameof(PreferredHaveSlotsPerTheorem));
        if (MaxAnchorProofs < 0) throw new ArgumentOutOfRangeException(nameof(MaxAnchorProofs));
        if (!double.IsFinite(MaxStripMinedRatio) || MaxStripMinedRatio < 0.0 || MaxStripMinedRatio > 1.0)
            throw new ArgumentOutOfRangeException(nameof(MaxStripMinedRatio));
    }
}

/// <summary>
/// Diversity-preserving cumulative replay buffer for multi-generation Formal RSI.
/// Prevents late-generation <c>pass@8</c> sampling collapse by balancing concise tactic proofs,
/// multi-step <c>have</c> proofs, early-generation anchor proofs, and capped strip-mined subgoals.
/// </summary>
public sealed class FormalRsiReplayBuffer
{
    private readonly FormalRsiReplayOptions _options;
    private readonly Dictionary<(string TheoremId, string ProofHash), VerifiedProofEntry> _proofs = new();
    private readonly Dictionary<string, StripMinedProofStep> _stripMinedSteps = new(StringComparer.Ordinal);
    private readonly List<(string TheoremId, string ProofHash)> _anchorKeys = [];

    public FormalRsiReplayBuffer(FormalRsiReplayOptions? options = null)
    {
        _options = options ?? new FormalRsiReplayOptions();
        _options.Validate();
    }

    public int UniqueProofCount => _proofs.Count;
    public int StripMinedStepCount => _stripMinedSteps.Count;

    /// <summary>
    /// Adds a kernel-verified proof and automatically strip-mines any verified intermediate
    /// <c>have</c>/<c>suffices</c>/<c>calc</c> subgoals with canonical SHA-256 deduplication.
    /// Returns <c>true</c> if the proof was newly added.
    /// </summary>
    public bool TryAddVerifiedProof(
        string theoremId,
        string domain,
        string proofBody,
        int generation,
        string? normalizedProofHash = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(theoremId);
        ArgumentException.ThrowIfNullOrWhiteSpace(proofBody);
        if (generation <= 0) throw new ArgumentOutOfRangeException(nameof(generation));

        string stripped = AntiVerificationTheatreAuditor.StripLeanComments(proofBody);
        string hash = string.IsNullOrWhiteSpace(normalizedProofHash)
            ? AntiVerificationTheatreAuditor.ComputeShortSha256(AntiVerificationTheatreAuditor.NormalizeWhitespace(stripped))
            : normalizedProofHash;

        var key = (theoremId, hash);
        if (_proofs.ContainsKey(key))
        {
            return false;
        }

        bool hasHave = stripped.Contains("have ", StringComparison.Ordinal) ||
                       stripped.Contains("suffices ", StringComparison.Ordinal);

        var entry = new VerifiedProofEntry(theoremId, domain ?? string.Empty, hash, proofBody, generation, hasHave);
        _proofs[key] = entry;

        if (generation == 1 && _anchorKeys.Count < _options.MaxAnchorProofs)
        {
            _anchorKeys.Add(key);
        }

        var mined = ProofStepStripMiner.ExtractFromProof(theoremId, domain ?? string.Empty, proofBody);
        for (int i = 0; i < mined.Count; i++)
        {
            _stripMinedSteps.TryAdd(mined[i].AstHash, mined[i]);
        }

        return true;
    }

    /// <summary>
    /// Builds a deterministic, diversity-preserving replay batch for the next LoRA generation.
    /// </summary>
    public FormalRsiReplayBatch BuildReplayBatch()
    {
        var byTheorem = new Dictionary<string, List<VerifiedProofEntry>>(StringComparer.Ordinal);
        foreach (var entry in _proofs.Values)
        {
            if (!byTheorem.TryGetValue(entry.TheoremId, out var list))
            {
                list = [];
                byTheorem[entry.TheoremId] = list;
            }
            list.Add(entry);
        }

        var selectedFull = new List<VerifiedProofEntry>();
        foreach (var kv in byTheorem.OrderBy(k => k.Key, StringComparer.Ordinal))
        {
            var entries = kv.Value;
            var haveProofs = entries
                .Where(e => e.ContainsHaveStep)
                .OrderBy(e => e.ProofBody.Length)
                .ThenBy(e => e.ProofHash, StringComparer.Ordinal)
                .ToList();
            var otherProofs = entries
                .Where(e => !e.ContainsHaveStep)
                .OrderBy(e => e.ProofBody.Length)
                .ThenBy(e => e.ProofHash, StringComparer.Ordinal)
                .ToList();

            int takeHave = Math.Min(haveProofs.Count, _options.PreferredHaveSlotsPerTheorem);
            int remaining = _options.MaxProofsPerTheorem - takeHave;
            int takeOther = Math.Min(otherProofs.Count, remaining);

            for (int i = 0; i < takeHave; i++) selectedFull.Add(haveProofs[i]);
            for (int i = 0; i < takeOther; i++) selectedFull.Add(otherProofs[i]);

            // If fewer non-have proofs existed than remaining slots, backfill with extra unique have proofs
            int stillFree = _options.MaxProofsPerTheorem - (takeHave + takeOther);
            for (int i = takeHave; i < haveProofs.Count && stillFree > 0; i++, stillFree--)
            {
                selectedFull.Add(haveProofs[i]);
            }
        }

        var anchors = new List<VerifiedProofEntry>(_anchorKeys.Count);
        for (int i = 0; i < _anchorKeys.Count; i++)
        {
            if (_proofs.TryGetValue(_anchorKeys[i], out var anchor))
            {
                anchors.Add(anchor);
            }
        }

        int fullAndAnchor = selectedFull.Count + anchors.Count;
        int maxStrip = (int)Math.Floor(fullAndAnchor * _options.MaxStripMinedRatio);
        var stripSteps = _stripMinedSteps.Values
            .OrderBy(s => s.SourceTheoremId, StringComparer.Ordinal)
            .ThenBy(s => s.AstHash, StringComparer.Ordinal)
            .Take(maxStrip)
            .ToArray();

        return new FormalRsiReplayBatch(selectedFull, anchors, stripSteps, byTheorem.Count);
    }
}
