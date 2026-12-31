using System;
using System.Collections.Generic;
using System.Text;

namespace Glacier.Tune.FormalRsi;

/// <summary>
/// A verified intermediate reasoning step strip-mined from a Lean-4-compiled proof.
/// </summary>
public sealed record StripMinedProofStep(
    string SourceTheoremId,
    string Domain,
    string StepKind,
    string LemmaName,
    string Statement,
    string ProofBody,
    string FullStepCode,
    string AstHash);

/// <summary>
/// Aggregate deduplication report produced by <see cref="ProofStepStripMiner"/>.
/// </summary>
public sealed record StripMineBatchSummary(
    int ProofsScanned,
    int RawStepsExtracted,
    int UniqueStepsKept,
    int DuplicatesDropped,
    IReadOnlyList<StripMinedProofStep> Steps);

/// <summary>
/// Deterministic, zero-regex strip-miner that extracts verified intermediate <c>have</c>,
/// <c>suffices</c>, and <c>calc</c> lemma steps from kernel-accepted Lean 4 proofs and deduplicates
/// them via canonical whitespace/comment-normalized SHA-256 hashes (Pillar 27).
/// </summary>
public static class ProofStepStripMiner
{
    /// <summary>
    /// Extracts intermediate reasoning steps from a single verified Lean 4 proof body.
    /// </summary>
    public static List<StripMinedProofStep> ExtractFromProof(
        string theoremId,
        string domain,
        string verifiedProofBody)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(theoremId);
        domain ??= string.Empty;
        if (string.IsNullOrWhiteSpace(verifiedProofBody)) return [];

        string clean = AntiVerificationTheatreAuditor.StripLeanComments(verifiedProofBody)
            .Replace("\r\n", "\n", StringComparison.Ordinal);
        string[] lines = clean.Split('\n');
        var extracted = new List<StripMinedProofStep>();

        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i];
            string trimmed = line.TrimStart();
            if (trimmed.Length == 0) continue;

            int baseIndent = line.Length - trimmed.Length;

            if (StartsWithKeyword(trimmed, "have") &&
                TryParseHaveOrSuffices(trimmed, "have", ":=", out string hName, out string hStmt, out string hProofHead))
            {
                string fullProof = CaptureSubBlockIfBy(lines, i, baseIndent, hProofHead);
                string fullCode = $"have {hName} : {hStmt} := {fullProof}";
                string hash = AntiVerificationTheatreAuditor.ComputeShortSha256(
                    AntiVerificationTheatreAuditor.NormalizeWhitespace(fullCode));
                extracted.Add(new StripMinedProofStep(theoremId, domain, "have", hName, hStmt, fullProof, fullCode, hash));
            }
            else if (StartsWithKeyword(trimmed, "suffices") &&
                     TryParseHaveOrSuffices(trimmed, "suffices", "from", out string sName, out string sStmt, out string sProofHead))
            {
                string fullProof = CaptureSubBlockIfBy(lines, i, baseIndent, sProofHead);
                string fullCode = string.IsNullOrEmpty(sName)
                    ? $"suffices {sStmt} from {fullProof}"
                    : $"suffices {sName} : {sStmt} from {fullProof}";
                string hash = AntiVerificationTheatreAuditor.ComputeShortSha256(
                    AntiVerificationTheatreAuditor.NormalizeWhitespace(fullCode));
                extracted.Add(new StripMinedProofStep(theoremId, domain, "suffices", sName, sStmt, fullProof, fullCode, hash));
            }
            else if (StartsWithKeyword(trimmed, "calc"))
            {
                var calcSb = new StringBuilder();
                calcSb.AppendLine(trimmed);
                int j = i + 1;
                while (j < lines.Length)
                {
                    string nextLine = lines[j];
                    if (string.IsNullOrWhiteSpace(nextLine)) break;
                    int ind = nextLine.Length - nextLine.TrimStart().Length;
                    if (ind <= baseIndent) break;
                    calcSb.AppendLine(nextLine.TrimEnd());
                    j++;
                }
                string fullCalc = calcSb.ToString().Trim();
                if (fullCalc.Length > 4)
                {
                    string hash = AntiVerificationTheatreAuditor.ComputeShortSha256(
                        AntiVerificationTheatreAuditor.NormalizeWhitespace(fullCalc));
                    extracted.Add(new StripMinedProofStep(theoremId, domain, "calc", "calc_chain", fullCalc, fullCalc, fullCalc, hash));
                }
                i = j - 1;
            }
        }

        return extracted;
    }

    /// <summary>
    /// Strip-mines and deduplicates verified intermediate steps across a batch of kernel-verified proofs.
    /// </summary>
    public static StripMineBatchSummary ExtractAndDeduplicate(
        IReadOnlyList<(string TheoremId, string Domain, string VerifiedProofBody)> verifiedProofs,
        ISet<string>? existingHashes = null)
    {
        ArgumentNullException.ThrowIfNull(verifiedProofs);
        var seen = existingHashes ?? new HashSet<string>(StringComparer.Ordinal);
        var kept = new List<StripMinedProofStep>();
        int rawCount = 0;
        int dupCount = 0;

        for (int i = 0; i < verifiedProofs.Count; i++)
        {
            var (thmId, domain, body) = verifiedProofs[i];
            var steps = ExtractFromProof(thmId, domain, body);
            rawCount += steps.Count;
            for (int s = 0; s < steps.Count; s++)
            {
                if (seen.Add(steps[s].AstHash))
                {
                    kept.Add(steps[s]);
                }
                else
                {
                    dupCount++;
                }
            }
        }

        return new StripMineBatchSummary(verifiedProofs.Count, rawCount, kept.Count, dupCount, kept);
    }

    private static bool StartsWithKeyword(string trimmed, string kw)
    {
        if (!trimmed.StartsWith(kw, StringComparison.Ordinal)) return false;
        if (trimmed.Length == kw.Length) return true;
        return char.IsWhiteSpace(trimmed[kw.Length]);
    }

    private static bool TryParseHaveOrSuffices(
        string trimmed,
        string keyword,
        string separator,
        out string lemmaName,
        out string statement,
        out string proofHead)
    {
        lemmaName = string.Empty;
        statement = string.Empty;
        proofHead = string.Empty;

        string rest = trimmed.Substring(keyword.Length).Trim();
        int sepIdx = FindSeparator(rest, separator);
        if (sepIdx < 0) return false;

        string lhs = rest.Substring(0, sepIdx).Trim();
        proofHead = rest.Substring(sepIdx + separator.Length).Trim();
        if (lhs.Length == 0 || proofHead.Length == 0) return false;

        int colonIdx = lhs.IndexOf(':');
        if (colonIdx > 0)
        {
            string candidateName = lhs.Substring(0, colonIdx).Trim();
            if (IsSimpleIdentifier(candidateName))
            {
                lemmaName = candidateName;
                statement = lhs.Substring(colonIdx + 1).Trim();
                return statement.Length > 0;
            }
        }

        lemmaName = "h_anon";
        statement = lhs;
        return statement.Length > 0;
    }

    private static int FindSeparator(string text, string separator)
    {
        if (separator == ":=")
        {
            return text.IndexOf(":=", StringComparison.Ordinal);
        }

        // Word-bounded search for `from`
        int pos = 0;
        while (pos < text.Length)
        {
            int idx = text.IndexOf(separator, pos, StringComparison.Ordinal);
            if (idx < 0) return -1;
            bool leftOk = idx > 0 && char.IsWhiteSpace(text[idx - 1]);
            int after = idx + separator.Length;
            bool rightOk = after == text.Length || char.IsWhiteSpace(text[after]);
            if (leftOk && rightOk) return idx;
            pos = idx + separator.Length;
        }
        return -1;
    }

    private static bool IsSimpleIdentifier(string s)
    {
        if (string.IsNullOrEmpty(s)) return false;
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '\'';
            if (!ok) return false;
        }
        return true;
    }

    private static string CaptureSubBlockIfBy(string[] lines, int lineIdx, int baseIndent, string proofHead)
    {
        if (!string.Equals(proofHead, "by", StringComparison.Ordinal))
        {
            return proofHead;
        }

        var subLines = new List<string>();
        for (int j = lineIdx + 1; j < lines.Length && subLines.Count < 16; j++)
        {
            if (string.IsNullOrWhiteSpace(lines[j])) continue;
            int ind = lines[j].Length - lines[j].TrimStart().Length;
            if (ind > baseIndent)
            {
                subLines.Add(lines[j].Trim());
            }
            else
            {
                break;
            }
        }

        if (subLines.Count == 0) return "by";
        var sb = new StringBuilder();
        sb.AppendLine("by");
        for (int k = 0; k < subLines.Count; k++)
        {
            sb.Append("    ").Append(subLines[k]);
            if (k + 1 < subLines.Count) sb.AppendLine();
        }
        return sb.ToString();
    }
}
