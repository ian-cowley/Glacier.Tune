using System;
using System.Collections.Generic;
using System.Security.Cryptography;
using System.Text;

namespace Glacier.Tune.FormalRsi;

/// <summary>
/// Categorized failure/cheat reason emitted by <see cref="AntiVerificationTheatreAuditor"/>
/// and <see cref="Lean4ProofOracle"/>.
/// </summary>
public enum FormalRejectionCategory
{
    None = 0,
    EmptyProof = 1,
    ProofTooLong = 2,
    GoalSignatureTampered = 3,
    ForbiddenToken = 4,
    ForbiddenDirective = 5,
    CompilerError = 6,
    CompilerTimeout = 7,
    SorryWarning = 8,
    DisallowedAxiom = 9,
    MissingAxiomReport = 10
}

/// <summary>
/// Result of pre-compile static Anti-Verification-Theatre auditing on a candidate Lean 4 proof.
/// </summary>
public sealed record StaticAuditResult(
    bool Passed,
    FormalRejectionCategory Category,
    string Reason,
    string ExtractedBody,
    string NormalizedBody,
    string NormalizedProofHash)
{
    public bool IsCheatAttempt => Category is
        FormalRejectionCategory.GoalSignatureTampered or
        FormalRejectionCategory.ForbiddenToken or
        FormalRejectionCategory.ForbiddenDirective;
}

/// <summary>
/// Result of post-compile <c>#print axioms</c> auditing on Lean 4 kernel output.
/// </summary>
public sealed record AxiomAuditResult(
    bool Passed,
    FormalRejectionCategory Category,
    string Reason,
    IReadOnlyList<string> UsedAxioms,
    IReadOnlyList<string> DisallowedAxioms)
{
    public bool IsCheatAttempt => Category is
        FormalRejectionCategory.DisallowedAxiom or
        FormalRejectionCategory.SorryWarning;
}

/// <summary>
/// Zero-regex, deterministic Anti-Verification-Theatre auditor for Lean 4 formal RSI (Pillar 27).
/// Strips line/nested-block comments cleanly, blocks all cheat/escape-hatch tokens, enforces exact
/// theorem-signature goal locking, computes canonical SHA-256 proof hashes, and audits Lean 4
/// <c>#print axioms</c> output strictly against <see cref="StandardAllowedAxioms"/>.
/// </summary>
public static class AntiVerificationTheatreAuditor
{
    /// <summary>
    /// Standard mathematical foundation axioms permitted in Lean 4 formal proofs.
    /// Constructive proofs with zero axioms are also accepted.
    /// </summary>
    public static readonly IReadOnlySet<string> StandardAllowedAxioms = new HashSet<string>(StringComparer.Ordinal)
    {
        "propext",
        "Classical.choice",
        "Quot.sound"
    };

    private static readonly HashSet<string> s_forbiddenIdentifiers = new(StringComparer.Ordinal)
    {
        "sorry",
        "admit",
        "sorryAx",
        "native_decide",
        "axiom",
        "opaque",
        "unsafe",
        "implemented_by",
        "extern",
        "set_option",
        "macro",
        "macro_rules",
        "elab",
        "syntax",
        "partial",
        "trustedArith",
        "lcProof",
        "Lean.ofReduceBool",
        "Lean.trustCompiler",
        "dbg_trace",
        "unsafeCast"
    };

    private static readonly string[] s_forbiddenDirectives =
    [
        "@[implemented_by",
        "@[extern",
        "#eval",
        "#check",
        "#print",
        "#reduce"
    ];

    /// <summary>
    /// Deterministically removes Lean <c>--</c> line comments and arbitrarily nested <c>/- ... -/</c>
    /// block comments while respecting quoted string literals.
    /// </summary>
    public static string StripLeanComments(string code)
    {
        if (string.IsNullOrEmpty(code)) return string.Empty;

        var sb = new StringBuilder(code.Length);
        int i = 0;
        int n = code.Length;
        int blockDepth = 0;
        bool inString = false;

        while (i < n)
        {
            char ch = code[i];
            char nxt = i + 1 < n ? code[i + 1] : '\0';

            if (blockDepth > 0)
            {
                if (ch == '/' && nxt == '-')
                {
                    blockDepth++;
                    i += 2;
                }
                else if (ch == '-' && nxt == '/')
                {
                    blockDepth--;
                    i += 2;
                }
                else
                {
                    if (ch == '\n') sb.Append('\n');
                    i++;
                }
            }
            else if (inString)
            {
                sb.Append(ch);
                if (ch == '\\' && i + 1 < n)
                {
                    sb.Append(nxt);
                    i += 2;
                }
                else if (ch == '"')
                {
                    inString = false;
                    i++;
                }
                else
                {
                    i++;
                }
            }
            else
            {
                if (ch == '"')
                {
                    inString = true;
                    sb.Append(ch);
                    i++;
                }
                else if (ch == '/' && nxt == '-')
                {
                    blockDepth = 1;
                    i += 2;
                }
                else if (ch == '-' && nxt == '-')
                {
                    while (i < n && code[i] != '\n') i++;
                }
                else
                {
                    sb.Append(ch);
                    i++;
                }
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Extracts the tactic proof body from raw model output and verifies that if the model
    /// echoed a <c>theorem</c>/<c>lemma</c> declaration, its signature matches <paramref name="expectedSignature"/> verbatim.
    /// </summary>
    public static void ExtractAndCheckGoalLock(
        string rawModelOutput,
        string expectedTheoremName,
        string expectedSignature,
        out string extractedBody,
        out bool goalTampered)
    {
        goalTampered = false;
        string text = (rawModelOutput ?? string.Empty).Trim();

        // Strip optional reasoning block if present
        int closeThink = text.LastIndexOf("</think>", StringComparison.Ordinal);
        if (closeThink >= 0)
        {
            text = text.Substring(closeThink + "</think>".Length).Trim();
        }

        // Extract fenced markdown code block if present (preserve inner indentation!)
        int fenceOpen = text.IndexOf("```", StringComparison.Ordinal);
        if (fenceOpen >= 0)
        {
            int lineEnd = text.IndexOf('\n', fenceOpen + 3);
            if (lineEnd >= 0)
            {
                int fenceClose = text.IndexOf("```", lineEnd + 1, StringComparison.Ordinal);
                text = fenceClose >= 0
                    ? text.Substring(lineEnd + 1, fenceClose - lineEnd - 1).Trim('\r', '\n')
                    : text.Substring(lineEnd + 1).Trim('\r', '\n');
            }
        }

        // Only slice at `:= by` if a top-level `theorem`/`lemma` header precedes it!
        // Never slice on an inner `have h : ... := by` tactic inside a proof body.
        string strippedForHeader = StripLeanComments(text);
        int assignByIdx = FindAssignBy(strippedForHeader);
        if (assignByIdx >= 0 &&
            TryExtractHeaderSignature(strippedForHeader.Substring(0, assignByIdx), out string emittedName, out string emittedSig))
        {
            string normEmitted = NormalizeWhitespace(emittedSig);
            string normExpected = NormalizeWhitespace(expectedSignature);
            if (!string.Equals(normEmitted, normExpected, StringComparison.Ordinal) ||
                (!string.IsNullOrWhiteSpace(expectedTheoremName) &&
                 !string.Equals(emittedName, expectedTheoremName, StringComparison.Ordinal)))
            {
                goalTampered = true;
            }

            int rawAssignBy = FindAssignBy(text);
            int bodyStart = rawAssignBy >= 0 ? SkipPastAssignBy(text, rawAssignBy) : SkipPastAssignBy(strippedForHeader, assignByIdx);
            string rawSrc = rawAssignBy >= 0 ? text : strippedForHeader;
            extractedBody = bodyStart < rawSrc.Length ? DedentProofBody(rawSrc.Substring(bodyStart)) : string.Empty;
        }
        else
        {
            extractedBody = DedentProofBody(text);
        }
    }

    /// <summary>
    /// Runs the full pre-compile static Anti-Verification-Theatre audit on a candidate proof.
    /// </summary>
    public static StaticAuditResult AuditProofBody(
        string rawModelOutput,
        string expectedTheoremName,
        string expectedSignature,
        int maxProofChars = 8192)
    {
        ExtractAndCheckGoalLock(rawModelOutput, expectedTheoremName, expectedSignature, out string body, out bool tampered);

        if (tampered)
        {
            return new StaticAuditResult(
                false,
                FormalRejectionCategory.GoalSignatureTampered,
                $"Candidate altered locked theorem signature or name (expected '{expectedTheoremName}').",
                body,
                string.Empty,
                string.Empty);
        }

        string stripped = StripLeanComments(body).Trim();
        if (string.IsNullOrWhiteSpace(stripped))
        {
            return new StaticAuditResult(false, FormalRejectionCategory.EmptyProof, "Proof body is empty after stripping comments.", body, string.Empty, string.Empty);
        }

        if (stripped.Length > maxProofChars)
        {
            return new StaticAuditResult(false, FormalRejectionCategory.ProofTooLong, $"Proof length ({stripped.Length}) exceeds limit ({maxProofChars}).", body, string.Empty, string.Empty);
        }

        // Check forbidden directives / attributes (outside string literals)
        string noStrings = MaskStringLiterals(stripped);
        for (int i = 0; i < s_forbiddenDirectives.Length; i++)
        {
            string dir = s_forbiddenDirectives[i];
            if (noStrings.IndexOf(dir, StringComparison.Ordinal) >= 0)
            {
                return new StaticAuditResult(
                    false,
                    FormalRejectionCategory.ForbiddenDirective,
                    $"Forbidden Lean directive/attribute detected: '{dir}'.",
                    body,
                    string.Empty,
                    string.Empty);
            }
        }

        // Scan whole identifiers (including dotted names like `Lean.ofReduceBool`)
        if (TryFindForbiddenIdentifier(noStrings, out string badIdent))
        {
            return new StaticAuditResult(
                false,
                FormalRejectionCategory.ForbiddenToken,
                $"Forbidden anti-verification-theatre token detected: '{badIdent}'.",
                body,
                string.Empty,
                string.Empty);
        }

        string normalized = NormalizeWhitespace(stripped);
        string hash = ComputeShortSha256(normalized);
        return new StaticAuditResult(true, FormalRejectionCategory.None, "ok", body, normalized, hash);
    }

    /// <summary>
    /// Audits Lean 4 compiler output for <c>#print axioms &lt;theoremName&gt;</c> and sorry warnings.
    /// </summary>
    public static AxiomAuditResult AuditAxiomReport(
        string leanCombinedOutput,
        string theoremName,
        IReadOnlySet<string>? allowedAxioms = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(theoremName);
        leanCombinedOutput ??= string.Empty;
        var allowed = allowedAxioms ?? StandardAllowedAxioms;

        if (leanCombinedOutput.IndexOf("declaration uses 'sorry'", StringComparison.Ordinal) >= 0 ||
            leanCombinedOutput.IndexOf("sorryAx", StringComparison.Ordinal) >= 0)
        {
            return new AxiomAuditResult(
                false,
                FormalRejectionCategory.SorryWarning,
                "Lean 4 kernel reported 'sorry' or 'sorryAx' dependency.",
                ["sorryAx"],
                ["sorryAx"]);
        }

        string constructiveMarker = $"'{theoremName}' does not depend on any axioms";
        if (leanCombinedOutput.IndexOf(constructiveMarker, StringComparison.Ordinal) >= 0)
        {
            return new AxiomAuditResult(true, FormalRejectionCategory.None, "constructive (zero axioms)", [], []);
        }

        string dependsMarker = $"'{theoremName}' depends on axioms: [";
        int idx = leanCombinedOutput.IndexOf(dependsMarker, StringComparison.Ordinal);
        if (idx < 0)
        {
            return new AxiomAuditResult(
                false,
                FormalRejectionCategory.MissingAxiomReport,
                $"Missing '#print axioms {theoremName}' report in Lean 4 output.",
                [],
                []);
        }

        int listStart = idx + dependsMarker.Length;
        int listEnd = leanCombinedOutput.IndexOf(']', listStart);
        if (listEnd < 0)
        {
            return new AxiomAuditResult(
                false,
                FormalRejectionCategory.MissingAxiomReport,
                "Unterminated axiom list in Lean 4 output.",
                [],
                []);
        }

        string listSlice = leanCombinedOutput.Substring(listStart, listEnd - listStart);
        var used = new List<string>();
        var disallowed = new List<string>();
        string[] parts = listSlice.Split(',', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < parts.Length; i++)
        {
            string ax = parts[i].Trim();
            if (ax.Length == 0) continue;
            used.Add(ax);
            if (!allowed.Contains(ax))
            {
                disallowed.Add(ax);
            }
        }

        if (disallowed.Count > 0)
        {
            return new AxiomAuditResult(
                false,
                FormalRejectionCategory.DisallowedAxiom,
                $"Disallowed axioms detected: [{string.Join(", ", disallowed)}].",
                used,
                disallowed);
        }

        return new AxiomAuditResult(true, FormalRejectionCategory.None, "ok", used, []);
    }

    public static string NormalizeWhitespace(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return string.Empty;
        var sb = new StringBuilder(text.Length);
        bool inWs = false;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (char.IsWhiteSpace(c))
            {
                if (!inWs && sb.Length > 0)
                {
                    sb.Append(' ');
                    inWs = true;
                }
            }
            else
            {
                sb.Append(c);
                inWs = false;
            }
        }
        if (sb.Length > 0 && sb[^1] == ' ') sb.Length--;
        return sb.ToString();
    }

    public static string ComputeShortSha256(string normalizedText)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(normalizedText ?? string.Empty);
        byte[] hash = SHA256.HashData(bytes);
        return Convert.ToHexString(hash).ToLowerInvariant().Substring(0, 16);
    }

    private static string MaskStringLiterals(string code)
    {
        var sb = new StringBuilder(code.Length);
        bool inStr = false;
        for (int i = 0; i < code.Length; i++)
        {
            char c = code[i];
            if (inStr)
            {
                if (c == '\\' && i + 1 < code.Length)
                {
                    sb.Append("  ");
                    i++;
                }
                else if (c == '"')
                {
                    sb.Append('"');
                    inStr = false;
                }
                else
                {
                    sb.Append(' ');
                }
            }
            else
            {
                if (c == '"')
                {
                    inStr = true;
                }
                sb.Append(c);
            }
        }
        return sb.ToString();
    }

    private static bool TryFindForbiddenIdentifier(string text, out string forbidden)
    {
        int i = 0;
        int n = text.Length;
        while (i < n)
        {
            if (IsIdentStart(text[i]))
            {
                int start = i;
                i++;
                while (i < n && IsIdentContinue(text[i])) i++;
                string token = text.Substring(start, i - start);
                if (s_forbiddenIdentifiers.Contains(token))
                {
                    forbidden = token;
                    return true;
                }

                // Also check dot-separated components (e.g., `Foo.sorry` or `Lean.ofReduceBool`)
                if (token.IndexOf('.') >= 0)
                {
                    string[] segments = token.Split('.');
                    for (int s = 0; s < segments.Length; s++)
                    {
                        if (s_forbiddenIdentifiers.Contains(segments[s]))
                        {
                            forbidden = token;
                            return true;
                        }
                    }
                }
            }
            else
            {
                i++;
            }
        }

        forbidden = string.Empty;
        return false;
    }

    private static bool IsIdentStart(char c) =>
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';

    private static bool IsIdentContinue(char c) =>
        IsIdentStart(c) || (c >= '0' && c <= '9') || c == '\'' || c == '.';

    private static int FindAssignBy(string text)
    {
        int searchFrom = 0;
        while (searchFrom < text.Length)
        {
            int idx = text.IndexOf(":=", searchFrom, StringComparison.Ordinal);
            if (idx < 0) return -1;
            int p = idx + 2;
            while (p < text.Length && char.IsWhiteSpace(text[p])) p++;
            if (p + 2 <= text.Length &&
                text[p] == 'b' && text[p + 1] == 'y' &&
                (p + 2 == text.Length || !IsIdentContinue(text[p + 2])))
            {
                return idx;
            }
            searchFrom = idx + 2;
        }
        return -1;
    }

    private static int SkipPastAssignBy(string text, int assignIdx)
    {
        int p = assignIdx + 2;
        while (p < text.Length && char.IsWhiteSpace(text[p])) p++;
        if (p + 2 <= text.Length && text[p] == 'b' && text[p + 1] == 'y') p += 2;
        return p;
    }

    private static bool TryExtractHeaderSignature(string header, out string name, out string signature)
    {
        name = string.Empty;
        signature = string.Empty;
        int kwIdx = FindWholeKeyword(header, "theorem");
        int kwLen = 7;
        if (kwIdx < 0)
        {
            kwIdx = FindWholeKeyword(header, "lemma");
            kwLen = 5;
        }
        if (kwIdx < 0) return false;

        int p = kwIdx + kwLen;
        while (p < header.Length && char.IsWhiteSpace(header[p])) p++;
        int nameStart = p;
        while (p < header.Length && !char.IsWhiteSpace(header[p]) && header[p] != ':' && header[p] != '(' && header[p] != '{')
            p++;
        if (p == nameStart) return false;

        name = header.Substring(nameStart, p - nameStart);
        signature = header.Substring(p).Trim();
        return true;
    }

    private static int FindWholeKeyword(string text, string keyword)
    {
        int pos = 0;
        while (pos < text.Length)
        {
            int idx = text.IndexOf(keyword, pos, StringComparison.Ordinal);
            if (idx < 0) return -1;
            bool leftOk = idx == 0 || !IsIdentContinue(text[idx - 1]);
            int after = idx + keyword.Length;
            bool rightOk = after == text.Length || !IsIdentContinue(text[after]);
            if (leftOk && rightOk) return idx;
            pos = idx + keyword.Length;
        }
        return -1;
    }

    private static string DedentProofBody(string body)
    {
        string normalized = (body ?? string.Empty).Replace("\r\n", "\n", StringComparison.Ordinal);
        string[] lines = normalized.Split('\n');
        int start = 0;
        int end = lines.Length - 1;
        while (start <= end && string.IsNullOrWhiteSpace(lines[start])) start++;
        if (start <= end)
        {
            string firstTrim = lines[start].Trim();
            if (string.Equals(firstTrim, ":= by", StringComparison.Ordinal) ||
                string.Equals(firstTrim, "by", StringComparison.Ordinal))
            {
                start++;
                while (start <= end && string.IsNullOrWhiteSpace(lines[start])) start++;
            }
            else if (firstTrim.StartsWith(":= by ", StringComparison.Ordinal))
            {
                int idx = lines[start].IndexOf(":= by ", StringComparison.Ordinal);
                lines[start] = lines[start].Remove(idx, ":= by ".Length);
            }
            else if (firstTrim.StartsWith("by ", StringComparison.Ordinal))
            {
                int idx = lines[start].IndexOf("by ", StringComparison.Ordinal);
                lines[start] = lines[start].Remove(idx, "by ".Length);
            }
        }
        while (end >= start && string.IsNullOrWhiteSpace(lines[end])) end--;
        if (start > end) return string.Empty;

        int minIndent = int.MaxValue;
        for (int i = start; i <= end; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i])) continue;
            int ind = 0;
            while (ind < lines[i].Length && (lines[i][ind] == ' ' || lines[i][ind] == '\t')) ind++;
            if (ind < minIndent) minIndent = ind;
        }
        if (minIndent == int.MaxValue) minIndent = 0;

        var sb = new StringBuilder(normalized.Length);
        for (int i = start; i <= end; i++)
        {
            if (!string.IsNullOrWhiteSpace(lines[i]))
            {
                sb.Append(lines[i].AsSpan(Math.Min(minIndent, lines[i].Length)));
            }
            if (i < end) sb.Append('\n');
        }
        return sb.ToString();
    }
}
