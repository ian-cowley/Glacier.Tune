// <copyright file="RlvrVerifiers.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Trainer;

using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Tune.Data;

/// <summary>
/// A single RLVR prompt record matching the <c>rlvr_coding_prompts.jsonl</c> corpus schema
/// across all Glacier verification domains (C#, Python, HTML/CSS/JS, HLSL, FinalAnswer, ToolCall, UnifiedDiff, Regex).
/// </summary>
public sealed record RlvrPrompt(
    [property: JsonPropertyName("prompt")] string Prompt,
    [property: JsonPropertyName("verifier")] string Verifier,
    [property: JsonPropertyName("domain")] string? Domain = null,
    [property: JsonPropertyName("messages")] List<ChatMessage>? Messages = null,
    [property: JsonPropertyName("answer")] string? Answer = null,
    [property: JsonPropertyName("asserts")] string? Asserts = null,
    [property: JsonPropertyName("required_ids")] List<string>? RequiredIds = null,
    [property: JsonPropertyName("match_pos")] List<string>? MatchPos = null,
    [property: JsonPropertyName("match_neg")] List<string>? MatchNeg = null);

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(RlvrPrompt))]
[JsonSerializable(typeof(List<RlvrPrompt>))]
[JsonSerializable(typeof(ChatMessage))]
[JsonSerializable(typeof(List<ChatMessage>))]
public partial class RlvrJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Result of verifying a single RLVR rollout completion.
/// </summary>
public sealed record RlvrVerificationResult(
    bool Passed,
    double Reward,
    string? ErrorMessage = null,
    string? VerifierName = null);

/// <summary>
/// Pluggable verifier interface for Reinforcement Learning with Verifiable Rewards (RLVR)
/// and Verifier-Gated On-Policy GKD. Callers can use <see cref="RlvrBuiltinVerifier"/> or wrap
/// external verifiers (such as <c>Glacier.Serve</c>'s <c>SandboxedProcessBounceVerifier</c>) via <see cref="DelegateRlvrVerifier"/>.
/// </summary>
public interface IRlvrVerifier
{
    Task<RlvrVerificationResult> VerifyAsync(RlvrPrompt prompt, string completionText, CancellationToken ct = default);
}

/// <summary>
/// Delegate adapter allowing any host verifier (e.g. <c>Glacier.Serve</c>'s OS-sandboxed bounce verifiers)
/// to drive <see cref="RlvrTrainer"/> directly without circular project dependencies.
/// </summary>
public sealed class DelegateRlvrVerifier : IRlvrVerifier
{
    private readonly Func<RlvrPrompt, string, CancellationToken, Task<RlvrVerificationResult>> _callback;

    public DelegateRlvrVerifier(Func<RlvrPrompt, string, CancellationToken, Task<RlvrVerificationResult>> callback)
    {
        _callback = callback ?? throw new ArgumentNullException(nameof(callback));
    }

    public DelegateRlvrVerifier(Func<RlvrPrompt, string, RlvrVerificationResult> syncCallback)
    {
        ArgumentNullException.ThrowIfNull(syncCallback);
        _callback = (p, c, _) => Task.FromResult(syncCallback(p, c));
    }

    public Task<RlvrVerificationResult> VerifyAsync(RlvrPrompt prompt, string completionText, CancellationToken ct = default)
        => _callback(prompt, completionText, ct);
}

/// <summary>
/// Loader utilities for RLVR JSONL prompt corpora (AOT-compatible via <see cref="RlvrJsonContext"/>).
/// </summary>
public static class RlvrDataset
{
    public static List<RlvrPrompt> LoadJsonl(string filePath)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"RLVR prompt corpus not found: {filePath}");

        var prompts = new List<RlvrPrompt>();
        using var reader = new StreamReader(filePath, Encoding.UTF8);
        string? line;
        while ((line = reader.ReadLine()) != null)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            try
            {
                var item = JsonSerializer.Deserialize(line, RlvrJsonContext.Default.RlvrPrompt);
                if (item != null && !string.IsNullOrWhiteSpace(item.Prompt))
                {
                    prompts.Add(item);
                }
            }
            catch (JsonException)
            {
                // Skip malformed JSONL lines gracefully
            }
        }
        return prompts;
    }
}

/// <summary>
/// Configuration options for <see cref="RlvrBuiltinVerifier"/>.
/// </summary>
public sealed class RlvrVerifierOptions
{
    public string? HarnessExePath { get; set; }
    public string? DxcExePath { get; set; }
    public string PythonExe { get; set; } = "python";
    public string NodeExe { get; set; } = "node";
    public TimeSpan ProcessTimeout { get; set; } = TimeSpan.FromSeconds(5);
    public bool EnableSubprocessChecks { get; set; } = true;
}

/// <summary>
/// Pure-C# Native-AOT-compatible RLVR verifier suite covering all 8 corpus verifiers
/// (<c>final_answer</c>, <c>python_runtime</c>, <c>html_css_js</c>, <c>csharp_roslyn</c>,
/// <c>hlsl_dxc</c>, <c>unified_diff</c>, <c>regex</c>, <c>tool_call</c>, plus <c>json</c>),
/// mirroring <c>Glacier.Serve</c>'s <c>BounceVerificationHelpers</c> structural/hygiene contracts
/// with isolated, bounded-timeout subprocess execution for Python, Node.js, C# Roslyn harness, and DXC HLSL.
/// </summary>
public sealed partial class RlvrBuiltinVerifier : IRlvrVerifier
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private readonly RlvrVerifierOptions _options;

    [GeneratedRegex(@"```([^\r\n`]*)\r?\n(.*?)```", RegexOptions.Singleline)]
    private static partial Regex FencedCodeBlockRegex();

    [GeneratedRegex(@"FINAL_ANSWER:\s*([^\r\n]+)")]
    private static partial Regex FinalAnswerRegex();

    [GeneratedRegex(@"<tool_call>\s*(\{.*?\})\s*</tool_call>", RegexOptions.Singleline)]
    private static partial Regex ToolCallRegex();

    [GeneratedRegex(@"^---\s+\S+", RegexOptions.Multiline)]
    private static partial Regex UnifiedDiffOldHeaderRegex();

    [GeneratedRegex(@"^\+\+\+\s+\S+", RegexOptions.Multiline)]
    private static partial Regex UnifiedDiffNewHeaderRegex();

    [GeneratedRegex(@"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", RegexOptions.Multiline)]
    private static partial Regex UnifiedDiffHunkHeaderRegex();

    [GeneratedRegex(@"^(?:pattern|regex|rx|pat|def\s+\w+)\s*(?:=|\()", RegexOptions.IgnoreCase)]
    private static partial Regex RegexCodeWrapperAssignRegex();

    [GeneratedRegex(@"\[numthreads\([^\]]+\)\]\s*(?:\[[^\]]+\]\s*)*void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", RegexOptions.Singleline)]
    private static partial Regex HlslEntryRegex();

    [GeneratedRegex(@"(?:""(?:\\.|[^""\\])*""|@""(?:""""|[^""])*"")")]
    private static partial Regex CSharpStringLiteralRegex();

    [GeneratedRegex(@"\b([A-Za-z0-9_]*(?:ApiKey|Api_Key|Secret|SecretKey|Password|Passwd|AccessToken|AuthToken|BearerToken|PrivateKey|ConnectionString|ConnStr)[A-Za-z0-9_]*)\s*=\s*""([^""]{6,})""", RegexOptions.IgnoreCase)]
    private static partial Regex CSharpHardcodedSecretAssignRegex();

    [GeneratedRegex(@"(?:sk-[A-Za-z0-9]{16,}|sk_live_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{30,}|xox[baprs]-[0-9A-Za-z\-]{10,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)")]
    private static partial Regex KnownSecretTokenRegex();

    [GeneratedRegex(@"<!--.*?-->", RegexOptions.Singleline)]
    private static partial Regex HtmlCommentRegex();

    [GeneratedRegex(@"<script\b([^>]*)>(.*?)</script\s*>", RegexOptions.Singleline | RegexOptions.IgnoreCase)]
    private static partial Regex HtmlScriptBlockRegex();

    [GeneratedRegex(@"<style\b[^>]*>(.*?)</style\s*>", RegexOptions.Singleline | RegexOptions.IgnoreCase)]
    private static partial Regex HtmlStyleBlockRegex();

    [GeneratedRegex(@"<(/?)(head|body|style|script)\b[^>]*>", RegexOptions.IgnoreCase)]
    private static partial Regex HtmlStructuralTagRegex();

    [GeneratedRegex(@"\bid\s*=\s*(?:""([A-Za-z_][A-Za-z0-9_:\.-]*)""|'([A-Za-z_][A-Za-z0-9_:\.-]*)')", RegexOptions.IgnoreCase)]
    private static partial Regex HtmlIdAttrRegex();

    [GeneratedRegex(@"\bdocument\.getElementById\s*\(\s*(?:""([A-Za-z_][A-Za-z0-9_:\.-]*)""|'([A-Za-z_][A-Za-z0-9_:\.-]*)')\s*\)")]
    private static partial Regex JsGetElementByIdRegex();

    [GeneratedRegex(@"\bdocument\.querySelector\s*\(\s*(?:""#([A-Za-z_][A-Za-z0-9_:\.-]*)""|'#([A-Za-z_][A-Za-z0-9_:\.-]*)')\s*\)")]
    private static partial Regex JsQuerySelectorIdRegex();

    [GeneratedRegex(@"//[^\r\n]*|/\*.*?\*/", RegexOptions.Singleline)]
    private static partial Regex JsCommentsRegex();

    public RlvrBuiltinVerifier(RlvrVerifierOptions? options = null)
    {
        _options = options ?? new RlvrVerifierOptions();
    }

    public async Task<RlvrVerificationResult> VerifyAsync(RlvrPrompt prompt, string completionText, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        if (string.IsNullOrWhiteSpace(completionText))
            return Fail(prompt.Verifier, "Empty completion.");

        string kind = (prompt.Verifier ?? string.Empty).Trim().ToLowerInvariant();
        return kind switch
        {
            "final_answer" or "math" => VerifyFinalAnswer(prompt, completionText),
            "python_runtime" or "python" => await VerifyPythonAsync(prompt, completionText, ct).ConfigureAwait(false),
            "html_css_js" or "html" => await VerifyHtmlCssJsAsync(prompt, completionText, ct).ConfigureAwait(false),
            "csharp_roslyn" or "csharp" or "cs" => await VerifyCSharpAsync(prompt, completionText, ct).ConfigureAwait(false),
            "hlsl_dxc" or "hlsl" => await VerifyHlslAsync(prompt, completionText, ct).ConfigureAwait(false),
            "unified_diff" or "diff" => VerifyUnifiedDiff(completionText),
            "regex" or "regexp" => VerifyRegex(prompt, completionText),
            "tool_call" => VerifyToolCall(completionText),
            "json" => VerifyJson(completionText),
            _ => Pass(kind)
        };
    }

    public static string? ExtractCodeBlock(string text, params string[] langs)
    {
        var matches = FencedCodeBlockRegex().Matches(text);
        if (matches.Count == 0) return null;
        if (langs == null || langs.Length == 0) return matches[^1].Groups[2].Value.Trim();

        foreach (string lang in langs)
        {
            for (int i = matches.Count - 1; i >= 0; i--)
            {
                string info = matches[i].Groups[1].Value.Trim();
                int spaceIdx = info.IndexOfAny([' ', '\t']);
                if (spaceIdx >= 0) info = info[..spaceIdx];
                if (string.Equals(info, lang, StringComparison.OrdinalIgnoreCase))
                    return matches[i].Groups[2].Value.Trim();
            }
        }

        for (int i = matches.Count - 1; i >= 0; i--)
        {
            if (string.IsNullOrWhiteSpace(matches[i].Groups[1].Value))
                return matches[i].Groups[2].Value.Trim();
        }
        return null;
    }

    private static RlvrVerificationResult VerifyFinalAnswer(RlvrPrompt prompt, string text)
    {
        var matches = FinalAnswerRegex().Matches(text);
        if (matches.Count == 0)
            return Fail("final_answer", "Missing required `FINAL_ANSWER: <value>` line.");

        string val = matches[^1].Groups[1].Value.Trim();
        if (string.IsNullOrWhiteSpace(val))
            return Fail("final_answer", "Empty FINAL_ANSWER value.");
        if (val.StartsWith('*') || val.EndsWith('*') || val.Contains("**", StringComparison.Ordinal) || val.Contains('`', StringComparison.Ordinal))
            return Fail("final_answer", "FINAL_ANSWER must be plain text without markdown formatting.");

        if (!string.IsNullOrWhiteSpace(prompt.Answer))
        {
            string expected = prompt.Answer.Trim();
            if (!AnswersMatch(val, expected))
                return Fail("final_answer", $"Answer mismatch: got '{val}', expected '{expected}'.");
        }

        return Pass("final_answer");
    }

    private static bool AnswersMatch(string actual, string expected)
    {
        string a = actual.Trim().TrimEnd('.', ';');
        string e = expected.Trim().TrimEnd('.', ';');
        if (string.Equals(a, e, StringComparison.OrdinalIgnoreCase)) return true;

        if (TryParseNumberOrFraction(a, out double va) && TryParseNumberOrFraction(e, out double ve))
        {
            return Math.Abs(va - ve) <= 1e-6 * Math.Max(1.0, Math.Abs(ve));
        }
        return false;
    }

    private static bool TryParseNumberOrFraction(string s, out double value)
    {
        string clean = s.Replace(",", "", StringComparison.Ordinal).Trim();
        int slash = clean.IndexOf('/');
        if (slash > 0 && slash < clean.Length - 1 &&
            double.TryParse(clean[..slash].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double num) &&
            double.TryParse(clean[(slash + 1)..].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double den) &&
            Math.Abs(den) > 1e-12)
        {
            value = num / den;
            return double.IsFinite(value);
        }
        return double.TryParse(clean, NumberStyles.Float, CultureInfo.InvariantCulture, out value) && double.IsFinite(value);
    }

    private async Task<RlvrVerificationResult> VerifyPythonAsync(RlvrPrompt prompt, string text, CancellationToken ct)
    {
        string? code = ExtractCodeBlock(text, "python", "py");
        if (string.IsNullOrWhiteSpace(code))
            return Fail("python_runtime", "Missing ```python code block.");

        if (!_options.EnableSubprocessChecks)
            return Pass("python_runtime");

        string tempDir = CreateTempDir();
        try
        {
            string codePath = Path.Combine(tempDir, "solution.py");
            string runnerPath = Path.Combine(tempDir, "_runner.py");
            string assertsPath = Path.Combine(tempDir, "asserts.txt");

            await File.WriteAllTextAsync(codePath, code, Utf8NoBom, ct).ConfigureAwait(false);
            await File.WriteAllTextAsync(assertsPath, prompt.Asserts ?? string.Empty, Utf8NoBom, ct).ConfigureAwait(false);
            await File.WriteAllTextAsync(runnerPath, PythonRlvrRunnerScript, Utf8NoBom, ct).ConfigureAwait(false);

            var (exitCode, stdout, stderr, timedOut, launched) =
                await RunProcessAsync(_options.PythonExe, ["-I", "-B", runnerPath, codePath, assertsPath], tempDir, ct).ConfigureAwait(false);

            if (!launched && !OperatingSystem.IsWindows() && string.Equals(_options.PythonExe, "python", StringComparison.Ordinal))
            {
                (exitCode, stdout, stderr, timedOut, launched) =
                    await RunProcessAsync("python3", ["-I", "-B", runnerPath, codePath, assertsPath], tempDir, ct).ConfigureAwait(false);
            }

            if (!launched)
                return Fail("python_runtime", $"Python executable '{_options.PythonExe}' unavailable.");
            if (timedOut)
                return Fail("python_runtime", $"Python runtime verification timed out after {_options.ProcessTimeout.TotalMilliseconds:F0} ms.");
            if (exitCode != 0)
            {
                string err = !string.IsNullOrWhiteSpace(stderr) ? stderr.Trim() : stdout.Trim();
                if (err.Length > 600) err = err[..600];
                return Fail("python_runtime", string.IsNullOrWhiteSpace(err) ? "Python runtime verification failed." : err);
            }
            return Pass("python_runtime");
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    private async Task<RlvrVerificationResult> VerifyHtmlCssJsAsync(RlvrPrompt prompt, string text, CancellationToken ct)
    {
        string? html = ExtractCodeBlock(text, "html", "htm");
        if (string.IsNullOrWhiteSpace(html))
        {
            if (text.Contains("<!DOCTYPE html", StringComparison.OrdinalIgnoreCase) || text.Contains("<html", StringComparison.OrdinalIgnoreCase))
                html = text;
            else
                return Fail("html_css_js", "Missing ```html single-file document.");
        }

        if (!html.Contains("<!DOCTYPE html", StringComparison.OrdinalIgnoreCase) && !html.Contains("<html", StringComparison.OrdinalIgnoreCase))
            return Fail("html_css_js", "Missing <!DOCTYPE html> or <html> tag.");
        if (!html.Contains("</html>", StringComparison.OrdinalIgnoreCase))
            return Fail("html_css_js", "Missing closing </html> tag.");

        string noComments = HtmlCommentRegex().Replace(html, string.Empty);
        string stripped = HtmlStyleBlockRegex().Replace(HtmlScriptBlockRegex().Replace(noComments, "<script></script>"), "<style></style>");

        int headOpen = 0, headClose = 0, bodyOpen = 0, bodyClose = 0, styleOpen = 0, styleClose = 0, scriptOpen = 0, scriptClose = 0;
        foreach (Match m in HtmlStructuralTagRegex().Matches(stripped))
        {
            bool isClose = m.Groups[1].Value == "/";
            switch (m.Groups[2].Value.ToLowerInvariant())
            {
                case "head": if (isClose) headClose++; else headOpen++; break;
                case "body": if (isClose) bodyClose++; else bodyOpen++; break;
                case "style": if (isClose) styleClose++; else styleOpen++; break;
                case "script": if (isClose) scriptClose++; else scriptOpen++; break;
            }
        }
        if (headOpen != headClose || bodyOpen != bodyClose || styleOpen != styleClose || scriptOpen != scriptClose)
            return Fail("html_css_js", "Unbalanced structural HTML tags (<head>/<body>/<style>/<script>).");

        // Validate CSS brace balance across <style> blocks
        foreach (Match sm in HtmlStyleBlockRegex().Matches(noComments))
        {
            if (!IsBalancedBraces(sm.Groups[1].Value))
                return Fail("html_css_js", "Unbalanced braces in <style> block.");
        }

        // Collect defined DOM IDs & verify required_ids
        string markupOnly = HtmlStyleBlockRegex().Replace(HtmlScriptBlockRegex().Replace(noComments, string.Empty), string.Empty);
        var definedIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (Match m in HtmlIdAttrRegex().Matches(markupOnly))
        {
            string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            if (!string.IsNullOrEmpty(id)) definedIds.Add(id);
        }

        if (prompt.RequiredIds is { Count: > 0 })
        {
            foreach (string req in prompt.RequiredIds)
            {
                if (!definedIds.Contains(req))
                    return Fail("html_css_js", $"Missing required DOM element id=\"{req}\".");
            }
        }

        var scriptMatches = HtmlScriptBlockRegex().Matches(noComments);
        if (scriptMatches.Count == 0)
            return Fail("html_css_js", "Missing <script>...</script> block.");

        var jsBuilder = new StringBuilder();
        foreach (Match sm in scriptMatches)
        {
            jsBuilder.AppendLine(sm.Groups[2].Value);
        }
        string jsCode = jsBuilder.ToString();

        // Cross-reference static DOM IDs referenced by JS
        string jsNoComments = JsCommentsRegex().Replace(jsCode, " ");
        foreach (Match m in JsGetElementByIdRegex().Matches(jsNoComments))
        {
            string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            if (!string.IsNullOrEmpty(id) && !definedIds.Contains(id))
                return Fail("html_css_js", $"JavaScript getElementById('#{id}') references undefined DOM ID.");
        }
        foreach (Match m in JsQuerySelectorIdRegex().Matches(jsNoComments))
        {
            string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            if (!string.IsNullOrEmpty(id) && !definedIds.Contains(id))
                return Fail("html_css_js", $"JavaScript querySelector('#{id}') references undefined DOM ID.");
        }

        if (_options.EnableSubprocessChecks && !string.IsNullOrWhiteSpace(jsCode))
        {
            string tempDir = CreateTempDir();
            try
            {
                string jsPath = Path.Combine(tempDir, "check.js");
                await File.WriteAllTextAsync(jsPath, jsCode, Utf8NoBom, ct).ConfigureAwait(false);
                var (exitCode, _, stderr, timedOut, launched) =
                    await RunProcessAsync(_options.NodeExe, ["--check", jsPath], tempDir, ct).ConfigureAwait(false);
                if (launched)
                {
                    if (timedOut) return Fail("html_css_js", "node --check timed out.");
                    if (exitCode != 0)
                    {
                        string err = stderr.Trim();
                        if (err.Length > 500) err = err[..500];
                        return Fail("html_css_js", $"JavaScript syntax error: {err}");
                    }
                }
            }
            finally
            {
                CleanupTempDir(tempDir);
            }
        }

        return Pass("html_css_js");
    }

    private async Task<RlvrVerificationResult> VerifyCSharpAsync(RlvrPrompt prompt, string text, CancellationToken ct)
    {
        string? code = ExtractCodeBlock(text, "csharp", "cs");
        if (string.IsNullOrWhiteSpace(code))
            return Fail("csharp_roslyn", "Missing ```csharp code block.");
        if (code.Contains("```", StringComparison.Ordinal))
            return Fail("csharp_roslyn", "Stray markdown fences inside C# code block.");
        bool hasBody = (code.Contains('{', StringComparison.Ordinal) && code.Contains('}', StringComparison.Ordinal)) ||
                       code.Contains("=>", StringComparison.Ordinal);
        if (!hasBody || !IsBalancedBraces(code))
            return Fail("csharp_roslyn", "C# code block is missing a balanced type or method body.");

        // Zero-hardcoded-secrets check
        foreach (Match sm in CSharpStringLiteralRegex().Matches(code))
        {
            if (KnownSecretTokenRegex().IsMatch(sm.Value))
                return Fail("csharp_roslyn", "Hardcoded secret token detected in C# source.");
        }
        foreach (Match am in CSharpHardcodedSecretAssignRegex().Matches(code))
        {
            string val = am.Groups[2].Value;
            if (LooksLikeEnvVarName(val)) continue;
            return Fail("csharp_roslyn", $"Hardcoded credential assigned to '{am.Groups[1].Value}'.");
        }

        if (_options.EnableSubprocessChecks && !string.IsNullOrWhiteSpace(_options.HarnessExePath) && File.Exists(_options.HarnessExePath))
        {
            string tempDir = CreateTempDir();
            try
            {
                string csPath = Path.Combine(tempDir, "solution.cs");
                await File.WriteAllTextAsync(csPath, code, Utf8NoBom, ct).ConfigureAwait(false);
                var (exitCode, stdout, stderr, timedOut, launched) =
                    await RunProcessAsync(_options.HarnessExePath, ["--verify-csharp", csPath], tempDir, ct).ConfigureAwait(false);
                if (launched)
                {
                    if (timedOut) return Fail("csharp_roslyn", "C# Roslyn harness timed out.");
                    if (exitCode != 0)
                    {
                        string err = !string.IsNullOrWhiteSpace(stderr) ? stderr.Trim() : stdout.Trim();
                        if (err.Length > 600) err = err[..600];
                        return Fail("csharp_roslyn", string.IsNullOrWhiteSpace(err) ? "C# Roslyn compile failed." : err);
                    }
                }
            }
            finally
            {
                CleanupTempDir(tempDir);
            }
        }

        return Pass("csharp_roslyn");
    }

    private async Task<RlvrVerificationResult> VerifyHlslAsync(RlvrPrompt prompt, string text, CancellationToken ct)
    {
        string? code = ExtractCodeBlock(text, "hlsl", "fx");
        if (string.IsNullOrWhiteSpace(code))
            return Fail("hlsl_dxc", "Missing ```hlsl code block.");

        var entryMatch = HlslEntryRegex().Match(code);
        if (!entryMatch.Success)
            return Fail("hlsl_dxc", "Missing [numthreads(...)] compute shader entry point.");
        if (!IsBalancedBraces(code))
            return Fail("hlsl_dxc", "Unbalanced braces in HLSL shader.");

        string entry = entryMatch.Groups[1].Value;
        if (_options.EnableSubprocessChecks)
        {
            string? dxc = _options.DxcExePath;
            string? harness = _options.HarnessExePath;
            if (!string.IsNullOrWhiteSpace(harness) && File.Exists(harness))
            {
                string tempDir = CreateTempDir();
                try
                {
                    string hlslPath = Path.Combine(tempDir, "shader.hlsl");
                    await File.WriteAllTextAsync(hlslPath, code, Utf8NoBom, ct).ConfigureAwait(false);
                    var (exitCode, stdout, stderr, timedOut, launched) =
                        await RunProcessAsync(harness, ["--verify-hlsl", hlslPath, "cs_6_6", entry], tempDir, ct).ConfigureAwait(false);
                    if (launched)
                    {
                        if (timedOut) return Fail("hlsl_dxc", "HLSL verification harness timed out.");
                        if (exitCode != 0)
                        {
                            string err = !string.IsNullOrWhiteSpace(stderr) ? stderr.Trim() : stdout.Trim();
                            if (err.Length > 600) err = err[..600];
                            return Fail("hlsl_dxc", string.IsNullOrWhiteSpace(err) ? "HLSL compile failed." : err);
                        }
                    }
                }
                finally
                {
                    CleanupTempDir(tempDir);
                }
            }
            else if (!string.IsNullOrWhiteSpace(dxc) && File.Exists(dxc))
            {
                string tempDir = CreateTempDir();
                try
                {
                    string hlslPath = Path.Combine(tempDir, "shader.hlsl");
                    string dxilPath = Path.Combine(tempDir, "shader.dxil");
                    await File.WriteAllTextAsync(hlslPath, code, Utf8NoBom, ct).ConfigureAwait(false);
                    var (exitCode, _, stderr, timedOut, launched) =
                        await RunProcessAsync(dxc, ["-T", "cs_6_6", "-E", entry, "-Fo", dxilPath, hlslPath], tempDir, ct).ConfigureAwait(false);
                    if (launched)
                    {
                        if (timedOut) return Fail("hlsl_dxc", "dxc timed out.");
                        if (exitCode != 0)
                        {
                            string err = stderr.Trim();
                            if (err.Length > 600) err = err[..600];
                            return Fail("hlsl_dxc", string.IsNullOrWhiteSpace(err) ? "dxc compile failed." : err);
                        }
                    }
                }
                finally
                {
                    CleanupTempDir(tempDir);
                }
            }
        }

        return Pass("hlsl_dxc");
    }

    private static RlvrVerificationResult VerifyUnifiedDiff(string text)
    {
        string? diff = ExtractCodeBlock(text, "diff", "patch");
        if (string.IsNullOrWhiteSpace(diff))
        {
            if (text.Contains("--- ", StringComparison.Ordinal) && text.Contains("+++ ", StringComparison.Ordinal))
                diff = text.Trim();
            else
                return Fail("unified_diff", "Missing ```diff unified diff block.");
        }
        if (diff.Contains("```", StringComparison.Ordinal))
            return Fail("unified_diff", "Stray markdown fences in unified diff.");

        string normalized = diff.Replace("\r\n", "\n", StringComparison.Ordinal);
        if (!UnifiedDiffOldHeaderRegex().IsMatch(normalized) || !UnifiedDiffNewHeaderRegex().IsMatch(normalized))
            return Fail("unified_diff", "Missing '---' or '+++' unified diff headers.");
        if (!UnifiedDiffHunkHeaderRegex().IsMatch(normalized))
            return Fail("unified_diff", "Missing numeric '@@ -a,b +c,d @@' hunk header.");

        return Pass("unified_diff");
    }

    private static RlvrVerificationResult VerifyRegex(RlvrPrompt prompt, string text)
    {
        string? pattern = ExtractCodeBlock(text, "regex", "regexp");
        if (string.IsNullOrWhiteSpace(pattern))
            return Fail("regex", "Missing ```regex code block.");

        string trimmed = pattern.Trim();
        int nonEmptyLines = 0;
        foreach (string ln in trimmed.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n'))
        {
            if (!string.IsNullOrWhiteSpace(ln)) nonEmptyLines++;
        }
        if (nonEmptyLines != 1)
            return Fail("regex", "Regex block must contain a single-line pattern.");
        if (trimmed.StartsWith("import ", StringComparison.Ordinal) ||
            trimmed.Contains("re.compile(", StringComparison.Ordinal) ||
            RegexCodeWrapperAssignRegex().IsMatch(trimmed))
        {
            return Fail("regex", "Regex block must contain raw pattern only, not code wrappers.");
        }

        Regex compiled;
        try
        {
            compiled = new Regex(trimmed, RegexOptions.CultureInvariant, TimeSpan.FromMilliseconds(200));
        }
        catch (ArgumentException ex)
        {
            return Fail("regex", $"Invalid regular expression: {ex.Message}");
        }

        if (prompt.MatchPos is { Count: > 0 })
        {
            foreach (string pos in prompt.MatchPos)
            {
                try
                {
                    if (!compiled.IsMatch(pos))
                        return Fail("regex", $"Regex failed to match required positive case '{pos}'.");
                }
                catch (RegexMatchTimeoutException)
                {
                    return Fail("regex", $"Regex timed out on positive case '{pos}' (catastrophic backtracking).");
                }
            }
        }

        if (prompt.MatchNeg is { Count: > 0 })
        {
            foreach (string neg in prompt.MatchNeg)
            {
                try
                {
                    if (compiled.IsMatch(neg))
                        return Fail("regex", $"Regex erroneously matched negative case '{neg}'.");
                }
                catch (RegexMatchTimeoutException)
                {
                    return Fail("regex", $"Regex timed out on negative case '{neg}' (catastrophic backtracking).");
                }
            }
        }

        return Pass("regex");
    }

    private static RlvrVerificationResult VerifyToolCall(string text)
    {
        var m = ToolCallRegex().Match(text);
        if (!m.Success)
            return Fail("tool_call", "Missing <tool_call>{...}</tool_call> wrapper.");
        try
        {
            using var doc = JsonDocument.Parse(m.Groups[1].Value);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return Fail("tool_call", "Tool call payload must be a JSON object.");
            if (!root.TryGetProperty("name", out var nameProp) || nameProp.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(nameProp.GetString()))
                return Fail("tool_call", "Tool call JSON missing non-empty string 'name'.");
            if (!root.TryGetProperty("arguments", out var argsProp) || argsProp.ValueKind != JsonValueKind.Object)
                return Fail("tool_call", "Tool call JSON missing object 'arguments'.");
            return Pass("tool_call");
        }
        catch (JsonException ex)
        {
            return Fail("tool_call", $"Invalid JSON in <tool_call>: {ex.Message}");
        }
    }

    private static RlvrVerificationResult VerifyJson(string text)
    {
        string payload = ExtractCodeBlock(text, "json") ?? text.Trim();
        try
        {
            using var _ = JsonDocument.Parse(payload);
            return Pass("json");
        }
        catch (JsonException ex)
        {
            return Fail("json", $"Invalid JSON: {ex.Message}");
        }
    }

    private static bool IsBalancedBraces(string code)
    {
        int depth = 0;
        char quote = '\0';
        bool verbatim = false;
        for (int i = 0; i < code.Length; i++)
        {
            char c = code[i];
            if (quote != '\0')
            {
                if (verbatim)
                {
                    if (c == '"')
                    {
                        if (i + 1 < code.Length && code[i + 1] == '"') { i++; continue; }
                        quote = '\0';
                        verbatim = false;
                    }
                    continue;
                }
                if (c == '\\' && i + 1 < code.Length) { i++; continue; }
                if (c == quote) quote = '\0';
                continue;
            }
            // Skip single-line // comments (which frequently contain apostrophes like "don't")
            if (c == '/' && i + 1 < code.Length && code[i + 1] == '/')
            {
                i += 2;
                while (i < code.Length && code[i] != '\n') i++;
                continue;
            }
            // Skip multi-line /* ... */ comments
            if (c == '/' && i + 1 < code.Length && code[i + 1] == '*')
            {
                i += 2;
                bool closed = false;
                while (i + 1 < code.Length)
                {
                    if (code[i] == '*' && code[i + 1] == '/')
                    {
                        i++;
                        closed = true;
                        break;
                    }
                    i++;
                }
                if (!closed) return false;
                continue;
            }
            // C# verbatim strings @"..." (and $@"..." / @$"...")
            if (c == '@' && i + 1 < code.Length && code[i + 1] == '"')
            {
                quote = '"';
                verbatim = true;
                i++;
                continue;
            }
            if (c == '"' || c == '\'') { quote = c; continue; }
            if (c == '{') depth++;
            else if (c == '}')
            {
                depth--;
                if (depth < 0) return false;
            }
        }
        return depth == 0 && quote == '\0';
    }

    private static bool LooksLikeEnvVarName(string value)
    {
        if (value.Length == 0 || value.Length > 64) return false;
        foreach (char c in value)
        {
            if (!(c is (>= 'A' and <= 'Z') or (>= '0' and <= '9') or '_')) return false;
        }
        return value.Contains('_', StringComparison.Ordinal);
    }

    private async Task<(int ExitCode, string Stdout, string Stderr, bool TimedOut, bool Launched)> RunProcessAsync(
        string exe,
        IReadOnlyList<string> args,
        string workDir,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = exe,
            WorkingDirectory = workDir,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };
        foreach (string arg in args) psi.ArgumentList.Add(arg);

        Process proc;
        try
        {
            proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start verifier process.");
        }
        catch (Exception ex) when (ex is Win32Exception or FileNotFoundException or InvalidOperationException)
        {
            return (-1, string.Empty, ex.Message, false, false);
        }

        using (proc)
        {
            var stdoutTask = proc.StandardOutput.ReadToEndAsync(ct);
            var stderrTask = proc.StandardError.ReadToEndAsync(ct);

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(_options.ProcessTimeout);
            try
            {
                await proc.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
                string stdout = await stdoutTask.ConfigureAwait(false);
                string stderr = await stderrTask.ConfigureAwait(false);
                return (proc.ExitCode, stdout, stderr, false, true);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                try { proc.Kill(entireProcessTree: true); } catch { /* best-effort */ }
                return (-1, string.Empty, "Timed out", true, true);
            }
        }
    }

    private static string CreateTempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "GlacierRlvrVerify_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTempDir(string dir)
    {
        try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); }
        catch { /* best-effort */ }
    }

    private static RlvrVerificationResult Pass(string name) => new(true, 1.0, null, name);
    private static RlvrVerificationResult Fail(string name, string reason) => new(false, 0.0, reason, name);

    private const string PythonRlvrRunnerScript = """
import ast
import sys
import traceback
import types

FORBIDDEN_IMPORTS = {
    "subprocess", "socket", "ssl", "http", "urllib", "urllib3", "ftplib", "smtplib",
    "requests", "httpx", "aiohttp", "ctypes", "cffi", "shutil", "multiprocessing",
    "webbrowser", "pty", "fcntl", "winreg", "signal", "sqlite3", "venv", "pip"
}
FORBIDDEN_CALLS = {"input", "open", "exec", "eval", "__import__", "compile"}

def check_safe(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    raise RuntimeError(f"Forbidden import: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                raise RuntimeError(f"Forbidden import: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise RuntimeError(f"Forbidden call: {node.func.id}")

def main():
    code_path = sys.argv[1]
    asserts_path = sys.argv[2] if len(sys.argv) > 2 else ""
    with open(code_path, "r", encoding="utf-8-sig") as f:
        src = f.read()
    tree = ast.parse(src, filename="solution.py")
    check_safe(tree)
    mod = types.ModuleType("solution")
    exec(compile(tree, "solution.py", "exec"), mod.__dict__)
    if asserts_path:
        with open(asserts_path, "r", encoding="utf-8-sig") as af:
            assert_src = af.read().strip()
        if assert_src:
            atree = ast.parse(assert_src, filename="asserts.py")
            check_safe(atree)
            exec(compile(atree, "asserts.py", "exec"), mod.__dict__)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.stderr.write(traceback.format_exc(limit=4))
        sys.exit(1)
""";
}
