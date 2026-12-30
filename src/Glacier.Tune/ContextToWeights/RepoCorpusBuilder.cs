namespace Glacier.Tune.ContextToWeights;

using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

/// <summary>
/// Options controlling deterministic repository micro-corpus packing for Pillar 26 Track A Repo-to-LoRA.
/// </summary>
public sealed class RepoCorpusOptions
{
    public int MinTokens { get; set; } = 20_000;
    public int MaxTokens { get; set; } = 100_000;
    public int MaxSignaturesPerFile { get; set; } = 40;
    public int MaxTestIdioms { get; set; } = 60;
    public bool EnforceMinTokenWarning { get; set; } = false;
    public bool IncludeReadme { get; set; } = true;
}

/// <summary>
/// Single packed entry in the deterministic context-distillation micro-dataset.
/// </summary>
public sealed record RepoCorpusEntry(
    string Category,
    string RelativePath,
    string Content,
    int EstimatedTokens);

/// <summary>
/// Output artifact produced by <see cref="RepoCorpusBuilder"/>.
/// </summary>
public sealed record RepoCorpusResult(
    string RepoRoot,
    string CorpusSha256,
    int TotalEstimatedTokens,
    int TotalBytes,
    int FilesIncluded,
    int FilesExcludedSecretOrNoise,
    int FilesRedacted,
    IReadOnlyList<RepoCorpusEntry> Entries,
    IReadOnlyList<string> Warnings)
{
    /// <summary>
    /// Serializes entries as ChatML-compatible JSONL lines for <c>Glacier.Tune</c> distillation.
    /// </summary>
    public string ToJsonl()
    {
        var sb = new StringBuilder();
        foreach (var entry in Entries)
        {
            using var ms = new MemoryStream();
            using (var w = new Utf8JsonWriter(ms))
            {
                w.WriteStartObject();
                w.WritePropertyName("messages");
                w.WriteStartArray();

                w.WriteStartObject();
                w.WriteString("role", "system");
                w.WriteString("content", "You are a repository architecture and convention specialist.");
                w.WriteEndObject();

                w.WriteStartObject();
                w.WriteString("role", "user");
                w.WriteString("content", $"Summarize the canonical conventions and API contracts in {entry.RelativePath} ({entry.Category}).");
                w.WriteEndObject();

                w.WriteStartObject();
                w.WriteString("role", "assistant");
                w.WriteString("content", entry.Content);
                w.WriteEndObject();

                w.WriteEndArray();
                w.WriteEndObject();
            }
            sb.AppendLine(Encoding.UTF8.GetString(ms.ToArray()));
        }
        return sb.ToString();
    }
}

/// <summary>
/// Deterministic repository corpus packer for Pillar 26 Track A micro-LoRA distillation.
/// Packs <c>AGENTS.md</c>, <c>docs/architecture.md</c>, public API signatures, and canonical test idioms
/// within a <c>20K–100K</c> token budget while strictly excluding secrets, vaults, keys, and build logs.
/// </summary>
public static partial class RepoCorpusBuilder
{
    private static readonly HashSet<string> ExcludedDirectoryNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ".git", "bin", "obj", "node_modules", ".vs", ".idea", "TestResults",
        "logs", "tmp", "temp", "tune_output", "artifacts", "packages", "__pycache__"
    };

    private static readonly HashSet<string> ExcludedExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".vault", ".env", ".pem", ".key", ".pfx", ".p12", ".jks", ".keystore",
        ".log", ".bin", ".gguf", ".safetensors", ".cubin", ".hsaco", ".spv",
        ".dll", ".exe", ".pdb", ".so", ".dylib", ".zip", ".tar", ".gz", ".7z",
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".wav", ".mp3"
    };

    private static readonly string[] ExcludedFileSubstrings =
    [
        ".vault", ".env", "vault_pass", "id_rsa", "id_ed25519", "id_ecdsa",
        "credentials", "secret", "apikey", "api_key", "access_key", "token.txt"
    ];

    [GeneratedRegex(@"^\s*(public|internal|protected)\s+(static\s+|sealed\s+|abstract\s+|partial\s+|readonly\s+|unsafe\s+)*(class|struct|record(\s+struct|\s+class)?|interface|enum)\s+\w+.*$", RegexOptions.Compiled)]
    private static partial Regex TypeDeclRegex();

    [GeneratedRegex(@"^\s*public\s+(static\s+|virtual\s+|override\s+|async\s+|unsafe\s+)*[\w<>\[\],\.\?\s\*]+\s+\w+\s*(\<[^\>]+\>)?\s*\([^;]*\)\s*(;|\=\>|\{|$)", RegexOptions.Compiled)]
    private static partial Regex PublicMethodRegex();

    [GeneratedRegex(@"(-----BEGIN\s+[A-Z0-9\s]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9\-_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{30,})", RegexOptions.Compiled)]
    private static partial Regex SecretContentRegex();

    [GeneratedRegex(@"(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|password|passphrase)\s*[:=]\s*['""][^'""]{8,}['""]", RegexOptions.Compiled)]
    private static partial Regex InlineCredentialAssignRegex();

    public static RepoCorpusResult Build(string repoRoot, RepoCorpusOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repoRoot);
        string fullRoot = Path.GetFullPath(repoRoot);
        if (!Directory.Exists(fullRoot))
            throw new DirectoryNotFoundException($"Repository root not found: {fullRoot}");

        var opts = options ?? new RepoCorpusOptions();
        if (opts.MinTokens <= 0 || opts.MaxTokens < opts.MinTokens)
            throw new ArgumentOutOfRangeException(nameof(options), "Invalid MinTokens/MaxTokens budget.");

        var entries = new List<RepoCorpusEntry>();
        var warnings = new List<string>();
        int totalTokens = 0;
        int totalBytes = 0;
        int excludedCount = 0;
        int redactedCount = 0;

        // 1. Canonical docs first (deterministic priority order)
        TryAddDocFile(fullRoot, "AGENTS.md", "conventions", opts, entries, ref totalTokens, ref totalBytes, ref excludedCount, ref redactedCount);
        TryAddDocFile(fullRoot, "docs/architecture.md", "architecture", opts, entries, ref totalTokens, ref totalBytes, ref excludedCount, ref redactedCount);
        if (opts.IncludeReadme)
        {
            TryAddDocFile(fullRoot, "README.md", "overview", opts, entries, ref totalTokens, ref totalBytes, ref excludedCount, ref redactedCount);
        }

        // 2. Enumerate candidate source and test files deterministically
        var csFiles = new List<string>();
        var testFiles = new List<string>();
        CollectFilesDeterministic(fullRoot, fullRoot, csFiles, testFiles, ref excludedCount);

        // 3. Extract public API & type signatures
        foreach (string relPath in csFiles)
        {
            if (totalTokens >= opts.MaxTokens) break;
            string absPath = Path.Combine(fullRoot, relPath.Replace('/', Path.DirectorySeparatorChar));
            string raw;
            try { raw = File.ReadAllText(absPath); }
            catch { continue; }

            if (ContainsHardSecret(raw))
            {
                excludedCount++;
                warnings.Add($"Excluded secret-bearing source file: {relPath}");
                continue;
            }

            string? sigs = ExtractSignatures(raw, opts.MaxSignaturesPerFile);
            if (string.IsNullOrWhiteSpace(sigs)) continue;

            sigs = RedactInlineCredentials(sigs, out bool redacted);
            if (redacted) redactedCount++;

            AddBoundedEntry("api-signatures", relPath, sigs, opts.MaxTokens, entries, ref totalTokens, ref totalBytes);
        }

        // 4. Extract canonical test idioms
        int addedTests = 0;
        foreach (string relPath in testFiles)
        {
            if (totalTokens >= opts.MaxTokens || addedTests >= opts.MaxTestIdioms) break;
            string absPath = Path.Combine(fullRoot, relPath.Replace('/', Path.DirectorySeparatorChar));
            string raw;
            try { raw = File.ReadAllText(absPath); }
            catch { continue; }

            if (ContainsHardSecret(raw))
            {
                excludedCount++;
                warnings.Add($"Excluded secret-bearing test file: {relPath}");
                continue;
            }

            string? snippet = ExtractTestIdiom(raw);
            if (string.IsNullOrWhiteSpace(snippet)) continue;

            snippet = RedactInlineCredentials(snippet, out bool redacted);
            if (redacted) redactedCount++;

            if (AddBoundedEntry("test-idiom", relPath, snippet, opts.MaxTokens, entries, ref totalTokens, ref totalBytes))
            {
                addedTests++;
            }
        }

        if (opts.EnforceMinTokenWarning && totalTokens < opts.MinTokens)
        {
            warnings.Add($"Corpus estimated tokens ({totalTokens:N0}) below target minimum ({opts.MinTokens:N0}).");
        }

        // Compute deterministic corpus SHA-256 over canonical path + normalized content
        string corpusSha = ComputeCorpusSha256(entries);
        return new RepoCorpusResult(
            fullRoot,
            corpusSha,
            totalTokens,
            totalBytes,
            entries.Count,
            excludedCount,
            redactedCount,
            entries,
            warnings);
    }

    public static bool IsExcludedPath(string relativePosixPath)
    {
        if (string.IsNullOrWhiteSpace(relativePosixPath)) return true;

        string normalized = relativePosixPath.Replace('\\', '/');
        var segments = normalized.Split('/', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < segments.Length - 1; i++)
        {
            if (ExcludedDirectoryNames.Contains(segments[i]))
                return true;
        }

        string fileName = segments[^1];
        if (fileName.StartsWith(".env", StringComparison.OrdinalIgnoreCase) ||
            fileName.StartsWith(".vault", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        string ext = Path.GetExtension(fileName);
        if (!string.IsNullOrEmpty(ext) && ExcludedExtensions.Contains(ext))
            return true;

        for (int i = 0; i < ExcludedFileSubstrings.Length; i++)
        {
            if (fileName.Contains(ExcludedFileSubstrings[i], StringComparison.OrdinalIgnoreCase))
                return true;
        }

        return false;
    }

    public static int EstimateTokens(string text)
        => string.IsNullOrEmpty(text) ? 0 : Math.Max(1, (Encoding.UTF8.GetByteCount(text) + 3) / 4);

    private static void TryAddDocFile(
        string fullRoot,
        string relativePosixPath,
        string category,
        RepoCorpusOptions opts,
        List<RepoCorpusEntry> entries,
        ref int totalTokens,
        ref int totalBytes,
        ref int excludedCount,
        ref int redactedCount)
    {
        if (totalTokens >= opts.MaxTokens) return;
        string abs = Path.Combine(fullRoot, relativePosixPath.Replace('/', Path.DirectorySeparatorChar));
        if (!File.Exists(abs)) return;
        if (IsExcludedPath(relativePosixPath))
        {
            excludedCount++;
            return;
        }

        string content = NormalizeLineEndings(File.ReadAllText(abs));
        if (ContainsHardSecret(content))
        {
            excludedCount++;
            return;
        }

        content = RedactInlineCredentials(content, out bool redacted);
        if (redacted) redactedCount++;

        AddBoundedEntry(category, relativePosixPath, content, opts.MaxTokens, entries, ref totalTokens, ref totalBytes);
    }

    private static void CollectFilesDeterministic(
        string fullRoot,
        string currentDir,
        List<string> srcFiles,
        List<string> testFiles,
        ref int excludedCount)
    {
        string[] subDirs;
        try { subDirs = Directory.GetDirectories(currentDir); }
        catch { return; }
        Array.Sort(subDirs, StringComparer.Ordinal);

        foreach (string dir in subDirs)
        {
            string name = Path.GetFileName(dir);
            if (ExcludedDirectoryNames.Contains(name))
            {
                excludedCount++;
                continue;
            }
            CollectFilesDeterministic(fullRoot, dir, srcFiles, testFiles, ref excludedCount);
        }

        string[] files;
        try { files = Directory.GetFiles(currentDir); }
        catch { return; }
        Array.Sort(files, StringComparer.Ordinal);

        foreach (string file in files)
        {
            string rel = Path.GetRelativePath(fullRoot, file).Replace('\\', '/');
            if (IsExcludedPath(rel))
            {
                excludedCount++;
                continue;
            }

            if (!rel.EndsWith(".cs", StringComparison.OrdinalIgnoreCase))
                continue;

            if (rel.StartsWith("tests/", StringComparison.OrdinalIgnoreCase) ||
                rel.Contains(".Tests/", StringComparison.OrdinalIgnoreCase))
            {
                testFiles.Add(rel);
            }
            else if (rel.StartsWith("src/", StringComparison.OrdinalIgnoreCase))
            {
                srcFiles.Add(rel);
            }
        }
    }

    private static string? ExtractSignatures(string source, int maxLines)
    {
        string normalized = NormalizeLineEndings(source);
        var sb = new StringBuilder();
        int count = 0;
        foreach (string line in normalized.Split('\n'))
        {
            string trimmed = line.Trim();
            if (trimmed.StartsWith("namespace ", StringComparison.Ordinal))
            {
                sb.AppendLine(trimmed);
                continue;
            }
            if (TypeDeclRegex().IsMatch(line) || PublicMethodRegex().IsMatch(line))
            {
                if (trimmed.Length > 220) trimmed = trimmed[..220];
                sb.AppendLine(trimmed);
                count++;
                if (count >= maxLines) break;
            }
        }
        return count == 0 ? null : sb.ToString().TrimEnd();
    }

    private static string? ExtractTestIdiom(string source)
    {
        string normalized = NormalizeLineEndings(source);
        if (!normalized.Contains("[Fact]", StringComparison.Ordinal) &&
            !normalized.Contains("[Theory]", StringComparison.Ordinal))
        {
            return null;
        }

        var lines = normalized.Split('\n');
        var sb = new StringBuilder();
        int emitted = 0;
        bool capturing = false;
        for (int i = 0; i < lines.Length && emitted < 28; i++)
        {
            string t = lines[i].Trim();
            if (t.StartsWith("public class ", StringComparison.Ordinal) ||
                t.StartsWith("public sealed class ", StringComparison.Ordinal) ||
                t.StartsWith("[Fact]", StringComparison.Ordinal) ||
                t.StartsWith("[Theory]", StringComparison.Ordinal))
            {
                capturing = true;
            }
            if (capturing)
            {
                sb.AppendLine(lines[i]);
                emitted++;
                if (emitted >= 20 && t == "}") break;
            }
        }
        return emitted == 0 ? null : sb.ToString().TrimEnd();
    }

    private static bool AddBoundedEntry(
        string category,
        string relPath,
        string content,
        int maxTokens,
        List<RepoCorpusEntry> entries,
        ref int totalTokens,
        ref int totalBytes)
    {
        int remaining = maxTokens - totalTokens;
        if (remaining <= 0) return false;

        int est = EstimateTokens(content);
        if (est > remaining)
        {
            int maxChars = Math.Max(0, remaining * 4);
            if (maxChars < 64) return false;
            content = content.Length > maxChars ? content[..maxChars] : content;
            est = EstimateTokens(content);
        }

        entries.Add(new RepoCorpusEntry(category, relPath, content, est));
        totalTokens += est;
        totalBytes += Encoding.UTF8.GetByteCount(content);
        return true;
    }

    private static bool ContainsHardSecret(string text)
        => SecretContentRegex().IsMatch(text);

    private static string RedactInlineCredentials(string text, out bool redacted)
    {
        bool changed = false;
        string result = InlineCredentialAssignRegex().Replace(text, m =>
        {
            changed = true;
            return $"{m.Groups[1].Value}=\"[REDACTED]\"";
        });
        redacted = changed;
        return result;
    }

    private static string NormalizeLineEndings(string s)
        => s.Replace("\r\n", "\n", StringComparison.Ordinal).Replace('\r', '\n');

    private static string ComputeCorpusSha256(List<RepoCorpusEntry> entries)
    {
        using var inc = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var e in entries)
        {
            inc.AppendData(Encoding.UTF8.GetBytes(e.Category));
            inc.AppendData([(byte)0]);
            inc.AppendData(Encoding.UTF8.GetBytes(e.RelativePath));
            inc.AppendData([(byte)0]);
            inc.AppendData(Encoding.UTF8.GetBytes(e.Content));
            inc.AppendData([(byte)0x0A]);
        }
        return Convert.ToHexStringLower(inc.GetHashAndReset());
    }
}
