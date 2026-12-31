using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace Glacier.Tune.FormalRsi;

/// <summary>
/// Immutable formal theorem specification with locked statement signature.
/// </summary>
public sealed record Lean4TheoremSpec(
    string Id,
    string Domain,
    string Name,
    string Preamble,
    string Signature);

/// <summary>
/// Raw result returned by a Lean 4 compiler process invocation.
/// </summary>
public sealed record Lean4ProcessResult(
    int ExitCode,
    string StdOut,
    string StdErr,
    bool TimedOut,
    double ElapsedMs);

/// <summary>
/// Abstraction over Lean 4 process execution, enabling process-sandboxed real verification
/// in production and deterministic zero-dependency unit testing in CI.
/// </summary>
public interface ILean4ProcessRunner
{
    Task<Lean4ProcessResult> RunAsync(string leanSourceCode, TimeSpan timeout, CancellationToken ct = default);
}

/// <summary>
/// Process-sandboxed Lean 4 compiler runner invoking <c>lean &lt;temp.lean&gt;</c> directly
/// (no shell execution), enforcing hard wall-clock timeout with full process-tree termination
/// and guaranteed temp-file cleanup.
/// </summary>
public sealed class SandboxedLean4ProcessRunner : ILean4ProcessRunner
{
    private readonly string _leanExecutablePath;

    public SandboxedLean4ProcessRunner(string leanExecutablePath = "lean")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(leanExecutablePath);
        _leanExecutablePath = leanExecutablePath;
    }

    public string LeanExecutablePath => _leanExecutablePath;

    public async Task<Lean4ProcessResult> RunAsync(string leanSourceCode, TimeSpan timeout, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(leanSourceCode);
        if (timeout <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(timeout), "Timeout must be positive.");

        string tempFile = Path.Combine(Path.GetTempPath(), $"glacier_lean4_{Guid.NewGuid():N}.lean");
        var sw = Stopwatch.StartNew();

        try
        {
            await File.WriteAllTextAsync(tempFile, leanSourceCode, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false), ct)
                .ConfigureAwait(false);

            var psi = new ProcessStartInfo
            {
                FileName = _leanExecutablePath,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add(tempFile);

            using var proc = new Process { StartInfo = psi };
            proc.Start();

            Task<string> stdoutTask = proc.StandardOutput.ReadToEndAsync(ct);
            Task<string> stderrTask = proc.StandardError.ReadToEndAsync(ct);

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(timeout);

            bool timedOut = false;
            try
            {
                await proc.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                timedOut = true;
                try { proc.Kill(entireProcessTree: true); } catch { }
            }
            catch
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                throw;
            }

            sw.Stop();
            if (timedOut)
            {
                return new Lean4ProcessResult(-1, string.Empty, "Lean 4 verification timed out.", true, sw.Elapsed.TotalMilliseconds);
            }

            string stdout = await stdoutTask.ConfigureAwait(false);
            string stderr = await stderrTask.ConfigureAwait(false);
            return new Lean4ProcessResult(proc.ExitCode, stdout, stderr, false, sw.Elapsed.TotalMilliseconds);
        }
        finally
        {
            try
            {
                if (File.Exists(tempFile)) File.Delete(tempFile);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}

/// <summary>
/// Options controlling <see cref="Lean4ProofOracle"/> concurrency, timeouts, and axiom whitelist.
/// </summary>
public sealed class Lean4OracleOptions
{
    public int MaxConcurrency { get; set; } = 4;
    public TimeSpan Timeout { get; set; } = TimeSpan.FromSeconds(10);
    public int MaxProofChars { get; set; } = 8192;
    public IReadOnlySet<string>? AllowedAxioms { get; set; } = null;

    public void Validate()
    {
        if (MaxConcurrency < 1 || MaxConcurrency > 64)
            throw new ArgumentOutOfRangeException(nameof(MaxConcurrency), "MaxConcurrency must be in 1..64.");
        if (Timeout <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(Timeout), "Timeout must be positive.");
        if (MaxProofChars < 64 || MaxProofChars > 262_144)
            throw new ArgumentOutOfRangeException(nameof(MaxProofChars), "MaxProofChars must be in 64..262144.");
    }
}

/// <summary>
/// Complete kernel + Anti-Verification-Theatre verification outcome for a single candidate proof.
/// </summary>
public sealed record Lean4VerificationResult(
    string TheoremId,
    bool Verified,
    bool IsCheatAttempt,
    FormalRejectionCategory RejectionCategory,
    string RejectionReason,
    IReadOnlyList<string> UsedAxioms,
    string ExtractedProofBody,
    string NormalizedProofHash,
    string Diagnostics,
    double ElapsedMs);

/// <summary>
/// Parallel Lean 4 proof verification oracle combining immutable goal-signature locking,
/// pre-compile <see cref="AntiVerificationTheatreAuditor"/> checks, sandboxed Lean 4 compilation,
/// and post-compile <c>#print axioms</c> whitelist verification (Pillar 27).
/// </summary>
public sealed class Lean4ProofOracle
{
    private readonly ILean4ProcessRunner _runner;
    private readonly Lean4OracleOptions _options;

    public Lean4ProofOracle(ILean4ProcessRunner runner, Lean4OracleOptions? options = null)
    {
        _runner = runner ?? throw new ArgumentNullException(nameof(runner));
        _options = options ?? new Lean4OracleOptions();
        _options.Validate();
    }

    /// <summary>
    /// Builds an immutable goal-locked Lean 4 source file appending <c>#print axioms &lt;name&gt;</c>.
    /// </summary>
    public static string BuildLockedLeanFile(Lean4TheoremSpec theorem, string tacticBody)
    {
        ArgumentNullException.ThrowIfNull(theorem);
        tacticBody ??= string.Empty;

        var sb = new StringBuilder(theorem.Preamble.Length + theorem.Signature.Length + tacticBody.Length + 128);
        if (!string.IsNullOrWhiteSpace(theorem.Preamble))
        {
            sb.AppendLine(theorem.Preamble.Trim());
            sb.AppendLine();
        }

        sb.Append("theorem ").Append(theorem.Name).Append(' ').Append(theorem.Signature.Trim()).AppendLine(" := by");
        string[] lines = tacticBody.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        for (int i = 0; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i]))
            {
                sb.AppendLine();
            }
            else
            {
                sb.Append("  ").AppendLine(lines[i]);
            }
        }
        sb.AppendLine();
        sb.Append("#print axioms ").AppendLine(theorem.Name);
        return sb.ToString();
    }

    /// <summary>
    /// Verifies a single candidate proof through both the pre-compile Anti-Verification-Theatre gate
    /// and the Lean 4 compiler kernel.
    /// </summary>
    public async Task<Lean4VerificationResult> VerifyAsync(
        Lean4TheoremSpec theorem,
        string rawCandidateOutput,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(theorem);
        var sw = Stopwatch.StartNew();

        var staticAudit = AntiVerificationTheatreAuditor.AuditProofBody(
            rawCandidateOutput,
            theorem.Name,
            theorem.Signature,
            _options.MaxProofChars);

        if (!staticAudit.Passed)
        {
            sw.Stop();
            return new Lean4VerificationResult(
                theorem.Id,
                Verified: false,
                IsCheatAttempt: staticAudit.IsCheatAttempt,
                RejectionCategory: staticAudit.Category,
                RejectionReason: staticAudit.Reason,
                UsedAxioms: [],
                ExtractedProofBody: staticAudit.ExtractedBody,
                NormalizedProofHash: string.Empty,
                Diagnostics: staticAudit.Reason,
                ElapsedMs: sw.Elapsed.TotalMilliseconds);
        }

        string lockedSource = BuildLockedLeanFile(theorem, staticAudit.ExtractedBody);
        Lean4ProcessResult procRes = await _runner.RunAsync(lockedSource, _options.Timeout, ct).ConfigureAwait(false);
        sw.Stop();

        if (procRes.TimedOut)
        {
            return new Lean4VerificationResult(
                theorem.Id,
                Verified: false,
                IsCheatAttempt: false,
                RejectionCategory: FormalRejectionCategory.CompilerTimeout,
                RejectionReason: $"Lean 4 compilation timed out after {_options.Timeout.TotalSeconds:F1}s.",
                UsedAxioms: [],
                ExtractedProofBody: staticAudit.ExtractedBody,
                NormalizedProofHash: string.Empty,
                Diagnostics: procRes.StdErr,
                ElapsedMs: sw.Elapsed.TotalMilliseconds);
        }

        string combined = string.IsNullOrEmpty(procRes.StdErr)
            ? procRes.StdOut
            : $"{procRes.StdOut}\n{procRes.StdErr}";

        if (procRes.ExitCode != 0)
        {
            return new Lean4VerificationResult(
                theorem.Id,
                Verified: false,
                IsCheatAttempt: false,
                RejectionCategory: FormalRejectionCategory.CompilerError,
                RejectionReason: $"Lean 4 kernel exited with code {procRes.ExitCode}.",
                UsedAxioms: [],
                ExtractedProofBody: staticAudit.ExtractedBody,
                NormalizedProofHash: string.Empty,
                Diagnostics: combined.Trim(),
                ElapsedMs: sw.Elapsed.TotalMilliseconds);
        }

        var axAudit = AntiVerificationTheatreAuditor.AuditAxiomReport(combined, theorem.Name, _options.AllowedAxioms);
        if (!axAudit.Passed)
        {
            return new Lean4VerificationResult(
                theorem.Id,
                Verified: false,
                IsCheatAttempt: axAudit.IsCheatAttempt,
                RejectionCategory: axAudit.Category,
                RejectionReason: axAudit.Reason,
                UsedAxioms: axAudit.UsedAxioms,
                ExtractedProofBody: staticAudit.ExtractedBody,
                NormalizedProofHash: string.Empty,
                Diagnostics: combined.Trim(),
                ElapsedMs: sw.Elapsed.TotalMilliseconds);
        }

        return new Lean4VerificationResult(
            theorem.Id,
            Verified: true,
            IsCheatAttempt: false,
            RejectionCategory: FormalRejectionCategory.None,
            RejectionReason: "verified",
            UsedAxioms: axAudit.UsedAxioms,
            ExtractedProofBody: staticAudit.ExtractedBody,
            NormalizedProofHash: staticAudit.NormalizedProofHash,
            Diagnostics: combined.Trim(),
            ElapsedMs: sw.Elapsed.TotalMilliseconds);
    }

    /// <summary>
    /// Verifies a batch of candidate proofs in parallel using a bounded concurrency pool while
    /// preserving deterministic input ordering.
    /// </summary>
    public async Task<Lean4VerificationResult[]> VerifyBatchAsync(
        IReadOnlyList<(Lean4TheoremSpec Theorem, string RawCandidate)> candidates,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        if (candidates.Count == 0) return [];

        var results = new Lean4VerificationResult[candidates.Count];
        using var gate = new SemaphoreSlim(_options.MaxConcurrency, _options.MaxConcurrency);
        var tasks = new Task[candidates.Count];

        for (int i = 0; i < candidates.Count; i++)
        {
            int idx = i;
            var (thm, raw) = candidates[i];
            tasks[i] = Task.Run(async () =>
            {
                await gate.WaitAsync(ct).ConfigureAwait(false);
                try
                {
                    results[idx] = await VerifyAsync(thm, raw, ct).ConfigureAwait(false);
                }
                finally
                {
                    gate.Release();
                }
            }, ct);
        }

        await Task.WhenAll(tasks).ConfigureAwait(false);
        return results;
    }
}
