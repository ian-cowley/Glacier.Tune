using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Glacier.Inference.Engine;
using Glacier.Tune.Trainer;

namespace Glacier.Tune.Alignment;

/// <summary>
/// Structural and overthinking telemetry for a single reasoning completion.
/// </summary>
public sealed record ThinkingTraceAnalysis(
    bool HasThinkBlock,
    string ThinkText,
    string FinalAnswer,
    int EstimatedThinkTokens,
    int EstimatedAnswerTokens,
    int TotalEstimatedTokens,
    int LoopTriggerCount,
    int RepeatedFourGramCount,
    double OverthinkingScore,
    bool IsOverthinkingLoop,
    IReadOnlyList<string> MatchedPhrases);

/// <summary>
/// Benchmark task item for controlled ThinkingCap A/B evaluation.
/// </summary>
public sealed record ThinkingCapBenchmarkSample(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("category")] string Category,
    [property: JsonPropertyName("prompt")] string Prompt,
    [property: JsonPropertyName("expected")] string Expected);

/// <summary>
/// Single-condition evaluation observation for a <see cref="ThinkingCapBenchmarkSample"/>.
/// </summary>
public sealed record ThinkingCapObservation(
    string SampleId,
    string RawCompletion,
    double LatencyMs,
    bool IsCorrect,
    int? ExactThinkTokens = null,
    int? ExactTotalTokens = null);

/// <summary>
/// Aggregate metrics for one experimental condition (e.g., Baseline, ReasoningBudgetPolicy, ThinkingCap LoRA).
/// </summary>
public sealed record ThinkingCapConditionMetrics(
    string ConditionName,
    int SampleCount,
    double AccuracyPercent,
    double MeanThinkTokens,
    double MeanTotalTokens,
    double MeanLatencyMs,
    double OverthinkingLoopRatePercent,
    double MeanLoopTriggersPerSample,
    double TokenReductionVsBaselinePercent,
    double ThinkTokenReductionVsBaselinePercent);

/// <summary>
/// Controlled A/B comparison report across reasoning-control conditions (FUTURE_RESEARCH Item 2.17).
/// </summary>
public sealed record ThinkingCapBenchmarkReport(
    string BaselineConditionName,
    IReadOnlyList<ThinkingCapConditionMetrics> Conditions)
{
    public string ToMarkdownTable()
    {
        var sb = new StringBuilder();
        sb.AppendLine("| Condition | Samples | Accuracy | Mean Think Tok | Mean Total Tok | Think Reduction | Total Reduction | Loop Rate | Mean Latency |");
        sb.AppendLine("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        for (int i = 0; i < Conditions.Count; i++)
        {
            var c = Conditions[i];
            sb.AppendLine(
                $"| {c.ConditionName} | {c.SampleCount} | {c.AccuracyPercent:F1}% | {c.MeanThinkTokens:F1} | {c.MeanTotalTokens:F1} | {c.ThinkTokenReductionVsBaselinePercent:+0.0;-0.0;0.0}% | {c.TokenReductionVsBaselinePercent:+0.0;-0.0;0.0}% | {c.OverthinkingLoopRatePercent:F1}% | {c.MeanLatencyMs:F1} ms |");
        }
        return sb.ToString();
    }
}

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true, WriteIndented = false)]
[JsonSerializable(typeof(ThinkingCapBenchmarkSample))]
[JsonSerializable(typeof(List<ThinkingCapBenchmarkSample>))]
public partial class ThinkingCapJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Pure C# Native AOT-safe analyzer for detecting Qwen-style repetitive <c>&lt;think&gt;</c> overthinking loops
/// ("Wait... Actually... Let me reconsider..."), building anti-overthinking DPO preference datasets,
/// and running controlled A/B evaluations against <see cref="ReasoningBudgetPolicy"/>.
/// </summary>
public static class ThinkingCapPipeline
{
    private const string OpenThinkTag = "<think>";
    private const string CloseThinkTag = "</think>";
    private const string GemmaOpenTag = "<|channel>thought";
    private const string GemmaCloseTag = "<channel|>";

    /// <summary>
    /// Canonical lower-cased self-doubt / circular-reconsideration pivot markers observed in overthinking traces.
    /// </summary>
    public static readonly string[] DefaultLoopTriggerPhrases =
    [
        "wait,",
        "wait...",
        "wait a second",
        "wait a minute",
        "actually,",
        "actually...",
        "let me reconsider",
        "let me double check",
        "let me double-check",
        "let me re-verify",
        "let me think again",
        "hold on",
        "on second thought",
        "hmm, wait",
        "but wait",
        "let's check again",
        "am i sure",
        "let me check that again"
    ];

    /// <summary>
    /// Extracts <c>&lt;think&gt;</c> / <c>&lt;|channel&gt;thought</c> reasoning blocks and quantifies overthinking loops.
    /// </summary>
    public static ThinkingTraceAnalysis AnalyzeTrace(
        string rawCompletion,
        int loopTriggerThreshold = 3,
        int repeatedFourGramThreshold = 4)
    {
        rawCompletion ??= string.Empty;
        ExtractThinkAndAnswer(rawCompletion, out bool hasThink, out string thinkText, out string finalAnswer);

        int thinkTokens = EstimateTokenCount(thinkText);
        int answerTokens = EstimateTokenCount(finalAnswer);
        int totalTokens = thinkTokens + answerTokens;

        string lowerThink = thinkText.ToLowerInvariant();
        int triggerCount = 0;
        var matched = new List<string>();
        for (int i = 0; i < DefaultLoopTriggerPhrases.Length; i++)
        {
            string phrase = DefaultLoopTriggerPhrases[i];
            int count = CountOccurrences(lowerThink, phrase);
            if (count > 0)
            {
                triggerCount += count;
                matched.Add($"{phrase}x{count}");
            }
        }

        int repeatedFourGrams = CountRepeatedFourGrams(lowerThink);

        // Composite score in [0, +inf): combines self-doubt pivots, n-gram cycling, and think/answer bloat
        double ratioPenalty = thinkTokens > 64 && answerTokens > 0
            ? Math.Max(0.0, ((double)thinkTokens / Math.Max(8, answerTokens)) - 4.0) * 0.25
            : 0.0;
        double score = triggerCount * 1.0 + repeatedFourGrams * 0.5 + ratioPenalty;
        bool isLoop = triggerCount >= loopTriggerThreshold || repeatedFourGrams >= repeatedFourGramThreshold || score >= 4.0;

        return new ThinkingTraceAnalysis(
            HasThinkBlock: hasThink,
            ThinkText: thinkText,
            FinalAnswer: finalAnswer,
            EstimatedThinkTokens: thinkTokens,
            EstimatedAnswerTokens: answerTokens,
            TotalEstimatedTokens: totalTokens,
            LoopTriggerCount: triggerCount,
            RepeatedFourGramCount: repeatedFourGrams,
            OverthinkingScore: score,
            IsOverthinkingLoop: isLoop,
            MatchedPhrases: matched);
    }

    /// <summary>
    /// Constructs a calibrated <see cref="DpoPreferencePair"/> pairing a concise Chain-of-Draft reasoning trace
    /// (chosen) against a rambling / looping trace (rejected) while preserving the exact final answer.
    /// </summary>
    public static DpoPreferencePair CreateAntiOverthinkingPair(
        string prompt,
        string conciseThinkSteps,
        string finalAnswer,
        string ramblingThinkTrace,
        bool includeDraftSystemDirective = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
        ArgumentException.ThrowIfNullOrWhiteSpace(finalAnswer);

        string chosen = $"<think>\n{conciseThinkSteps.Trim()}\n</think>\n{finalAnswer.Trim()}";
        string rejected = $"<think>\n{ramblingThinkTrace.Trim()}\n</think>\n{finalAnswer.Trim()}";

        List<Data.ChatMessage>? promptMessages = null;
        if (includeDraftSystemDirective)
        {
            promptMessages =
            [
                new Data.ChatMessage { Role = "system", Content = ReasoningBudgetPolicy.VerifiedDraftSystemDirective },
                new Data.ChatMessage { Role = "user", Content = prompt }
            ];
        }

        return new DpoPreferencePair(prompt, chosen, rejected, promptMessages);
    }

    /// <summary>
    /// Synthesizes a controlled overthinking trace by injecting circular self-doubt loops around an initial derivation,
    /// useful for constructing deterministic DPO preference pairs when only concise traces are available.
    /// </summary>
    public static string SynthesizeOverthinkingTrace(string conciseThinkSteps, string finalAnswer, int loopCycles = 3)
    {
        var sb = new StringBuilder();
        sb.AppendLine(conciseThinkSteps.Trim());
        string[] pivots =
        [
            "Wait... let me reconsider that step carefully. Actually, let me double-check if I missed an edge case.",
            "Hold on, on second thought, am I sure about that intermediate value? Let me think again from scratch.",
            "Wait a second, actually let me re-verify the arithmetic one more time just in case.",
            "Hmm, wait... let's check again whether the boundary condition changes anything. No, wait, it still matches."
        ];
        int cycles = Math.Clamp(loopCycles, 1, 8);
        for (int i = 0; i < cycles; i++)
        {
            sb.AppendLine(pivots[i % pivots.Length]);
            sb.AppendLine($"Re-checking derivation: {conciseThinkSteps.Trim()} -> still yields {finalAnswer.Trim()}.");
        }
        return sb.ToString().Trim();
    }

    /// <summary>
    /// Applies a hard <see cref="ReasoningBudgetPolicy"/> token cap to an existing completion trace
    /// (simulating mid-think forced <c>&lt;/think&gt;</c> closure for offline ablation checks).
    /// </summary>
    public static string SimulateReasoningBudgetCap(string rawCompletion, int maxReasoningTokens)
    {
        if (maxReasoningTokens <= 0) return rawCompletion;
        ExtractThinkAndAnswer(rawCompletion, out bool hasThink, out string thinkText, out string finalAnswer);
        if (!hasThink) return rawCompletion;

        string[] words = thinkText.Split([' ', '\t', '\r', '\n'], StringSplitOptions.RemoveEmptyEntries);
        int maxWords = Math.Max(1, (int)(maxReasoningTokens / 1.3));
        if (words.Length <= maxWords) return rawCompletion;

        string truncated = string.Join(' ', words, 0, maxWords);
        return $"<think>\n{truncated}\n</think>\n\n{finalAnswer}";
    }

    /// <summary>
    /// Evaluates one or more named conditions against a baseline condition, computing exact accuracy,
    /// token reductions, loop-trigger rates, and latency.
    /// </summary>
    public static ThinkingCapBenchmarkReport EvaluateConditions(
        string baselineConditionName,
        IReadOnlyDictionary<string, IReadOnlyList<ThinkingCapObservation>> observationsByCondition)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baselineConditionName);
        ArgumentNullException.ThrowIfNull(observationsByCondition);
        if (!observationsByCondition.TryGetValue(baselineConditionName, out var baselineObs) || baselineObs.Count == 0)
            throw new ArgumentException($"Baseline condition '{baselineConditionName}' must exist and contain at least one observation.", nameof(observationsByCondition));

        var baseRaw = ComputeRawConditionStats(baselineConditionName, baselineObs);
        var metrics = new List<ThinkingCapConditionMetrics>(observationsByCondition.Count);

        foreach (var kv in observationsByCondition)
        {
            var raw = kv.Key == baselineConditionName ? baseRaw : ComputeRawConditionStats(kv.Key, kv.Value);
            double totalRedPct = baseRaw.MeanTotalTokens > 0.0
                ? ((baseRaw.MeanTotalTokens - raw.MeanTotalTokens) / baseRaw.MeanTotalTokens) * 100.0
                : 0.0;
            double thinkRedPct = baseRaw.MeanThinkTokens > 0.0
                ? ((baseRaw.MeanThinkTokens - raw.MeanThinkTokens) / baseRaw.MeanThinkTokens) * 100.0
                : 0.0;

            metrics.Add(raw with
            {
                TokenReductionVsBaselinePercent = totalRedPct,
                ThinkTokenReductionVsBaselinePercent = thinkRedPct
            });
        }

        return new ThinkingCapBenchmarkReport(baselineConditionName, metrics);
    }

    /// <summary>
    /// Writes a collection of <see cref="DpoPreferencePair"/> items to JSONL using Native AOT source-generated JSON.
    /// </summary>
    public static void WritePreferencePairsJsonl(string filePath, IReadOnlyList<DpoPreferencePair> pairs)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        ArgumentNullException.ThrowIfNull(pairs);
        string? dir = Path.GetDirectoryName(Path.GetFullPath(filePath));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        using var writer = new StreamWriter(filePath, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        for (int i = 0; i < pairs.Count; i++)
        {
            string json = JsonSerializer.Serialize(pairs[i], DpoJsonContext.Default.DpoPreferencePair);
            writer.WriteLine(json);
        }
    }

    private static ThinkingCapConditionMetrics ComputeRawConditionStats(string name, IReadOnlyList<ThinkingCapObservation> obs)
    {
        if (obs.Count == 0)
        {
            return new ThinkingCapConditionMetrics(name, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        }

        double correct = 0;
        double thinkTok = 0;
        double totalTok = 0;
        double latency = 0;
        double loops = 0;
        double triggers = 0;

        for (int i = 0; i < obs.Count; i++)
        {
            var o = obs[i];
            var analysis = AnalyzeTrace(o.RawCompletion);
            if (o.IsCorrect) correct++;
            thinkTok += o.ExactThinkTokens ?? analysis.EstimatedThinkTokens;
            totalTok += o.ExactTotalTokens ?? analysis.TotalEstimatedTokens;
            latency += o.LatencyMs;
            if (analysis.IsOverthinkingLoop) loops++;
            triggers += analysis.LoopTriggerCount;
        }

        double n = obs.Count;
        return new ThinkingCapConditionMetrics(
            ConditionName: name,
            SampleCount: obs.Count,
            AccuracyPercent: (correct / n) * 100.0,
            MeanThinkTokens: thinkTok / n,
            MeanTotalTokens: totalTok / n,
            MeanLatencyMs: latency / n,
            OverthinkingLoopRatePercent: (loops / n) * 100.0,
            MeanLoopTriggersPerSample: triggers / n,
            TokenReductionVsBaselinePercent: 0.0,
            ThinkTokenReductionVsBaselinePercent: 0.0);
    }

    private static void ExtractThinkAndAnswer(string text, out bool hasThink, out string thinkText, out string finalAnswer)
    {
        int openIdx = text.IndexOf(OpenThinkTag, StringComparison.Ordinal);
        string openTag = OpenThinkTag;
        string closeTag = CloseThinkTag;

        if (openIdx < 0)
        {
            openIdx = text.IndexOf(GemmaOpenTag, StringComparison.Ordinal);
            if (openIdx >= 0)
            {
                openTag = GemmaOpenTag;
                closeTag = GemmaCloseTag;
            }
        }

        if (openIdx < 0)
        {
            // Support prompt-opened thinking (e.g. Qwen3 chat template ending with <think>\n)
            int orphanClose = text.IndexOf(CloseThinkTag, StringComparison.Ordinal);
            string orphanTag = CloseThinkTag;
            if (orphanClose < 0)
            {
                orphanClose = text.IndexOf(GemmaCloseTag, StringComparison.Ordinal);
                orphanTag = GemmaCloseTag;
            }
            if (orphanClose >= 0)
            {
                hasThink = true;
                thinkText = text.Substring(0, orphanClose).Trim();
                finalAnswer = text.Substring(orphanClose + orphanTag.Length).Trim();
                return;
            }

            hasThink = false;
            thinkText = string.Empty;
            finalAnswer = text.Trim();
            return;
        }

        hasThink = true;
        int contentStart = openIdx + openTag.Length;
        int closeIdx = text.IndexOf(closeTag, contentStart, StringComparison.Ordinal);
        if (closeIdx < 0)
        {
            thinkText = text.Substring(contentStart).Trim();
            finalAnswer = string.Empty;
            return;
        }

        thinkText = text.Substring(contentStart, closeIdx - contentStart).Trim();
        finalAnswer = text.Substring(closeIdx + closeTag.Length).Trim();
    }

    private static int EstimateTokenCount(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return 0;
        // Standard BPE heuristic (~1.3 tokens/word, minimum char/4)
        int words = 0;
        bool inWord = false;
        for (int i = 0; i < text.Length; i++)
        {
            bool ws = char.IsWhiteSpace(text[i]);
            if (!ws && !inWord)
            {
                words++;
                inWord = true;
            }
            else if (ws)
            {
                inWord = false;
            }
        }
        return Math.Max((int)Math.Ceiling(words * 1.3), (text.Length + 3) / 4);
    }

    private static int CountOccurrences(string haystack, string needle)
    {
        if (string.IsNullOrEmpty(haystack) || string.IsNullOrEmpty(needle)) return 0;
        int count = 0;
        int idx = 0;
        while ((idx = haystack.IndexOf(needle, idx, StringComparison.Ordinal)) >= 0)
        {
            count++;
            idx += needle.Length;
        }
        return count;
    }

    private static int CountRepeatedFourGrams(string lowerText)
    {
        if (string.IsNullOrWhiteSpace(lowerText)) return 0;
        var words = lowerText.Split([' ', '\t', '\r', '\n', '.', ',', ';', ':', '!', '?', '(', ')'], StringSplitOptions.RemoveEmptyEntries);
        if (words.Length < 8) return 0;

        var seen = new HashSet<string>(StringComparer.Ordinal);
        int repeated = 0;
        for (int i = 0; i <= words.Length - 4; i++)
        {
            string gram = $"{words[i]} {words[i + 1]} {words[i + 2]} {words[i + 3]}";
            if (!seen.Add(gram))
            {
                repeated++;
            }
        }
        return repeated;
    }
}
