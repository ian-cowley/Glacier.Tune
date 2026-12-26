namespace Glacier.Tune.Config;

/// <summary>
/// Fine-tuning hyperparameters and execution arguments.
/// </summary>
public sealed class TrainingArguments
{
    public float LearningRate { get; set; } = 2e-4f;
    public int Epochs { get; set; } = 3;
    public int BatchSize { get; set; } = 1;
    public int GradientAccumulationSteps { get; set; } = 8;
    public int MaxSeqLength { get; set; } = 1024;
    public float WarmupRatio { get; set; } = 0.03f;
    public int LoggingSteps { get; set; } = 5;
    public int SaveSteps { get; set; } = 15;
    public int EvalSteps { get; set; } = 0;
    public string OutputDir { get; set; } = "./output";
    public string LrSchedulerType { get; set; } = "cosine";
    public string Device { get; set; } = "auto";
    public int? MaxSteps { get; set; } = null;
    public bool CheckpointActivations { get; set; } = false;

    // High-Throughput QLoRA & Optimizer Hyperparameters
    public float MaxGradNorm { get; set; } = 1.0f;
    public float WeightDecay { get; set; } = 0.01f;
    public float Beta1 { get; set; } = 0.9f;
    public float Beta2 { get; set; } = 0.999f;
    public float Eps { get; set; } = 1e-8f;
    public bool IsQLora { get; set; } = true;
    public int QuantBits { get; set; } = 4;

    /// <summary>
    /// <c>LoRA+</c> (arXiv:2402.12354) learning-rate multiplier for <c>AdapterB</c> relative to <c>AdapterA</c>
    /// (<c>lr_B = LoraPlusLrRatio * lr_A</c>). Default <c>1.0</c> uses standard symmetric LoRA LR; set to <c>8.0–16.0</c> for <c>LoRA+</c>.
    /// </summary>
    public float LoraPlusLrRatio { get; set; } = 1.0f;
}
