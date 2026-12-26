namespace Glacier.Tune.Config;

/// <summary>
/// Initialization method for LoRA adapter matrices <c>A</c> and <c>B</c>.
/// </summary>
public enum LoraInitMethod
{
    /// <summary>Standard Hu et al. LoRA initialization (Gaussian <c>A</c>, zero <c>B</c>).</summary>
    Standard = 0,

    /// <summary>
    /// Principal Singular Values and Singular Vectors Adaptation (<c>PiSSA</c>, arXiv:2404.02948):
    /// initializes <c>A, B</c> to the top-<c>r</c> principal components of each base matrix while
    /// preserving exact zero step-0 perturbation via frozen residual <c>W_res = W - scaling * (A_0 * B_0)^T</c>.
    /// </summary>
    Pissa = 1
}

/// <summary>
/// Configuration for Parameter-Efficient Fine-Tuning (PEFT) Low-Rank Adaptation (LoRA / PiSSA).
/// </summary>
public sealed class LoraConfig
{
    public int Rank { get; set; } = 16;
    public float Alpha { get; set; } = 32f;
    public float Dropout { get; set; } = 0.05f;
    public string[] TargetModules { get; set; } =
    [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "attn_qkv", "attn_gate", "ssm_out", "ssm_alpha", "ssm_beta",
        "shortconv.in_proj", "shortconv.out_proj"
    ];
    public string Bias { get; set; } = "none";
    public int? Seed { get; set; } = 42;

    /// <summary>Adapter initialization method (<see cref="LoraInitMethod.Standard"/> or <see cref="LoraInitMethod.Pissa"/>).</summary>
    public LoraInitMethod InitMethod { get; set; } = LoraInitMethod.Standard;

    /// <summary>Number of randomized SVD power iterations when <see cref="InitMethod"/> is <see cref="LoraInitMethod.Pissa"/>.</summary>
    public int PissaPowerIterations { get; set; } = 2;

    /// <summary>Oversampling dimension for randomized SVD when <see cref="InitMethod"/> is <see cref="LoraInitMethod.Pissa"/>.</summary>
    public int PissaOversampling { get; set; } = 8;

    public float Scaling => Rank > 0 ? Alpha / Rank : 1.0f;
}
