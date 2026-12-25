namespace Glacier.Tune.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Glacier.Tensor.Compute;
using Glacier.Tune.Diagnostics;
using Glacier.Tune.Model;

/// <summary>
/// Explicit GPU execution backend selector for <see cref="GpuLoraEngine"/>.
/// </summary>
public enum GpuLoraBackend
{
    /// <summary>Automatically selects NVIDIA CUDA if available, otherwise AMD ROCm/HIP.</summary>
    Auto = 0,
    /// <summary>Forces NVIDIA CUDA (<c>nvcuda.dll</c> / <c>libcuda.so.1</c>).</summary>
    Cuda = 1,
    /// <summary>Forces AMD ROCm/HIP (<c>amdhip64.dll</c> / <c>libamdhip64.so</c>).</summary>
    Hip = 2,
    /// <summary>Apple Silicon Metal 3/4 backend executed via <see cref="MetalLoraKernels"/>.</summary>
    Metal = 3
}

/// <summary>
/// High-performance GPU VRAM accelerator for Glacier.Tune.
/// Uploads frozen base GGUF model weights to GPU VRAM once at startup,
/// and executes batched sequence forward and backward GEMMs directly on NVIDIA CUDA or AMD ROCm/HIP devices.
/// On Apple Silicon (macOS), use <see cref="MetalLoraKernels"/> for zero-copy UMA Metal 3/4 MSL kernel execution.
/// </summary>
public sealed unsafe partial class GpuLoraEngine : IDisposable
{
    private static GpuLoraEngine? s_current;
    public static GpuLoraEngine? Current => s_current;

    private readonly NativeGpuDriver _driver;
    private readonly ModelWeights _weights;
    private readonly IntPtr _module;
    private readonly IntPtr _bwdModule;

    // Forward & ops kernel function handles (from Glacier.Inference fatbinary)
    private readonly IntPtr _fnGemmQ4KBatch;
    private readonly IntPtr _fnGemmQ6KBatch;
    private readonly IntPtr _fnGemmQ8_0Batch;
    private readonly IntPtr _fnGemmSwigluBatch;
    private readonly IntPtr _fnRmsNormBatch;
    private readonly IntPtr _fnSwiglu;
    private readonly IntPtr _fnSwigluBwd;
    private readonly IntPtr _fnVecAdd;
    private readonly IntPtr _fnRopeBatch;
    private readonly IntPtr _fnAttnTrainFwd;
    private readonly IntPtr _fnAttnBwdPreprocessD;
    private readonly IntPtr _fnAttnTrainBwdDq;
    private readonly IntPtr _fnAttnTrainBwdDkDv;

    // Extended forward, norm, LoRA, CE & transpose-backward kernel handles (from Glacier.Tune tune_bwd.cubin)
    private readonly IntPtr _fnGemmF32Batch;
    private readonly IntPtr _fnGemmQ4_0Batch;
    private readonly IntPtr _fnGemmQ4KBwd;
    private readonly IntPtr _fnGemmQ6KBwd;
    private readonly IntPtr _fnGemmQ8_0Bwd;
    private readonly IntPtr _fnGemmQ4_0Bwd;
    private readonly IntPtr _fnGemmF32Bwd;
    private readonly IntPtr _fnRmsNormBwd;
    private readonly IntPtr _fnResAddOut;
    private readonly IntPtr _fnScaleBuf;
    private readonly IntPtr _fnLoraProjLr;
    private readonly IntPtr _fnLoraAddB;
    private readonly IntPtr _fnLoraBwdDb;
    private readonly IntPtr _fnLoraBwdDlr;
    private readonly IntPtr _fnLoraBwdDa;
    private readonly IntPtr _fnLoraBwdDx;
    private readonly IntPtr _fnCeTileStats;
    private readonly IntPtr _fnCeFinalizeLoss;
    private readonly IntPtr _fnCeWriteGrad;

    // Scratch buffers in VRAM
    private IntPtr _dScratchX;
    private nuint _scratchXCap;
    private IntPtr _dScratchY;
    private nuint _scratchYCap;
    private readonly object _scratchLock = new();

    // Dedicated FFN VRAM buffers
    private IntPtr _dFfnNormX;
    private nuint _ffnNormXCap;
    private IntPtr _dFfnGate;
    private nuint _ffnGateCap;
    private IntPtr _dFfnUp;
    private nuint _ffnUpCap;
    private IntPtr _dFfnHidden;
    private nuint _ffnHiddenCap;
    private IntPtr _dFfnDownOut;
    private nuint _ffnDownOutCap;

    // Dedicated QKV VRAM buffers
    private IntPtr _dQBuf;
    private nuint _qBufCap;
    private IntPtr _dKBuf;
    private nuint _kBufCap;
    private IntPtr _dVBuf;
    private nuint _vBufCap;

    // Dedicated Attention VRAM buffers (O(H * S) FlashAttention-2 LSE + D)
    private IntPtr _dAttnOut;
    private nuint _attnOutCap;
    private IntPtr _dAttnLse;
    private nuint _attnLseCap;
    private IntPtr _dAttnD;
    private nuint _attnDCap;
    private IntPtr _dDq;
    private nuint _dqCap;
    private IntPtr _dDk;
    private nuint _dkCap;
    private IntPtr _dDv;
    private nuint _dvCap;

    // Dedicated Cross-Entropy & LoRA VRAM scratch buffers
    private IntPtr _dCeMax;
    private IntPtr _dCeArgMax;
    private IntPtr _dCeSumOther;
    private IntPtr _dCeTargetLogits;
    private IntPtr _dCeInvDenom;
    private IntPtr _dCeLosses;
    private IntPtr _dCeTargetIds;
    private int _ceTokenCap;

    private IntPtr _dLoraTemp;
    private nuint _loraTempCap;

    private sealed class LoraGpuBuffers
    {
        public IntPtr DA;
        public IntPtr DB;
        public IntPtr DGradA;
        public IntPtr DGradB;
        public nuint ABytes;
        public nuint BBytes;
    }

    private readonly Dictionary<LoraAdapter, LoraGpuBuffers> _loraBuffers = new();

    // VRAM Weight pointers for transformer layers
    private readonly IntPtr[] _dQLayers;
    private readonly IntPtr[] _dQBiasLayers;
    private readonly IntPtr[] _dKLayers;
    private readonly IntPtr[] _dKBiasLayers;
    private readonly IntPtr[] _dVLayers;
    private readonly IntPtr[] _dVBiasLayers;
    private readonly IntPtr[] _dAttnOutLayers;
    private readonly IntPtr[] _dAttnOutBiasLayers;
    private readonly IntPtr[] _dAttnGateLayers;
    private readonly IntPtr[] _dShortConvInLayers;
    private readonly IntPtr[] _dShortConvOutLayers;
    private readonly IntPtr[] _dPleInpGateLayers;
    private readonly IntPtr[] _dPleProjLayers;
    private readonly IntPtr[] _dGateLayers;
    private readonly IntPtr[] _dUpLayers;
    private readonly IntPtr[] _dDownLayers;
    private readonly IntPtr[] _dAttnNormLayers;
    private readonly IntPtr[] _dFfnNormLayers;

    // LM Head & Final RMSNorm weight in VRAM
    private IntPtr _dLmHeadWeight;
    private IntPtr _dOutNormWeight;

    private bool _disposed;

    public bool IsHip => _driver.IsHip;
    public string DeviceName => _driver.DeviceName;
    public string ArchString => _driver.ArchString;
    public int WarpSize => _driver.WarpSize;
    public GpuTarget BackendTarget => _driver.IsHip ? GpuTarget.Amd : GpuTarget.Nvidia;
    public GpuContext Gpu => _driver.CudaContext ?? throw new InvalidOperationException("Current GpuLoraEngine is executing on AMD HIP, not NVIDIA CUDA.");
    internal NativeGpuDriver Driver => _driver;
    public IntPtr LmHeadWeight => _dLmHeadWeight;
    public IntPtr OutNormWeight => _dOutNormWeight;

    public (ulong FreeBytes, ulong TotalBytes) GetMemoryInfo()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _driver.GetMemoryInfo();
    }

    public bool SupportsAttention(int seqLen, int headDim) =>
        seqLen > 0 && headDim is > 0 and <= 1024;

    public GpuLoraEngine(ModelWeights weights, int deviceOrdinal = 0)
        : this(weights, GpuLoraBackend.Auto, deviceOrdinal)
    {
    }

    public GpuLoraEngine(ModelWeights weights, GpuLoraBackend backend, int deviceOrdinal = 0)
    {
        _weights = weights;
        int blockCount = weights.BlockCount;
        _dQLayers = new IntPtr[blockCount];
        _dQBiasLayers = new IntPtr[blockCount];
        _dKLayers = new IntPtr[blockCount];
        _dKBiasLayers = new IntPtr[blockCount];
        _dVLayers = new IntPtr[blockCount];
        _dVBiasLayers = new IntPtr[blockCount];
        _dAttnOutLayers = new IntPtr[blockCount];
        _dAttnOutBiasLayers = new IntPtr[blockCount];
        _dAttnGateLayers = new IntPtr[blockCount];
        _dShortConvInLayers = new IntPtr[blockCount];
        _dShortConvOutLayers = new IntPtr[blockCount];
        _dPleInpGateLayers = new IntPtr[blockCount];
        _dPleProjLayers = new IntPtr[blockCount];
        _dGateLayers = new IntPtr[blockCount];
        _dUpLayers = new IntPtr[blockCount];
        _dDownLayers = new IntPtr[blockCount];
        _dAttnNormLayers = new IntPtr[blockCount];
        _dFfnNormLayers = new IntPtr[blockCount];

        _driver = backend switch
        {
            GpuLoraBackend.Cuda => NativeGpuDriver.CreateCuda(deviceOrdinal),
            GpuLoraBackend.Hip => NativeGpuDriver.CreateHip(deviceOrdinal),
            GpuLoraBackend.Metal => throw new NotSupportedException(
                "Apple Metal execution is provided directly by MetalLoraKernels using Glacier.Gpu.Drivers.MetalDriver.NativeRuntime. " +
                "Full GpuLoraEngine model-resident Metal execution requires a published Glacier.Inference MetalGpuDriver."),
            GpuLoraBackend.Auto => NativeGpuDriver.IsCudaSupported
                ? NativeGpuDriver.CreateCuda(deviceOrdinal)
                : (NativeGpuDriver.IsHipSupported
                    ? NativeGpuDriver.CreateHip(deviceOrdinal)
                    : throw new PlatformNotSupportedException("Neither NVIDIA CUDA nor AMD ROCm/HIP GPU driver is available.")),
            _ => throw new ArgumentOutOfRangeException(nameof(backend), backend, "Unknown GPU backend.")
        };

        try
        {
            // 1. Load primary forward/ops GPU module (CUDA cubin or AMD HIP hsaco)
            byte[] fwdBinary = _driver.IsHip
                ? KernelCompiler.GetHipKernels(_driver.ArchString)
                : KernelCompiler.GetOrCompileKernels(_driver.ArchString);
            _driver.Check(_driver.ModuleLoadData(out _module, fwdBinary), $"ModuleLoadData({_driver.ArchString})");

            // 2. Load Glacier.Tune backward/extended GEMM module (tune_bwd.cubin or tune_bwd.hsaco)
            byte[] bwdBinary = LoadTuneBackwardModule(_driver.IsHip);
            _driver.Check(_driver.ModuleLoadData(out _bwdModule, bwdBinary), $"ModuleLoadData(tune_bwd:{_driver.ArchString})");

            // 3. Retrieve kernel function handles
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ4KBatch, _module, "gemm_q4_k_batch"), "ModuleGetFunction(gemm_q4_k_batch)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ6KBatch, _module, "gemm_q6_k_batch"), "ModuleGetFunction(gemm_q6_k_batch)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ8_0Batch, _module, "gemm_q8_0_batch"), "ModuleGetFunction(gemm_q8_0_batch)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmSwigluBatch, _module, "gemm_q4_k_swiglu_batch"), "ModuleGetFunction(gemm_q4_k_swiglu_batch)");
            _driver.Check(_driver.ModuleGetFunction(out _fnRmsNormBatch, _module, "rms_norm_batch"), "ModuleGetFunction(rms_norm_batch)");
            _driver.Check(_driver.ModuleGetFunction(out _fnSwiglu, _module, "swiglu_kernel"), "ModuleGetFunction(swiglu_kernel)");
            _driver.Check(_driver.ModuleGetFunction(out _fnSwigluBwd, _module, "swiglu_bwd_kernel"), "ModuleGetFunction(swiglu_bwd_kernel)");
            _driver.Check(_driver.ModuleGetFunction(out _fnVecAdd, _module, "vec_add_kernel"), "ModuleGetFunction(vec_add_kernel)");
            _driver.Check(_driver.ModuleGetFunction(out _fnRopeBatch, _module, "rope_batch"), "ModuleGetFunction(rope_batch)");

            _driver.Check(_driver.ModuleGetFunction(out _fnAttnTrainFwd, _bwdModule, "tune_attn_causal_gqa_fwd"), "ModuleGetFunction(tune_attn_causal_gqa_fwd)");
            _driver.Check(_driver.ModuleGetFunction(out _fnAttnBwdPreprocessD, _bwdModule, "tune_attn_bwd_preprocess_d"), "ModuleGetFunction(tune_attn_bwd_preprocess_d)");
            _driver.Check(_driver.ModuleGetFunction(out _fnAttnTrainBwdDq, _bwdModule, "tune_attn_causal_gqa_bwd_dq"), "ModuleGetFunction(tune_attn_causal_gqa_bwd_dq)");
            _driver.Check(_driver.ModuleGetFunction(out _fnAttnTrainBwdDkDv, _bwdModule, "tune_attn_causal_gqa_bwd_dk_dv"), "ModuleGetFunction(tune_attn_causal_gqa_bwd_dk_dv)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmF32Batch, _bwdModule, "gemm_f32_batch"), "ModuleGetFunction(gemm_f32_batch)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ4_0Batch, _bwdModule, "gemm_q4_0_batch"), "ModuleGetFunction(gemm_q4_0_batch)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ4KBwd, _bwdModule, "gemm_q4_k_bwd"), "ModuleGetFunction(gemm_q4_k_bwd)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ6KBwd, _bwdModule, "gemm_q6_k_bwd"), "ModuleGetFunction(gemm_q6_k_bwd)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ8_0Bwd, _bwdModule, "gemm_q8_0_bwd"), "ModuleGetFunction(gemm_q8_0_bwd)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmQ4_0Bwd, _bwdModule, "gemm_q4_0_bwd"), "ModuleGetFunction(gemm_q4_0_bwd)");
            _driver.Check(_driver.ModuleGetFunction(out _fnGemmF32Bwd, _bwdModule, "gemm_f32_bwd"), "ModuleGetFunction(gemm_f32_bwd)");
            _driver.Check(_driver.ModuleGetFunction(out _fnRmsNormBwd, _bwdModule, "tune_rmsnorm_bwd"), "ModuleGetFunction(tune_rmsnorm_bwd)");
            _driver.Check(_driver.ModuleGetFunction(out _fnResAddOut, _bwdModule, "tune_res_add_out"), "ModuleGetFunction(tune_res_add_out)");
            _driver.Check(_driver.ModuleGetFunction(out _fnScaleBuf, _bwdModule, "tune_scale_buf"), "ModuleGetFunction(tune_scale_buf)");
            _driver.Check(_driver.ModuleGetFunction(out _fnLoraProjLr, _bwdModule, "tune_lora_proj_lr"), "ModuleGetFunction(tune_lora_proj_lr)");
            _driver.Check(_driver.ModuleGetFunction(out _fnLoraAddB, _bwdModule, "tune_lora_add_b"), "ModuleGetFunction(tune_lora_add_b)");
            _driver.Check(_driver.ModuleGetFunction(out _fnLoraBwdDb, _bwdModule, "tune_lora_bwd_db"), "ModuleGetFunction(tune_lora_bwd_db)");
            _driver.Check(_driver.ModuleGetFunction(out _fnLoraBwdDlr, _bwdModule, "tune_lora_bwd_dlr"), "ModuleGetFunction(tune_lora_bwd_dlr)");
            _driver.Check(_driver.ModuleGetFunction(out _fnLoraBwdDa, _bwdModule, "tune_lora_bwd_da"), "ModuleGetFunction(tune_lora_bwd_da)");
            _driver.Check(_driver.ModuleGetFunction(out _fnLoraBwdDx, _bwdModule, "tune_lora_bwd_dx"), "ModuleGetFunction(tune_lora_bwd_dx)");
            _driver.Check(_driver.ModuleGetFunction(out _fnCeTileStats, _bwdModule, "tune_ce_tile_stats"), "ModuleGetFunction(tune_ce_tile_stats)");
            _driver.Check(_driver.ModuleGetFunction(out _fnCeFinalizeLoss, _bwdModule, "tune_ce_finalize_loss"), "ModuleGetFunction(tune_ce_finalize_loss)");
            _driver.Check(_driver.ModuleGetFunction(out _fnCeWriteGrad, _bwdModule, "tune_ce_write_grad"), "ModuleGetFunction(tune_ce_write_grad)");

            int initSeq = Math.Min(512, Math.Max(16, weights.ContextLength));
            _scratchXCap = (nuint)((long)initSeq * Math.Max(weights.EmbeddingLength, weights.FeedForwardLength) * sizeof(float));
            _scratchYCap = _scratchXCap;
            _dScratchX = _driver.AllocateDevice(_scratchXCap);
            _dScratchY = _driver.AllocateDevice(_scratchYCap);

            _ffnNormXCap = (nuint)((long)initSeq * weights.EmbeddingLength * sizeof(float));
            _dFfnNormX = _driver.AllocateDevice(_ffnNormXCap);

            _ffnGateCap = (nuint)((long)initSeq * weights.FeedForwardLength * sizeof(float));
            _dFfnGate = _driver.AllocateDevice(_ffnGateCap);

            _ffnUpCap = _ffnGateCap;
            _dFfnUp = _driver.AllocateDevice(_ffnUpCap);

            _ffnHiddenCap = _ffnGateCap;
            _dFfnHidden = _driver.AllocateDevice(_ffnHiddenCap);

            _ffnDownOutCap = _ffnNormXCap;
            _dFfnDownOut = _driver.AllocateDevice(_ffnDownOutCap);

            int maxQDim = weights.HeadCount * weights.HeadDim;
            int maxKvDim = weights.HeadCountKv * weights.HeadDim;
            for (int l = 0; l < blockCount; l++)
            {
                var lw = weights.Layers[l];
                if (lw == null) continue;
                int lHeadDim = lw.HeadDim > 0 ? lw.HeadDim : weights.HeadDim;
                int lHeadsKv = lw.HeadsKv > 0 ? lw.HeadsKv : weights.HeadCountKv;
                int lQDim = weights.HeadCount * lHeadDim;
                int lKvDim = lHeadsKv * lHeadDim;
                if (lQDim > maxQDim) maxQDim = lQDim;
                if (lKvDim > maxKvDim) maxKvDim = lKvDim;
            }
            _qBufCap = (nuint)((long)initSeq * maxQDim * sizeof(float));
            _dQBuf = _driver.AllocateDevice(_qBufCap);

            _kBufCap = (nuint)((long)initSeq * maxKvDim * sizeof(float));
            _dKBuf = _driver.AllocateDevice(_kBufCap);

            _vBufCap = _kBufCap;
            _dVBuf = _driver.AllocateDevice(_vBufCap);

            _attnOutCap = _qBufCap;
            _dAttnOut = _driver.AllocateDevice(_attnOutCap);
            _dqCap = _qBufCap;
            _dDq = _driver.AllocateDevice(_dqCap);
            _dkCap = _kBufCap;
            _dDk = _driver.AllocateDevice(_dkCap);
            _dvCap = _kBufCap;
            _dDv = _driver.AllocateDevice(_dvCap);

            _attnLseCap = (nuint)((long)weights.HeadCount * initSeq * sizeof(float));
            _attnDCap = _attnLseCap;
            _dAttnLse = _driver.AllocateDevice(_attnLseCap);
            _dAttnD = _driver.AllocateDevice(_attnDCap);

            _loraTempCap = (nuint)((long)initSeq * 128 * sizeof(float));
            _dLoraTemp = _driver.AllocateDevice(_loraTempCap);

            EnsureCeCapacity(initSeq);

            UploadBaseWeights();
            s_current = this;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private static byte[] LoadTuneBackwardModule(bool isHip)
    {
        string fileName = isHip ? "tune_bwd.hsaco" : "tune_bwd.cubin";
        string resourceName = $"Glacier.Tune.Gpu.Kernels.{fileName}";
        var asm = typeof(GpuLoraEngine).Assembly;
        using var stream = asm.GetManifestResourceStream(resourceName);
        if (stream != null)
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            return ms.ToArray();
        }

        string localPath = Path.Combine(AppContext.BaseDirectory, "Gpu", "Kernels", fileName);
        if (File.Exists(localPath))
        {
            return File.ReadAllBytes(localPath);
        }

        throw new FileNotFoundException($"Embedded GPU training module '{resourceName}' not found.");
    }

    private void UploadBaseWeights()
    {
        int dim = _weights.EmbeddingLength;
        int ffnDim = _weights.FeedForwardLength;
        int nHeads = _weights.HeadCount;
        int nHeadsKv = _weights.HeadCountKv;
        int headDim = _weights.HeadDim;
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;

        double modelGb = (double)new FileInfo(_weights.Gguf.FilePath).Length / (1024 * 1024 * 1024);
        string backendLabel = _driver.IsHip ? "HIP" : "CUDA";
        GlacierDiagnostics.LogInformation($"  [GPU VRAM:{backendLabel}] Uploading {modelGb:F2} GB frozen base model weights into {_driver.DeviceName} ({_driver.ArchString}, warp={_driver.WarpSize}) VRAM...");
        var sw = Stopwatch.StartNew();

        for (int l = 0; l < _weights.BlockCount; l++)
        {
            var lw = _weights.Layers[l];

            if (lw.IsShortConv)
            {
                if (lw.ShortConvInProjWeight != null)
                {
                    nuint scInBytes = (nuint)GgufTypes.GetRowBytes(lw.ShortConvInProjType, dim) * (nuint)(3 * dim);
                    _dShortConvInLayers[l] = _driver.AllocateDevice(scInBytes);
                    _driver.CopyToDevice(_dShortConvInLayers[l], (IntPtr)lw.ShortConvInProjWeight, scInBytes);
                }

                if (lw.ShortConvOutProjWeight != null)
                {
                    nuint scOutBytes = (nuint)GgufTypes.GetRowBytes(lw.ShortConvOutProjType, dim) * (nuint)dim;
                    _dShortConvOutLayers[l] = _driver.AllocateDevice(scOutBytes);
                    _driver.CopyToDevice(_dShortConvOutLayers[l], (IntPtr)lw.ShortConvOutProjWeight, scOutBytes);
                }
            }
            else
            {
                int lHeadDim = lw.HeadDim > 0 ? lw.HeadDim : headDim;
                int lHeadsKv = lw.HeadsKv > 0 ? lw.HeadsKv : nHeadsKv;
                int lQDim = nHeads * lHeadDim;
                int lKvDim = lHeadsKv * lHeadDim;

                nuint qBytes = (nuint)GgufTypes.GetRowBytes(lw.QType, dim) * (nuint)lQDim;
                _dQLayers[l] = _driver.AllocateDevice(qBytes);
                _driver.CopyToDevice(_dQLayers[l], (IntPtr)lw.QWeight, qBytes);

                if (lw.QBias != null)
                {
                    nuint qBiasBytes = (nuint)(lQDim * sizeof(float));
                    _dQBiasLayers[l] = _driver.AllocateDevice(qBiasBytes);
                    _driver.CopyToDevice(_dQBiasLayers[l], (IntPtr)lw.QBias, qBiasBytes);
                }

                if (lw.KWeight != null && lKvDim > 0)
                {
                    nuint kBytes = (nuint)GgufTypes.GetRowBytes(lw.KType, dim) * (nuint)lKvDim;
                    _dKLayers[l] = _driver.AllocateDevice(kBytes);
                    _driver.CopyToDevice(_dKLayers[l], (IntPtr)lw.KWeight, kBytes);

                    if (lw.KBias != null)
                    {
                        nuint kBiasBytes = (nuint)(lKvDim * sizeof(float));
                        _dKBiasLayers[l] = _driver.AllocateDevice(kBiasBytes);
                        _driver.CopyToDevice(_dKBiasLayers[l], (IntPtr)lw.KBias, kBiasBytes);
                    }
                }

                if (lw.VWeight != null && lKvDim > 0)
                {
                    nuint vBytes = (nuint)GgufTypes.GetRowBytes(lw.VType, dim) * (nuint)lKvDim;
                    _dVLayers[l] = _driver.AllocateDevice(vBytes);
                    _driver.CopyToDevice(_dVLayers[l], (IntPtr)lw.VWeight, vBytes);

                    if (lw.VBias != null)
                    {
                        nuint vBiasBytes = (nuint)(lKvDim * sizeof(float));
                        _dVBiasLayers[l] = _driver.AllocateDevice(vBiasBytes);
                        _driver.CopyToDevice(_dVBiasLayers[l], (IntPtr)lw.VBias, vBiasBytes);
                    }
                }

                if (_weights.HasDirectPle && _weights.EmbeddingLengthPerLayerInput > 0 &&
                    lw.PleInpGateWeight != null && lw.PleProjWeight != null)
                {
                    int pleDim = _weights.EmbeddingLengthPerLayerInput;
                    nuint pleGateBytes = (nuint)GgufTypes.GetRowBytes(lw.PleInpGateType, dim) * (nuint)pleDim;
                    _dPleInpGateLayers[l] = _driver.AllocateDevice(pleGateBytes);
                    _driver.CopyToDevice(_dPleInpGateLayers[l], (IntPtr)lw.PleInpGateWeight, pleGateBytes);

                    nuint pleProjBytes = (nuint)GgufTypes.GetRowBytes(lw.PleProjType, pleDim) * (nuint)dim;
                    _dPleProjLayers[l] = _driver.AllocateDevice(pleProjBytes);
                    _driver.CopyToDevice(_dPleProjLayers[l], (IntPtr)lw.PleProjWeight, pleProjBytes);
                }

                if (lw.AttnGateWeight != null && !lw.IsGdn)
                {
                    int gateRows = lw.AttnGateOutDim > 0 ? lw.AttnGateOutDim : nHeads;
                    nuint attnGateBytes = (nuint)GgufTypes.GetRowBytes(lw.AttnGateType, dim) * (nuint)gateRows;
                    _dAttnGateLayers[l] = _driver.AllocateDevice(attnGateBytes);
                    _driver.CopyToDevice(_dAttnGateLayers[l], (IntPtr)lw.AttnGateWeight, attnGateBytes);
                }

                nuint attnOutBytes = (nuint)GgufTypes.GetRowBytes(lw.AttnOutType, lQDim) * (nuint)dim;
                _dAttnOutLayers[l] = _driver.AllocateDevice(attnOutBytes);
                _driver.CopyToDevice(_dAttnOutLayers[l], (IntPtr)lw.AttnOutWeight, attnOutBytes);

                if (lw.AttnOutBias != null)
                {
                    nuint attnOutBiasBytes = (nuint)(dim * sizeof(float));
                    _dAttnOutBiasLayers[l] = _driver.AllocateDevice(attnOutBiasBytes);
                    _driver.CopyToDevice(_dAttnOutBiasLayers[l], (IntPtr)lw.AttnOutBias, attnOutBiasBytes);
                }
            }

            nuint gateBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnGateType, dim) * (nuint)ffnDim;
            _dGateLayers[l] = _driver.AllocateDevice(gateBytes);
            _driver.CopyToDevice(_dGateLayers[l], (IntPtr)lw.FfnGateWeight, gateBytes);

            nuint upBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnUpType, dim) * (nuint)ffnDim;
            _dUpLayers[l] = _driver.AllocateDevice(upBytes);
            _driver.CopyToDevice(_dUpLayers[l], (IntPtr)lw.FfnUpWeight, upBytes);

            nuint downBytes = (nuint)GgufTypes.GetRowBytes(lw.FfnDownType, ffnDim) * (nuint)dim;
            _dDownLayers[l] = _driver.AllocateDevice(downBytes);
            _driver.CopyToDevice(_dDownLayers[l], (IntPtr)lw.FfnDownWeight, downBytes);

            if (lw.AttnNormWeight != null)
            {
                nuint normBytes = (nuint)(dim * sizeof(float));
                _dAttnNormLayers[l] = _driver.AllocateDevice(normBytes);
                _driver.CopyToDevice(_dAttnNormLayers[l], (IntPtr)lw.AttnNormWeight, normBytes);
            }

            if (lw.FfnNormWeight != null)
            {
                nuint normBytes = (nuint)(dim * sizeof(float));
                _dFfnNormLayers[l] = _driver.AllocateDevice(normBytes);
                _driver.CopyToDevice(_dFfnNormLayers[l], (IntPtr)lw.FfnNormWeight, normBytes);
            }
        }

        if (_weights.OutNormWeight != null)
        {
            nuint outNormBytes = (nuint)(dim * sizeof(float));
            _dOutNormWeight = _driver.AllocateDevice(outNormBytes);
            _driver.CopyToDevice(_dOutNormWeight, (IntPtr)_weights.OutNormWeight, outNormBytes);
        }

        nuint outBytes = (nuint)GgufTypes.GetRowBytes(_weights.OutType, dim) * (nuint)_weights.VocabSize;
        _dLmHeadWeight = _driver.AllocateDevice(outBytes);
        _driver.CopyToDevice(_dLmHeadWeight, (IntPtr)_weights.OutWeight, outBytes);

        sw.Stop();
        GlacierDiagnostics.LogInformation($"  [GPU VRAM:{backendLabel}] Model resident in GPU VRAM ({sw.Elapsed.TotalSeconds:F2}s, 100% Zero-Copy PCIe base weights)!");
    }

    public IntPtr GetQ(int layer) => _dQLayers[layer];
    public IntPtr GetQBias(int layer) => _dQBiasLayers[layer];
    public IntPtr GetK(int layer) => _dKLayers[layer];
    public IntPtr GetKBias(int layer) => _dKBiasLayers[layer];
    public IntPtr GetV(int layer) => _dVLayers[layer];
    public IntPtr GetVBias(int layer) => _dVBiasLayers[layer];
    public IntPtr GetAttnOut(int layer) => _dAttnOutLayers[layer];
    public IntPtr GetAttnOutBias(int layer) => _dAttnOutBiasLayers[layer];
    public IntPtr GetAttnGate(int layer) => _dAttnGateLayers[layer];
    public IntPtr GetShortConvIn(int layer) => _dShortConvInLayers[layer];
    public IntPtr GetShortConvOut(int layer) => _dShortConvOutLayers[layer];
    public IntPtr GetPleInpGate(int layer) => _dPleInpGateLayers[layer];
    public IntPtr GetPleProj(int layer) => _dPleProjLayers[layer];
    public IntPtr GetGate(int layer) => _dGateLayers[layer];
    public IntPtr GetUp(int layer) => _dUpLayers[layer];
    public IntPtr GetDown(int layer) => _dDownLayers[layer];
    public IntPtr GetAttnNorm(int layer) => _dAttnNormLayers[layer];
    public IntPtr GetFfnNorm(int layer) => _dFfnNormLayers[layer];

    public void Dispose()
    {
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            _disposed = true;

            if (s_current == this) s_current = null;

            if (_driver == null) return;

            if (_driver.Handle != IntPtr.Zero)
            {
                _driver.MakeCurrent();
            }

            foreach (var kv in _loraBuffers)
            {
                _driver.FreeDevice(kv.Value.DA);
                _driver.FreeDevice(kv.Value.DB);
                _driver.FreeDevice(kv.Value.DGradA);
                _driver.FreeDevice(kv.Value.DGradB);
            }
            _loraBuffers.Clear();

            for (int l = 0; l < _dQLayers.Length; l++)
            {
                _driver.FreeDevice(_dQLayers[l]);
                _driver.FreeDevice(_dQBiasLayers[l]);
                _driver.FreeDevice(_dKLayers[l]);
                _driver.FreeDevice(_dKBiasLayers[l]);
                _driver.FreeDevice(_dVLayers[l]);
                _driver.FreeDevice(_dVBiasLayers[l]);
                _driver.FreeDevice(_dAttnOutLayers[l]);
                _driver.FreeDevice(_dAttnOutBiasLayers[l]);
                _driver.FreeDevice(_dAttnGateLayers[l]);
                _driver.FreeDevice(_dShortConvInLayers[l]);
                _driver.FreeDevice(_dShortConvOutLayers[l]);
                _driver.FreeDevice(_dPleInpGateLayers[l]);
                _driver.FreeDevice(_dPleProjLayers[l]);
                _driver.FreeDevice(_dGateLayers[l]);
                _driver.FreeDevice(_dUpLayers[l]);
                _driver.FreeDevice(_dDownLayers[l]);
                _driver.FreeDevice(_dAttnNormLayers[l]);
                _driver.FreeDevice(_dFfnNormLayers[l]);
            }

            _driver.FreeDevice(_dOutNormWeight);
            _driver.FreeDevice(_dLmHeadWeight);
            _driver.FreeDevice(_dScratchX);
            _driver.FreeDevice(_dScratchY);
            _driver.FreeDevice(_dFfnNormX);
            _driver.FreeDevice(_dFfnGate);
            _driver.FreeDevice(_dFfnUp);
            _driver.FreeDevice(_dFfnHidden);
            _driver.FreeDevice(_dFfnDownOut);
            _driver.FreeDevice(_dQBuf);
            _driver.FreeDevice(_dKBuf);
            _driver.FreeDevice(_dVBuf);
            _driver.FreeDevice(_dAttnOut);
        _driver.FreeDevice(_dAttnLse);
        _driver.FreeDevice(_dAttnD);
        _driver.FreeDevice(_dDq);
        _driver.FreeDevice(_dDk);
        _driver.FreeDevice(_dDv);
        _driver.FreeDevice(_dLoraTemp);
        _driver.FreeDevice(_dCeMax);
        _driver.FreeDevice(_dCeArgMax);
        _driver.FreeDevice(_dCeSumOther);
        _driver.FreeDevice(_dCeTargetLogits);
        _driver.FreeDevice(_dCeInvDenom);
        _driver.FreeDevice(_dCeLosses);
        _driver.FreeDevice(_dCeTargetIds);

        if (_driver.Handle != IntPtr.Zero)
        {
            _driver.MakeCurrent();
            if (_bwdModule != IntPtr.Zero) _driver.ModuleUnload(_bwdModule);
            if (_module != IntPtr.Zero) _driver.ModuleUnload(_module);
        }

            _driver.Dispose();
        }
    }
}
