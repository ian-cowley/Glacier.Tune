using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Tokenizer;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tune.Config;
using Glacier.Tune.Diagnostics;
using Glacier.Tune.Kernels;

namespace Glacier.Tune.Model;

/// <summary>
/// Full-scale Causal Transformer Language Model with PEFT LoRA adapters.
/// Supports full-sequence forward pass, activation checkpointing, fused large-vocabulary cross-entropy loss,
/// and exact reverse-mode backpropagation through both frozen quantized base projections and LoRA adapters.
/// </summary>
public sealed unsafe class GgufLoraModel : IDisposable
{
    private readonly GgufFile _gguf;
    private readonly ModelWeights _weights;
    private readonly BpeTokenizer _tokenizer;
    private readonly LoraConfig _config;
    private readonly GpuTarget _target;
    private readonly Glacier.Tune.Gpu.GpuLoraEngine? _gpuEngine;
    private readonly List<TransformerBlock> _blocks = [];
    private readonly List<GdnBlock> _gdnBlocks = [];
    private readonly List<Lfm3ShortConvBlock> _shortConvBlocks = [];
    private readonly List<Gemma4DenseBlock> _gemma4Blocks = [];
    private readonly List<ITuneBlock> _layerBlocks = [];
    private readonly List<Tensor<float>> _trainableParameters = [];
    private bool _disposed;

    public GgufFile Gguf => _gguf;
    public ModelWeights Weights => _weights;
    public BpeTokenizer Tokenizer => _tokenizer;
    public LoraConfig Config => _config;
    public GpuTarget Target => _target;
    public IReadOnlyList<TransformerBlock> Blocks => _blocks;
    public IReadOnlyList<GdnBlock> GdnBlocks => _gdnBlocks;
    public IReadOnlyList<Lfm3ShortConvBlock> ShortConvBlocks => _shortConvBlocks;
    public IReadOnlyList<Gemma4DenseBlock> Gemma4Blocks => _gemma4Blocks;
    public IReadOnlyList<Tensor<float>> TrainableParameters => _trainableParameters;
    public bool IsHybrid => _gdnBlocks.Count > 0 || _shortConvBlocks.Count > 0;
    public bool IsGpuAccelerated => _gpuEngine != null;

    public int LayerCount => _weights.BlockCount;
    public int HiddenDim => _weights.EmbeddingLength;
    public int FfnDim => _weights.FeedForwardLength;
    public int VocabSize => _weights.VocabSize;

    private GgufLoraModel(GgufFile gguf, ModelWeights weights, BpeTokenizer tokenizer, LoraConfig config, GpuTarget target = GpuTarget.Auto)
    {
        _gguf = gguf;
        _weights = weights;
        _tokenizer = tokenizer;
        _config = config;

        if (target is GpuTarget.Direct3D12 or GpuTarget.Vulkan or GpuTarget.DualGpu)
        {
            throw new NotSupportedException(
                $"GPU backend '{target}' is not supported by Glacier.Tune. GpuLoraEngine supports NVIDIA CUDA, AMD ROCm/HIP, Apple Metal, or CPU execution only.");
        }

        if (target is GpuTarget.Nvidia or GpuTarget.NvidiaTensorCore)
        {
            if (!SupportsGpuEngine(weights, out string unsupportedReason))
            {
                throw new NotSupportedException(
                    $"Explicit GPU target '{target}' does not support this model architecture ({unsupportedReason}). Use device=\"auto\" or \"cpu\" for CPU execution.");
            }

            if (!NativeGpuDriver.IsCudaSupported)
            {
                throw new PlatformNotSupportedException(
                    $"Explicit GPU target '{target}' was requested, but no CUDA-capable NVIDIA GPU or driver is available.");
            }

            _target = target;
            _gpuEngine = new Glacier.Tune.Gpu.GpuLoraEngine(weights, Glacier.Tune.Gpu.GpuLoraBackend.Cuda);
        }
        else if (target == GpuTarget.Amd)
        {
            if (!SupportsGpuEngine(weights, out string unsupportedReason))
            {
                throw new NotSupportedException(
                    $"Explicit GPU target '{target}' does not support this model architecture ({unsupportedReason}). Use device=\"auto\" or \"cpu\" for CPU execution.");
            }

            if (!NativeGpuDriver.IsHipSupported)
            {
                throw new PlatformNotSupportedException(
                    $"Explicit GPU target '{target}' was requested, but no ROCm/HIP-capable AMD GPU or driver is available.");
            }

            _target = GpuTarget.Amd;
            _gpuEngine = new Glacier.Tune.Gpu.GpuLoraEngine(weights, Glacier.Tune.Gpu.GpuLoraBackend.Hip);
        }
        else if (target == GpuTarget.Metal)
        {
            if (!SupportsGpuEngine(weights, out string unsupportedReason))
            {
                throw new NotSupportedException(
                    $"Explicit GPU target '{target}' does not support this model architecture ({unsupportedReason}). Use device=\"auto\" or \"cpu\" for CPU execution.");
            }

            if (!Glacier.Tune.Gpu.GpuLoraEngine.IsMetalSupported)
            {
                throw new PlatformNotSupportedException(
                    $"Explicit GPU target '{target}' was requested, but Apple Silicon Metal is not available on this host.");
            }

            _target = GpuTarget.Metal;
            _gpuEngine = new Glacier.Tune.Gpu.GpuLoraEngine(weights, Glacier.Tune.Gpu.GpuLoraBackend.Metal);
        }
        else if (target == GpuTarget.Auto)
        {
            if (SupportsGpuEngine(weights, out string autoUnsupportedReason))
            {
                if (NativeGpuDriver.IsCudaSupported)
                {
                    try
                    {
                        _gpuEngine = new Glacier.Tune.Gpu.GpuLoraEngine(weights, Glacier.Tune.Gpu.GpuLoraBackend.Cuda);
                        _target = GpuTarget.Nvidia;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogWarning($"[GPU WARNING] Failed to initialize NVIDIA CUDA VRAM engine ({ex.Message}). Checking AMD ROCm/HIP, Apple Metal, or CPU fallback.", ex);
                        _gpuEngine = null;
                        _target = GpuTarget.Cpu;
                    }
                }

                if (_gpuEngine == null && NativeGpuDriver.IsHipSupported)
                {
                    try
                    {
                        _gpuEngine = new Glacier.Tune.Gpu.GpuLoraEngine(weights, Glacier.Tune.Gpu.GpuLoraBackend.Hip);
                        _target = GpuTarget.Amd;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogWarning($"[GPU WARNING] Failed to initialize AMD ROCm/HIP VRAM engine ({ex.Message}). Checking Apple Metal or CPU fallback.", ex);
                        _gpuEngine = null;
                        _target = GpuTarget.Cpu;
                    }
                }

                if (_gpuEngine == null && Glacier.Tune.Gpu.GpuLoraEngine.IsMetalSupported)
                {
                    try
                    {
                        _gpuEngine = new Glacier.Tune.Gpu.GpuLoraEngine(weights, Glacier.Tune.Gpu.GpuLoraBackend.Metal);
                        _target = GpuTarget.Metal;
                    }
                    catch (Exception ex)
                    {
                        GlacierDiagnostics.LogWarning($"[GPU WARNING] Failed to initialize Apple Silicon Metal UMA engine ({ex.Message}). Falling back to CPU memory-mapped base execution.", ex);
                        _gpuEngine = null;
                        _target = GpuTarget.Cpu;
                    }
                }

                if (_gpuEngine == null)
                {
                    _target = GpuTarget.Cpu;
                }
            }
            else
            {
                GlacierDiagnostics.LogInformation($"[INFO] Architecture uses unsupported GPU features ({autoUnsupportedReason}); executing in pure-C# CPU mode.");
                _target = GpuTarget.Cpu;
            }
        }
        else
        {
            _target = GpuTarget.Cpu;
        }

        try
        {
            InitializeBlocks();
            if (_gpuEngine != null)
            {
                for (int l = 0; l < _layerBlocks.Count; l++)
                {
                    _layerBlocks[l].ConnectGpuWeights(_gpuEngine);
                }
            }
        }
        catch
        {
            _gpuEngine?.Dispose();
            _gpuEngine = null;
            foreach (var b in _layerBlocks) b.Dispose();
            _layerBlocks.Clear();
            _blocks.Clear();
            _gdnBlocks.Clear();
            _shortConvBlocks.Clear();
            _gemma4Blocks.Clear();
            _trainableParameters.Clear();
            throw;
        }
    }

    private static bool SupportsGpuEngine(ModelWeights weights, out string unsupportedReason)
    {
        var reasons = new List<string>();
        bool isGemma4Dense = weights.ArchitectureFamily == UniversalArchitecture.Gemma4 && !weights.IsMoe;

        if (weights.IsHybridSsm) reasons.Add("hybrid-SSM");
        if (weights.IsMoe) reasons.Add("MoE");
        if (weights.IsMla) reasons.Add("MLA");
        if (weights.IsDsa) reasons.Add("DSA");
        if (!isGemma4Dense && weights.RopeDimensionCount > 0 && weights.HeadDim > 0 && weights.RopeDimensionCount < weights.HeadDim)
        {
            reasons.Add("partial-RoPE");
        }

        for (int l = 0; l < weights.BlockCount; l++)
        {
            var lw = weights.Layers[l];
            if (lw == null)
            {
                reasons.Add($"missing-layer-{l}");
                break;
            }
            if (lw.IsGdn) reasons.Add("GDN");
            if (lw.HasQGate) reasons.Add("Q-Gate");
            if (!lw.IsShortConv && !isGemma4Dense && (lw.QWeight == null || lw.KWeight == null || lw.VWeight == null)) reasons.Add("fused-QKV");
            if (isGemma4Dense && lw.QWeight == null) reasons.Add("missing-Q");
            if (lw.AttnSinksWeight != null) reasons.Add("Attn-Sinks");
            if (lw.HasFusedGateUp || lw.FfnGateWeight == null || lw.FfnUpWeight == null || lw.FfnDownWeight == null) reasons.Add("fused-or-missing-FFN");
            if (!lw.IsShortConv && !isGemma4Dense &&
                ((lw.HeadDim > 0 && weights.HeadDim > 0 && lw.HeadDim != weights.HeadDim) ||
                 (lw.HeadsKv > 0 && lw.HeadsKv != weights.HeadCountKv)))
            {
                reasons.Add("heterogeneous-heads");
            }
            if (lw.HasHyperConnections) reasons.Add("hyper-connections");
            if (lw.IsQsa) reasons.Add("QSA");
            if (!isGemma4Dense && lw.HasPle) reasons.Add("PLE");

            if (reasons.Count > 0)
            {
                break;
            }
        }

        if (reasons.Count == 0)
        {
            unsupportedReason = string.Empty;
            return true;
        }

        unsupportedReason = string.Join(", ", reasons);
        return false;
    }

    public static GgufLoraModel Load(string ggufPath, LoraConfig? config = null, string? device = "auto")
    {
        var target = ResolveTarget(device);
        if (target is GpuTarget.Direct3D12 or GpuTarget.Vulkan or GpuTarget.DualGpu)
        {
            throw new NotSupportedException(
                $"GPU backend '{target}' is not supported by Glacier.Tune. GpuLoraEngine supports NVIDIA CUDA, AMD ROCm/HIP, Apple Metal, or CPU execution only.");
        }

        var gguf = new GgufFile(ggufPath);
        try
        {
            var weights = new ModelWeights(gguf);
            var tokenizer = new BpeTokenizer(gguf);
            return new GgufLoraModel(gguf, weights, tokenizer, config ?? new LoraConfig(), target);
        }
        catch
        {
            gguf.Dispose();
            throw;
        }
    }

    public static GpuTarget ResolveTarget(string? device)
    {
        if (string.IsNullOrWhiteSpace(device) || device.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            return GpuTarget.Auto;
        }

        return device.Trim().ToLowerInvariant() switch
        {
            "cpu" => GpuTarget.Cpu,
            "cuda" or "gpu" or "nvidia" => GpuTarget.Nvidia,
            "tensorcore" => GpuTarget.NvidiaTensorCore,
            "d3d12" or "directml" => GpuTarget.Direct3D12,
            "vulkan" => GpuTarget.Vulkan,
            "amd" or "rocm" or "hip" => GpuTarget.Amd,
            "metal" or "apple" => GpuTarget.Metal,
            "dualgpu" => GpuTarget.DualGpu,
            _ => throw new ArgumentException(
                $"Unknown compute device '{device}'. Supported values: auto, cpu, cuda, gpu, nvidia, tensorcore, amd, rocm, hip, metal.",
                nameof(device))
        };
    }

    private void InitializeBlocks()
    {
        bool isGemma4Dense = _weights.ArchitectureFamily == UniversalArchitecture.Gemma4 && !_weights.IsMoe;
        int defaultHeadDim = _weights.HeadDim > 0
            ? _weights.HeadDim
            : (_weights.HeadCount > 0 ? _weights.EmbeddingLength / _weights.HeadCount : 128);

        for (int l = 0; l < _weights.BlockCount; l++)
        {
            var lw = _weights.Layers[l] ?? throw new InvalidDataException($"Missing layer weights for block {l}.");

            if (isGemma4Dense)
            {
                var g4 = new Gemma4DenseBlock(
                    layerIndex: l,
                    weights: lw,
                    modelWeights: _weights,
                    config: _config,
                    target: _target);

                _gemma4Blocks.Add(g4);
                _layerBlocks.Add(g4);
                _trainableParameters.AddRange(g4.TrainableParameters);
            }
            else if (lw.IsGdn)
            {
                var gdn = new GdnBlock(
                    layerIndex: l,
                    weights: lw,
                    modelWeights: _weights,
                    config: _config,
                    target: _target);

                _gdnBlocks.Add(gdn);
                _layerBlocks.Add(gdn);
                _trainableParameters.AddRange(gdn.TrainableParameters);
            }
            else if (lw.IsShortConv)
            {
                var sc = new Lfm3ShortConvBlock(
                    layerIndex: l,
                    weights: lw,
                    modelWeights: _weights,
                    config: _config,
                    target: _target);

                _shortConvBlocks.Add(sc);
                _layerBlocks.Add(sc);
                _trainableParameters.AddRange(sc.TrainableParameters);
            }
            else
            {
                int layerHeadDim = lw.HeadDim > 0 ? lw.HeadDim : defaultHeadDim;
                int layerHeadsKv = lw.HeadsKv > 0 ? lw.HeadsKv : _weights.HeadCountKv;
                int ropeDim = _weights.RopeDimensionCount > 0 ? Math.Min(_weights.RopeDimensionCount, layerHeadDim) : layerHeadDim;
                bool useSwa = lw.IsSwa && _weights.SlidingWindow > 0;
                float layerRopeFreqBase = useSwa ? _weights.RopeFreqBaseSwa : _weights.RopeFreqBase;
                float* layerRopeFreqs = useSwa ? null : _weights.RopeFreqsWeight;
                int layerSlidingWindow = useSwa ? _weights.SlidingWindow : 0;

                var block = new TransformerBlock(
                    layerIndex: l,
                    weights: lw,
                    hiddenDim: _weights.EmbeddingLength,
                    ffnDim: _weights.FeedForwardLength,
                    nHeadsQ: _weights.HeadCount,
                    nHeadsKv: layerHeadsKv,
                    headDim: layerHeadDim,
                    ropeFreqBase: layerRopeFreqBase,
                    rmsNormEps: _weights.RmsNormEps,
                    config: _config,
                    target: _target,
                    ropeDim: ropeDim,
                    ropeFreqs: layerRopeFreqs,
                    slidingWindow: layerSlidingWindow);

                _blocks.Add(block);
                _layerBlocks.Add(block);
                _trainableParameters.AddRange(block.TrainableParameters);
            }
        }

        if (_gemma4Blocks.Count > 0)
        {
            for (int l = 0; l < _gemma4Blocks.Count; l++)
            {
                int src = _gemma4Blocks[l].SharedKvSourceLayerIndex;
                if (src >= 0 && src < _gemma4Blocks.Count)
                {
                    _gemma4Blocks[src].IsSharedKvProvider = true;
                }
            }
        }
    }

    private float ResolveEmbeddingScale()
    {
        if (_weights.EmbeddingScale > 0f) return _weights.EmbeddingScale;
        if (_weights.ArchitectureFamily == UniversalArchitecture.Gemma4) return MathF.Sqrt(HiddenDim);
        return 1.0f;
    }

    private void ExtractScaledEmbeddings(ReadOnlySpan<int> inputTokens, Tensor<float> dst)
    {
        float* pX0 = (float*)dst.DataPointer;
        float embScale = ResolveEmbeddingScale();
        int seqLen = inputTokens.Length;
        for (int t = 0; t < seqLen; t++)
        {
            float* row = pX0 + (long)t * HiddenDim;
            QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, inputTokens[t], row, HiddenDim);
            if (embScale != 1.0f)
            {
                for (int d = 0; d < HiddenDim; d++) row[d] *= embScale;
            }
        }
    }

    private Tensor<float>[]? ComputeDirectPleInputs(ReadOnlySpan<int> inputTokens, Tensor<float> x0)
    {
        if (!_weights.HasDirectPle || _weights.PerLayerModelProjWeight == null || _gemma4Blocks.Count == 0)
            return null;

        int seqLen = inputTokens.Length;
        int pleDim = _weights.EmbeddingLengthPerLayerInput;
        int totalPleDim = _weights.BlockCount * pleDim;
        float invSqrtDModel = 1.0f / MathF.Sqrt(HiddenDim);
        float sqrtPle = MathF.Sqrt(pleDim);
        const float invSqrt2 = 0.7071067811865475f;

        using var projAll = new Tensor<float>(seqLen, totalPleDim);
        QuantKernels.MatMulBatch(
            _weights.PerLayerModelProjType,
            _weights.PerLayerModelProjWeight,
            (float*)x0.DataPointer,
            (float*)projAll.DataPointer,
            HiddenDim,
            totalPleDim,
            seqLen);

        Tensor<float>? tokAll = null;
        if (_weights.PerLayerTokenEmbdWeight != null)
        {
            tokAll = new Tensor<float>(seqLen, totalPleDim);
            float* pTokAll = (float*)tokAll.DataPointer;
            for (int t = 0; t < seqLen; t++)
            {
                float* row = pTokAll + (long)t * totalPleDim;
                QuantKernels.ExtractEmbedding(_weights.PerLayerTokenEmbdType, _weights.PerLayerTokenEmbdWeight, inputTokens[t], row, totalPleDim);
                for (int p = 0; p < totalPleDim; p++) row[p] *= sqrtPle;
            }
        }

        var perLayer = new Tensor<float>[_weights.BlockCount];
        try
        {
            float* pProjAll = (float*)projAll.DataPointer;
            float* pTokAll = tokAll != null ? (float*)tokAll.DataPointer : null;
            float* wProjNorm = _weights.PerLayerProjNormWeight;

            for (int l = 0; l < _weights.BlockCount; l++)
            {
                var layerPle = new Tensor<float>(seqLen, pleDim);
                perLayer[l] = layerPle;
                float* pDst = (float*)layerPle.DataPointer;

                for (int t = 0; t < seqLen; t++)
                {
                    float* projSlice = pProjAll + (long)t * totalPleDim + (long)l * pleDim;
                    float* dstRow = pDst + (long)t * pleDim;

                    for (int p = 0; p < pleDim; p++)
                    {
                        dstRow[p] = projSlice[p] * invSqrtDModel;
                    }

                    if (wProjNorm != null)
                    {
                        QuantKernels.RMSNorm(dstRow, wProjNorm, dstRow, pleDim, _weights.RmsNormEps);
                    }

                    if (pTokAll != null)
                    {
                        float* tokSlice = pTokAll + (long)t * totalPleDim + (long)l * pleDim;
                        for (int p = 0; p < pleDim; p++)
                        {
                            dstRow[p] = (tokSlice[p] + dstRow[p]) * invSqrt2;
                        }
                    }
                }
            }

            return perLayer;
        }
        catch
        {
            for (int l = 0; l < perLayer.Length; l++) perLayer[l]?.Dispose();
            throw;
        }
        finally
        {
            tokAll?.Dispose();
        }
    }

    private void BindGemma4Context(Tensor<float>[]? pleInputs, Gemma4SharedKvContext? sharedKv)
    {
        for (int l = 0; l < _gemma4Blocks.Count; l++)
        {
            _gemma4Blocks[l].CurrentPleInput = pleInputs != null && l < pleInputs.Length ? pleInputs[l] : null;
            _gemma4Blocks[l].CurrentSharedKv = sharedKv;
        }
    }

    private static void DisposePleInputs(Tensor<float>[]? pleInputs)
    {
        if (pleInputs == null) return;
        for (int l = 0; l < pleInputs.Length; l++) pleInputs[l]?.Dispose();
    }

    private static void ApplyFinalSoftcapInPlace(Tensor<float> logits, float softcap)
    {
        if (softcap <= 0f) return;
        float* p = (float*)logits.DataPointer;
        int n = checked((int)logits.ElementCount);
        float invCap = 1.0f / softcap;
        for (int i = 0; i < n; i++)
        {
            p[i] = softcap * MathF.Tanh(p[i] * invCap);
        }
    }

    /// <summary>
    /// Computes forward-only vocabulary logits [seqLen, VocabSize] across the full model and active LoRA adapters.
    /// </summary>
    public Tensor<float> ForwardLogits(ReadOnlySpan<int> inputTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (inputTokens.IsEmpty)
        {
            throw new ArgumentException("Input token sequence must not be empty.", nameof(inputTokens));
        }

        int seqLen = inputTokens.Length;
        for (int t = 0; t < seqLen; t++)
        {
            int token = inputTokens[t];
            if ((uint)token >= (uint)VocabSize)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(inputTokens),
                    $"Input token ID {token} at index {t} is outside vocabulary bounds [0, {VocabSize}).");
            }
        }

        var currentX = new Tensor<float>(seqLen, HiddenDim);
        ExtractScaledEmbeddings(inputTokens, currentX);

        Tensor<float>[]? pleInputs = ComputeDirectPleInputs(inputTokens, currentX);
        using var sharedKv = _gemma4Blocks.Count > 0 ? new Gemma4SharedKvContext() : null;
        BindGemma4Context(pleInputs, sharedKv);
        try
        {
            for (int l = 0; l < _layerBlocks.Count; l++)
            {
                var nextX = _layerBlocks[l].Forward(currentX, seqLen, saveActivations: false, out _);
                currentX.Dispose();
                currentX = nextX;
            }
        }
        finally
        {
            BindGemma4Context(null, null);
            DisposePleInputs(pleInputs);
        }

        using var finalNormOut = new Tensor<float>(seqLen, HiddenDim);
        using (var wFinalNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.OutNormWeight, HiddenDim), [HiddenDim]))
        {
            ElementwiseKernels.RMSNorm(currentX, wFinalNorm, finalNormOut, _weights.RmsNormEps);
        }
        currentX.Dispose();

        var logits = new Tensor<float>(seqLen, VocabSize);
        if (_gpuEngine != null && _gpuEngine.LmHeadWeight != IntPtr.Zero && _gpuEngine.SupportsForwardGemm(_weights.OutType))
        {
            _gpuEngine.ComputeLmHeadLogits(
                _weights.OutType,
                _gpuEngine.LmHeadWeight,
                (float*)finalNormOut.DataPointer,
                (float*)logits.DataPointer,
                HiddenDim,
                VocabSize,
                seqLen);
        }
        else
        {
            QuantKernels.MatMulBatch(
                _weights.OutType,
                _weights.OutWeight,
                (float*)finalNormOut.DataPointer,
                (float*)logits.DataPointer,
                HiddenDim,
                VocabSize,
                seqLen);
        }

        ApplyFinalSoftcapInPlace(logits, _weights.FinalLogitSoftcapping);
        return logits;
    }

    /// <summary>
    /// Computes forward-only vocabulary logits [1, VocabSize] for the final token position only,
    /// avoiding full-sequence LM-head projection during autoregressive decoding.
    /// </summary>
    public Tensor<float> ForwardLastTokenLogits(ReadOnlySpan<int> inputTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (inputTokens.IsEmpty)
        {
            throw new ArgumentException("Input token sequence must not be empty.", nameof(inputTokens));
        }

        int seqLen = inputTokens.Length;
        for (int t = 0; t < seqLen; t++)
        {
            int token = inputTokens[t];
            if ((uint)token >= (uint)VocabSize)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(inputTokens),
                    $"Input token ID {token} at index {t} is outside vocabulary bounds [0, {VocabSize}).");
            }
        }

        var currentX = new Tensor<float>(seqLen, HiddenDim);
        ExtractScaledEmbeddings(inputTokens, currentX);

        Tensor<float>[]? pleInputs = ComputeDirectPleInputs(inputTokens, currentX);
        using var sharedKv = _gemma4Blocks.Count > 0 ? new Gemma4SharedKvContext() : null;
        BindGemma4Context(pleInputs, sharedKv);
        try
        {
            for (int l = 0; l < _layerBlocks.Count; l++)
            {
                var nextX = _layerBlocks[l].Forward(currentX, seqLen, saveActivations: false, out _);
                currentX.Dispose();
                currentX = nextX;
            }
        }
        finally
        {
            BindGemma4Context(null, null);
            DisposePleInputs(pleInputs);
        }

        using var lastHidden = new Tensor<float>(1, HiddenDim);
        float* pLastSrc = (float*)currentX.DataPointer + (long)(seqLen - 1) * HiddenDim;
        Buffer.MemoryCopy(pLastSrc, (float*)lastHidden.DataPointer, (ulong)(HiddenDim * sizeof(float)), (ulong)(HiddenDim * sizeof(float)));
        currentX.Dispose();

        using var finalNormOut = new Tensor<float>(1, HiddenDim);
        using (var wFinalNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.OutNormWeight, HiddenDim), [HiddenDim]))
        {
            ElementwiseKernels.RMSNorm(lastHidden, wFinalNorm, finalNormOut, _weights.RmsNormEps);
        }

        var logits = new Tensor<float>(1, VocabSize);
        if (_gpuEngine != null && _gpuEngine.LmHeadWeight != IntPtr.Zero && _gpuEngine.SupportsForwardGemm(_weights.OutType))
        {
            _gpuEngine.ComputeLmHeadLogits(
                _weights.OutType,
                _gpuEngine.LmHeadWeight,
                (float*)finalNormOut.DataPointer,
                (float*)logits.DataPointer,
                HiddenDim,
                VocabSize,
                1);
        }
        else
        {
            QuantKernels.MatMulBatch(
                _weights.OutType,
                _weights.OutWeight,
                (float*)finalNormOut.DataPointer,
                (float*)logits.DataPointer,
                HiddenDim,
                VocabSize,
                1);
        }

        ApplyFinalSoftcapInPlace(logits, _weights.FinalLogitSoftcapping);
        return logits;
    }

    /// <summary>
    /// Computes forward-only cross-entropy validation loss over <paramref name="inputTokens"/> and <paramref name="targetTokens"/>
    /// without allocating or mutating gradient buffers.
    /// </summary>
    public float EvaluateLoss(int[] inputTokens, int[] targetTokens)
        => EvaluateLoss(inputTokens, targetTokens, out _);

    /// <summary>
    /// Computes forward-only cross-entropy validation loss over <paramref name="inputTokens"/> and <paramref name="targetTokens"/>
    /// without allocating or mutating gradient buffers, returning the count of valid supervised tokens.
    /// </summary>
    public unsafe float EvaluateLoss(int[] inputTokens, int[] targetTokens, out int validTokenCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(inputTokens);
        ArgumentNullException.ThrowIfNull(targetTokens);

        int seqLen = inputTokens.Length;
        if (seqLen < 2)
        {
            validTokenCount = 0;
            return 0f;
        }

        for (int t = 0; t < seqLen; t++)
        {
            int token = inputTokens[t];
            if ((uint)token >= (uint)VocabSize)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(inputTokens),
                    $"Input token ID {token} at index {t} is outside vocabulary bounds [0, {VocabSize}).");
            }
        }

        if (_gpuEngine != null && CanUseResidentGpuPipeline(seqLen))
        {
            return EvaluateLossResident(_gpuEngine, inputTokens, targetTokens, seqLen, out validTokenCount);
        }

        var currentX = new Tensor<float>(seqLen, HiddenDim);
        ExtractScaledEmbeddings(inputTokens, currentX);

        Tensor<float>[]? pleInputs = ComputeDirectPleInputs(inputTokens, currentX);
        using var sharedKv = _gemma4Blocks.Count > 0 ? new Gemma4SharedKvContext() : null;
        BindGemma4Context(pleInputs, sharedKv);
        try
        {
            for (int l = 0; l < _layerBlocks.Count; l++)
            {
                var nextX = _layerBlocks[l].Forward(currentX, seqLen, saveActivations: false, out _);
                currentX.Dispose();
                currentX = nextX;
            }
        }
        finally
        {
            BindGemma4Context(null, null);
            DisposePleInputs(pleInputs);
        }

        using var finalNormOut = new Tensor<float>(seqLen, HiddenDim);
        using (var wFinalNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.OutNormWeight, HiddenDim), [HiddenDim]))
        {
            ElementwiseKernels.RMSNorm(currentX, wFinalNorm, finalNormOut, _weights.RmsNormEps);
        }
        currentX.Dispose();

        return FusedCrossEntropyLoss.ComputeLoss(
            (float*)finalNormOut.DataPointer,
            targetTokens,
            _weights.OutType,
            _weights.OutWeight,
            seqLen,
            HiddenDim,
            VocabSize,
            out validTokenCount,
            _gpuEngine,
            logitSoftcap: _weights.FinalLogitSoftcapping);
    }

    private float EvaluateLossResident(
        Glacier.Tune.Gpu.GpuLoraEngine gpu,
        int[] inputTokens,
        int[] targetTokens,
        int seqLen,
        out int validTokenCount)
    {
        gpu.BeginResidentStep(EnumerateAdapters());

        int x0Count = checked(seqLen * HiddenDim);
        float[] x0Host = ArrayPool<float>.Shared.Rent(x0Count);
        DeviceResidentTensor<float>? currentX = null;
        try
        {
            fixed (float* pX0 = x0Host)
            {
                for (int t = 0; t < seqLen; t++)
                {
                    QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, inputTokens[t], pX0 + (long)t * HiddenDim, HiddenDim);
                }
                currentX = gpu.AllocateResident(seqLen, HiddenDim);
                gpu.CopyHostToResident(pX0, currentX);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(x0Host);
        }

        try
        {
            for (int l = 0; l < _blocks.Count; l++)
            {
                var nextX = _blocks[l].ForwardResident(gpu, currentX, seqLen, saveActivations: false, out _);
                currentX.Dispose();
                currentX = nextX;
            }

            using var finalNormOut = gpu.AllocateResident(seqLen, HiddenDim);
            gpu.LaunchRmsNormBatch(currentX.DevicePointer, gpu.OutNormWeight, finalNormOut.DevicePointer, seqLen, HiddenDim, _weights.RmsNormEps);

            return gpu.ComputeTiledLmHeadLossResident(
                _weights.OutType,
                finalNormOut,
                targetTokens,
                HiddenDim,
                VocabSize,
                seqLen,
                FusedCrossEntropyLoss.VocabTileSize,
                out validTokenCount);
        }
        finally
        {
            currentX?.Dispose();
        }
    }

    private bool CanUseResidentGpuPipeline(int seqLen)
    {
        if (_gpuEngine == null || _layerBlocks.Count == 0 || _gdnBlocks.Count > 0 || _shortConvBlocks.Count > 0 || _gemma4Blocks.Count > 0 || _weights.FinalLogitSoftcapping > 0f) return false;
        if (_gpuEngine.LmHeadWeight == IntPtr.Zero || _gpuEngine.OutNormWeight == IntPtr.Zero) return false;
        if (!_gpuEngine.SupportsForwardGemm(_weights.OutType) || !_gpuEngine.SupportsBackwardGemm(_weights.OutType))
            return false;

        for (int l = 0; l < _layerBlocks.Count; l++)
        {
            if (_layerBlocks[l] is not TransformerBlock tb || !tb.SupportsFullResidentGpu(seqLen))
                return false;
        }
        return true;
    }

    private IEnumerable<LoraAdapter> EnumerateAdapters()
    {
        for (int l = 0; l < _blocks.Count; l++)
        {
            var tb = _blocks[l];
            yield return tb.QProj;
            yield return tb.KProj;
            yield return tb.VProj;
            yield return tb.OProj;
            yield return tb.GateProj;
            yield return tb.UpProj;
            yield return tb.DownProj;
        }
    }

    private IEnumerable<LoraAdapter> EnumerateAllAdapters()
    {
        for (int l = 0; l < _blocks.Count; l++)
        {
            var tb = _blocks[l];
            yield return tb.QProj;
            yield return tb.KProj;
            yield return tb.VProj;
            if (tb.QkvProj != null) yield return tb.QkvProj;
            if (tb.AttnGateProj != null) yield return tb.AttnGateProj;
            yield return tb.OProj;
            yield return tb.GateProj;
            yield return tb.UpProj;
            yield return tb.DownProj;
        }
        for (int l = 0; l < _gdnBlocks.Count; l++)
        {
            var gb = _gdnBlocks[l];
            yield return gb.QkvProj;
            yield return gb.AttnGateProj;
            yield return gb.AlphaProj;
            yield return gb.BetaProj;
            yield return gb.SsmOutProj;
            yield return gb.GateProj;
            yield return gb.UpProj;
            yield return gb.DownProj;
        }
        for (int l = 0; l < _shortConvBlocks.Count; l++)
        {
            var sc = _shortConvBlocks[l];
            yield return sc.InProj;
            yield return sc.OutProj;
            yield return sc.GateProj;
            yield return sc.UpProj;
            yield return sc.DownProj;
        }
        for (int l = 0; l < _gemma4Blocks.Count; l++)
        {
            var g4 = _gemma4Blocks[l];
            yield return g4.QProj;
            if (g4.KProj != null) yield return g4.KProj;
            if (g4.VProj != null) yield return g4.VProj;
            yield return g4.OProj;
            yield return g4.GateProj;
            yield return g4.UpProj;
            yield return g4.DownProj;
            if (g4.PleInpGateProj != null) yield return g4.PleInpGateProj;
            if (g4.PleProj != null) yield return g4.PleProj;
        }
    }

    /// <summary>
    /// Builds per-parameter learning-rate multipliers for <c>LoRA+</c> (arXiv:2402.12354),
    /// assigning <c>1.0</c> to every LoRA <c>A</c> matrix and <paramref name="loraPlusLrRatio"/>
    /// to every LoRA <c>B</c> matrix in <see cref="TrainableParameters"/> order.
    /// </summary>
    public float[] GetLoraPlusLrMultipliers(float loraPlusLrRatio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!float.IsFinite(loraPlusLrRatio) || loraPlusLrRatio <= 0f)
        {
            throw new ArgumentOutOfRangeException(
                nameof(loraPlusLrRatio),
                $"LoRA+ learning-rate ratio must be finite and positive, got {loraPlusLrRatio}.");
        }

        var bParams = new HashSet<Tensor<float>>(ReferenceEqualityComparer.Instance);
        foreach (var adapter in EnumerateAllAdapters())
        {
            if (adapter.IsEnabled)
            {
                bParams.Add(adapter.AdapterB);
            }
        }

        var multipliers = new float[_trainableParameters.Count];
        for (int i = 0; i < _trainableParameters.Count; i++)
        {
            multipliers[i] = bParams.Contains(_trainableParameters[i]) ? loraPlusLrRatio : 1.0f;
        }
        return multipliers;
    }

    /// <summary>
    /// Executes the full-sequence forward pass through all layers (optionally with activation checkpointing),
    /// computes online fused cross-entropy loss against target labels, and backpropagates through
    /// all layers to accumulate exact gradients into all enabled LoRA adapters.
    /// </summary>
    public unsafe float ForwardLossAndBackward(int[] inputTokens, int[] targetTokens, bool checkpointActivations = false)
        => ForwardLossAndBackward(inputTokens, targetTokens, checkpointActivations, lossScale: 1.0f);

    /// <summary>
    /// Executes the full-sequence forward and backward pass with scalar gradient multiplier <paramref name="lossScale"/>.
    /// </summary>
    public unsafe float ForwardLossAndBackward(int[] inputTokens, int[] targetTokens, bool checkpointActivations, float lossScale)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(inputTokens);
        ArgumentNullException.ThrowIfNull(targetTokens);

        int seqLen = inputTokens.Length;
        if (seqLen < 2) return 0f;

        for (int t = 0; t < seqLen; t++)
        {
            int token = inputTokens[t];
            if ((uint)token >= (uint)VocabSize)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(inputTokens),
                    $"Input token ID {token} at index {t} is outside vocabulary bounds [0, {VocabSize}).");
            }
        }

        if (_gpuEngine != null && CanUseResidentGpuPipeline(seqLen))
        {
            return ForwardLossAndBackwardResident(_gpuEngine, inputTokens, targetTokens, seqLen, checkpointActivations, lossScale);
        }

        // 1. Embedding lookup -> X0 [seqLen, hiddenDim]
        var x0 = new Tensor<float>(seqLen, HiddenDim);
        ExtractScaledEmbeddings(inputTokens, x0);

        Tensor<float>[]? pleInputs = ComputeDirectPleInputs(inputTokens, x0);
        using var sharedKv = _gemma4Blocks.Count > 0 ? new Gemma4SharedKvContext() : null;
        BindGemma4Context(pleInputs, sharedKv);

        // 2. Forward pass through all layers
        var swFwd = Stopwatch.StartNew();
        var layerInputs = new Tensor<float>[LayerCount];
        var layerStates = new IDisposable?[LayerCount];
        Tensor<float> currentX = x0;
        Tensor<float>? xFinalLayer = null;
        Tensor<float>? currentDX = null;

        try
        {
            for (int l = 0; l < LayerCount; l++)
            {
                layerInputs[l] = currentX;
                currentX = _layerBlocks[l].Forward(currentX, seqLen, saveActivations: !checkpointActivations, out layerStates[l]);
            }
            swFwd.Stop();

            xFinalLayer = currentX;

            // 3. Final Output RMSNorm: normOut = RMSNorm(xFinalLayer, out_norm)
            using var finalNormOut = new Tensor<float>(seqLen, HiddenDim);
            using (var wFinalNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.OutNormWeight, HiddenDim), [HiddenDim]))
            {
                ElementwiseKernels.RMSNorm(xFinalLayer, wFinalNorm, finalNormOut, _weights.RmsNormEps);
            }

            // 4. Fused Cross-Entropy Loss & Output Gradient (dXFinalNorm)
            var swLoss = Stopwatch.StartNew();
            using var dFinalNormOut = new Tensor<float>(seqLen, HiddenDim);
            float loss = FusedCrossEntropyLoss.ComputeLossAndGradients(
                (float*)finalNormOut.DataPointer,
                inputTokens,
                targetTokens,
                _weights.OutType,
                _weights.OutWeight,
                (float*)dFinalNormOut.DataPointer,
                seqLen,
                HiddenDim,
                VocabSize,
                _gpuEngine,
                logitSoftcap: _weights.FinalLogitSoftcapping);
            swLoss.Stop();

            if (lossScale != 1.0f)
            {
                var gradSpan = dFinalNormOut.AsSpan();
                for (int i = 0; i < gradSpan.Length; i++)
                {
                    gradSpan[i] *= lossScale;
                }
            }

            // 5. Final Output RMSNorm Backward -> dXFinalLayer
            using var dXFinalLayer = new Tensor<float>(seqLen, HiddenDim);
            using (var wFinalNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.OutNormWeight, HiddenDim), [HiddenDim]))
            {
                ElementwiseKernels.RMSNormBackward(dFinalNormOut, xFinalLayer, wFinalNorm, dXFinalLayer, null, _weights.RmsNormEps);
            }

            // 6. Reverse-Mode Backpropagation
            var swRecompute = new Stopwatch();
            var swBwd = new Stopwatch();
            currentDX = dXFinalLayer;

            for (int l = LayerCount - 1; l >= 0; l--)
            {
                var xIn = layerInputs[l];
                IDisposable state;

                if (checkpointActivations)
                {
                    swRecompute.Start();
                    using var recomputedOut = _layerBlocks[l].Forward(xIn, seqLen, saveActivations: true, out var st);
                    swRecompute.Stop();
                    state = st!;
                }
                else
                {
                    state = layerStates[l]!;
                    layerStates[l] = null;
                }

                // Backpropagate through layer l, updating adapters and computing dXIn
                swBwd.Start();
                var dXPrev = _layerBlocks[l].Backward(currentDX, state, xIn, seqLen);
                swBwd.Stop();
                state.Dispose();

                if (!ReferenceEquals(currentDX, dXFinalLayer))
                {
                    currentDX.Dispose();
                }
                currentDX = dXPrev;
            }

            GlacierDiagnostics.LogDebug($"[PROFILE] Fwd: {swFwd.ElapsedMilliseconds} ms | Loss: {swLoss.ElapsedMilliseconds} ms | Recompute: {(checkpointActivations ? swRecompute.ElapsedMilliseconds : 0)} ms | Bwd: {swBwd.ElapsedMilliseconds} ms");

            if (!ReferenceEquals(currentDX, dXFinalLayer))
            {
                currentDX?.Dispose();
                currentDX = null;
            }

            return loss;
        }
        finally
        {
            BindGemma4Context(null, null);
            DisposePleInputs(pleInputs);
            for (int l = 0; l < LayerCount; l++)
            {
                layerStates[l]?.Dispose();
                layerInputs[l]?.Dispose();
            }
            xFinalLayer?.Dispose();
        }
    }

    private float ForwardLossAndBackwardResident(
        Glacier.Tune.Gpu.GpuLoraEngine gpu,
        int[] inputTokens,
        int[] targetTokens,
        int seqLen,
        bool checkpointActivations,
        float lossScale)
    {
        gpu.BeginResidentStep(EnumerateAdapters());

        int x0Count = checked(seqLen * HiddenDim);
        DeviceResidentTensor<float> x0;
        float[] x0Host = ArrayPool<float>.Shared.Rent(x0Count);
        try
        {
            fixed (float* pX0 = x0Host)
            {
                for (int t = 0; t < seqLen; t++)
                {
                    QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, inputTokens[t], pX0 + (long)t * HiddenDim, HiddenDim);
                }
                x0 = gpu.AllocateResident(seqLen, HiddenDim);
                gpu.CopyHostToResident(pX0, x0);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(x0Host);
        }

        var layerInputs = new DeviceResidentTensor<float>?[_blocks.Count];
        var layerStates = new ResidentBlockActivationState?[_blocks.Count];
        DeviceResidentTensor<float>? xFinalLayer = null;
        DeviceResidentTensor<float>? currentDX = null;

        try
        {
            var swFwd = Stopwatch.StartNew();
            DeviceResidentTensor<float> currentX = x0;
            for (int l = 0; l < _blocks.Count; l++)
            {
                layerInputs[l] = currentX;
                currentX = _blocks[l].ForwardResident(gpu, currentX, seqLen, saveActivations: !checkpointActivations, out layerStates[l]);
            }
            swFwd.Stop();
            xFinalLayer = currentX;

            using var finalNormOut = gpu.AllocateResident(seqLen, HiddenDim);
            gpu.LaunchRmsNormBatch(xFinalLayer.DevicePointer, gpu.OutNormWeight, finalNormOut.DevicePointer, seqLen, HiddenDim, _weights.RmsNormEps);

            var swLoss = Stopwatch.StartNew();
            using var dFinalNormOut = gpu.AllocateResident(seqLen, HiddenDim);
            float loss = gpu.ComputeTiledLmHeadLossAndGradientsResident(
                _weights.OutType,
                finalNormOut,
                dFinalNormOut,
                targetTokens,
                HiddenDim,
                VocabSize,
                seqLen,
                FusedCrossEntropyLoss.VocabTileSize,
                lossScale);
            swLoss.Stop();

            using var dXFinalLayer = gpu.AllocateResident(seqLen, HiddenDim);
            gpu.LaunchRmsNormBwd(dFinalNormOut.DevicePointer, xFinalLayer.DevicePointer, gpu.OutNormWeight, dXFinalLayer.DevicePointer, seqLen, HiddenDim, _weights.RmsNormEps);

            var swRecompute = new Stopwatch();
            var swBwd = new Stopwatch();
            currentDX = dXFinalLayer;

            for (int l = _blocks.Count - 1; l >= 0; l--)
            {
                var xIn = layerInputs[l]!;
                ResidentBlockActivationState state;

                if (checkpointActivations)
                {
                    swRecompute.Start();
                    using var recomputedOut = _blocks[l].ForwardResident(gpu, xIn, seqLen, saveActivations: true, out var st);
                    swRecompute.Stop();
                    state = st!;
                }
                else
                {
                    state = layerStates[l]!;
                    layerStates[l] = null;
                }

                try
                {
                    swBwd.Start();
                    var dXPrev = _blocks[l].BackwardResident(gpu, currentDX, state, xIn, seqLen);
                    swBwd.Stop();

                    if (!ReferenceEquals(currentDX, dXFinalLayer))
                    {
                        currentDX.Dispose();
                    }
                    currentDX = dXPrev;
                }
                finally
                {
                    state.Dispose();
                }
            }

            gpu.EndResidentStep(EnumerateAdapters());
            GlacierDiagnostics.LogDebug($"[PROFILE GPU RESIDENT] Fwd: {swFwd.ElapsedMilliseconds} ms | Loss: {swLoss.ElapsedMilliseconds} ms | Recompute: {(checkpointActivations ? swRecompute.ElapsedMilliseconds : 0)} ms | Bwd: {swBwd.ElapsedMilliseconds} ms");
            return loss;
        }
        finally
        {
            for (int l = 0; l < layerStates.Length; l++)
            {
                layerStates[l]?.Dispose();
            }
            for (int l = 0; l < layerInputs.Length; l++)
            {
                layerInputs[l]?.Dispose();
            }
            xFinalLayer?.Dispose();
            currentDX?.Dispose();
        }
    }

    public (long TrainableParams, long TotalParams, double TrainablePercent) GetParameterStats()
    {
        long trainable = 0;
        foreach (var p in _trainableParameters)
        {
            long count = 1;
            for (int d = 0; d < p.Rank; d++) count *= p.Shape[d];
            trainable += count;
        }

        int defaultHeadDim = _weights.HeadDim > 0
            ? _weights.HeadDim
            : (_weights.HeadCount > 0 ? _weights.EmbeddingLength / _weights.HeadCount : 128);

        long totalBase = 0;
        for (int l = 0; l < _weights.BlockCount; l++)
        {
            var lw = _weights.Layers[l];
            if (lw != null && lw.IsGdn)
            {
                long gdnConvChannels = ((long)_weights.SsmGroupCount * 2 + _weights.SsmTimeStepRank) * _weights.SsmStateSize;
                long ssmInner = _weights.SsmInnerSize > 0
                    ? _weights.SsmInnerSize
                    : (long)_weights.SsmTimeStepRank * _weights.SsmStateSize;
                totalBase += ((long)HiddenDim * gdnConvChannels) +
                             ((long)HiddenDim * ssmInner) +
                             ((long)HiddenDim * _weights.SsmTimeStepRank * 2) +
                             (ssmInner * HiddenDim) +
                             ((long)HiddenDim * FfnDim * 3);
            }
            else if (lw != null && lw.IsShortConv)
            {
                long lCache = _weights.ShortConvLCache > 0 ? _weights.ShortConvLCache : 7;
                totalBase += ((long)HiddenDim * (3L * HiddenDim)) +
                             ((long)HiddenDim * lCache) +
                             ((long)HiddenDim * HiddenDim) +
                             ((long)HiddenDim * FfnDim * 3);
            }
            else
            {
                int lHeadDim = lw != null && lw.HeadDim > 0 ? lw.HeadDim : defaultHeadDim;
                int lHeadsKv = lw != null && lw.HeadsKv > 0 ? lw.HeadsKv : _weights.HeadCountKv;
                long qDim = (long)_weights.HeadCount * lHeadDim;
                long qProjOut = lw != null && lw.HasQGate ? 2 * qDim : qDim;
                long kvDim = (long)lHeadsKv * lHeadDim;
                long attnGateParams = lw != null && lw.AttnGateWeight != null && !lw.IsGdn
                    ? (long)HiddenDim * (lw.AttnGateOutDim > 0 ? lw.AttnGateOutDim : _weights.HeadCount)
                    : 0;
                long kvParams = 0;
                if (lw == null || lw.KWeight != null) kvParams += (long)HiddenDim * kvDim;
                if (lw == null || lw.VWeight != null) kvParams += (long)HiddenDim * kvDim;
                long pleParams = (lw != null && _weights.HasDirectPle && lw.PleInpGateWeight != null && lw.PleProjWeight != null)
                    ? (long)HiddenDim * _weights.EmbeddingLengthPerLayerInput * 2
                    : 0;
                totalBase += ((long)HiddenDim * qProjOut) +
                             (qDim * HiddenDim) +
                             kvParams +
                             attnGateParams +
                             pleParams +
                             ((long)HiddenDim * FfnDim * 3);
            }
        }

        double pct = totalBase + trainable > 0 ? (double)trainable / (totalBase + trainable) * 100.0 : 0.0;
        return (trainable, totalBase, pct);
    }

    public void SaveAdapter(string outputDirOrPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        string outputDir;
        string binPath;
        if (outputDirOrPath.EndsWith(".bin", StringComparison.OrdinalIgnoreCase))
        {
            outputDir = Path.GetDirectoryName(outputDirOrPath) ?? ".";
            binPath = outputDirOrPath;
        }
        else
        {
            outputDir = outputDirOrPath;
            binPath = Path.Combine(outputDir, "adapter_model.bin");
        }

        if (!string.IsNullOrEmpty(outputDir))
        {
            Directory.CreateDirectory(outputDir);
        }

        foreach (var p in _trainableParameters)
        {
            LoraBinaryFormat.ValidateFinite(p.AsSpan(), "SaveAdapter trainable parameters");
        }

        string configPath = Path.Combine(outputDir, "adapter_config.json");
        WriteAdapterConfigJson(configPath);

        int enabledTensorCount = 0;
        for (int l = 0; l < _layerBlocks.Count; l++)
        {
            enabledTensorCount += _layerBlocks[l].CountEnabledTensors();
        }

        string binTmp = LoraBinaryFormat.CreateTempSiblingPath(binPath);
        try
        {
            using (var fs = File.Create(binTmp))
            using (var bw = new BinaryWriter(fs))
            {
                // Magic 0x41524F4C ('LORA'), Version 1
                bw.Write(LoraBinaryFormat.Magic);
                bw.Write(LoraBinaryFormat.Version);
                bw.Write(_layerBlocks.Count);
                bw.Write(_config.Rank);
                bw.Write(_config.Alpha);
                bw.Write(enabledTensorCount);

                for (int l = 0; l < _layerBlocks.Count; l++)
                {
                    _layerBlocks[l].WriteAdapterTensors(bw);
                }
                bw.Flush();
                fs.Flush(true);
            }
            File.Move(binTmp, binPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(binTmp)) File.Delete(binTmp); }
            catch (Exception cleanupEx) when (cleanupEx is IOException or UnauthorizedAccessException)
            {
                System.Diagnostics.Trace.TraceWarning($"[GgufLoraModel] Failed to clean temp file '{binTmp}': {cleanupEx.Message}");
            }
            throw;
        }

        string manifestPath = Path.Combine(outputDir, "adapter_manifest.txt");
        string manifestTmp = LoraBinaryFormat.CreateTempSiblingPath(manifestPath);
        try
        {
            using (var writer = new StreamWriter(manifestTmp))
            {
                writer.WriteLine($"# Glacier.Tune LoRA Adapter Manifest");
                writer.WriteLine($"# Total Layers: {_layerBlocks.Count}");
                writer.WriteLine($"# Total Trainable Tensors: {_trainableParameters.Count}");
                writer.WriteLine($"# Binary Weights: {Path.GetFileName(binPath)}");
                for (int l = 0; l < _layerBlocks.Count; l++)
                {
                    _layerBlocks[l].WriteManifestEntries(writer);
                }
                writer.Flush();
            }
            File.Move(manifestTmp, manifestPath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(manifestTmp)) File.Delete(manifestTmp); }
            catch (Exception cleanupEx) when (cleanupEx is IOException or UnauthorizedAccessException)
            {
                System.Diagnostics.Trace.TraceWarning($"[GgufLoraModel] Failed to clean temp file '{manifestTmp}': {cleanupEx.Message}");
            }
            throw;
        }
    }

    private void WriteAdapterConfigJson(string path)
    {
        string tmp = LoraBinaryFormat.CreateTempSiblingPath(path);
        try
        {
            using (var fs = File.Create(tmp))
            using (var json = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true }))
            {
                json.WriteStartObject();
                json.WriteString("base_model_name_or_path", _gguf.Architecture);
                json.WriteNumber("r", _config.Rank);
                json.WriteNumber("lora_alpha", _config.Alpha);
                json.WriteNumber("lora_dropout", _config.Dropout);
                json.WritePropertyName("target_modules");
                json.WriteStartArray();
                if (_config.TargetModules != null)
                {
                    foreach (string module in _config.TargetModules)
                    {
                        json.WriteStringValue(module);
                    }
                }
                json.WriteEndArray();
                json.WriteString("bias", _config.Bias);
                if (_config.InitMethod == LoraInitMethod.Pissa)
                {
                    json.WriteString("init_lora_weights", "pissa");
                }
                json.WriteString("peft_type", "LORA");
                json.WriteString("task_type", "CAUSAL_LM");
                json.WriteEndObject();
                json.Flush();
                fs.Flush(true);
            }
            File.Move(tmp, path, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); }
            catch (Exception cleanupEx) when (cleanupEx is IOException or UnauthorizedAccessException)
            {
                System.Diagnostics.Trace.TraceWarning($"[GgufLoraModel] Failed to clean temp file '{tmp}': {cleanupEx.Message}");
            }
            throw;
        }
    }

    /// <summary>
    /// Loads saved LoRA adapter weights from an adapter binary file (or directory containing adapter_model.bin)
    /// into all transformer / GDN blocks for training resumption or evaluation.
    /// Supports both native Glacier [inDim, rank] / [rank, outDim] and PEFT [rank, inDim] / [outDim, rank] layouts.
    /// </summary>
    public void LoadAdapter(string adapterFilePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        string binPath;
        if (File.Exists(adapterFilePath))
        {
            binPath = adapterFilePath;
        }
        else if (Directory.Exists(adapterFilePath) && File.Exists(Path.Combine(adapterFilePath, "adapter_model.bin")))
        {
            binPath = Path.Combine(adapterFilePath, "adapter_model.bin");
        }
        else
        {
            throw new FileNotFoundException($"LoRA adapter file not found: {adapterFilePath}");
        }

        using var fs = File.OpenRead(binPath);
        using var br = new BinaryReader(fs);

        LoraBinaryFormat.ValidateAndReadHeader(fs, br, out int layerCount, out int rank, out float alpha, out int tensorCount);
        if (tensorCount > 0 && layerCount > _layerBlocks.Count)
        {
            throw new InvalidDataException($"LoRA adapter layer count ({layerCount}) exceeds model layer count ({_layerBlocks.Count}).");
        }
        if (rank != _config.Rank)
            throw new InvalidDataException($"LoRA adapter rank mismatch: file specifies rank {rank}, model is configured with rank {_config.Rank}.");

        int loadedCount = 0;
        int loadedPissaCount = 0;

        for (int t = 0; t < tensorCount; t++)
        {
            string name = LoraBinaryFormat.ReadBoundedString(fs);
            if (fs.Length - fs.Position < 8)
                throw new InvalidDataException($"Truncated LoRA tensor header for '{name}'.");

            int dim0 = br.ReadInt32();
            int dim1 = br.ReadInt32();
            if (dim0 <= 0 || dim1 <= 0)
                throw new InvalidDataException($"Invalid LoRA tensor dimensions [{dim0}, {dim1}] for '{name}'.");

            long elemCount = (long)dim0 * dim1;
            if (elemCount > int.MaxValue / sizeof(float))
                throw new InvalidDataException($"LoRA tensor '{name}' element count {elemCount} exceeds maximum supported buffer size.");

            long byteCount = elemCount * sizeof(float);
            if (byteCount > fs.Length - fs.Position)
                throw new InvalidDataException($"Truncated LoRA binary payload for '{name}': expected {byteCount} bytes, only {fs.Length - fs.Position} remaining.");

            Tensor<float>? targetTensor = FindTargetTensor(name, dim0, dim1, out bool needsTranspose, out bool isPissaTensor);
            if (targetTensor != null)
            {
                if (elemCount != targetTensor.ElementCount)
                    throw new InvalidDataException($"LoRA tensor '{name}' element count {elemCount} does not match target {targetTensor.ElementCount}.");

                int countInt = checked((int)elemCount);
                float[] temp = System.Buffers.ArrayPool<float>.Shared.Rent(countInt);
                try
                {
                    Span<float> tempSpan = temp.AsSpan(0, countInt);
                    fs.ReadExactly(MemoryMarshal.AsBytes(tempSpan));
                    LoraBinaryFormat.ValidateFinite(tempSpan, name);

                    var dst = targetTensor.AsSpan();
                    if (!needsTranspose)
                    {
                        tempSpan.CopyTo(dst);
                    }
                    else
                    {
                        for (int r = 0; r < dim0; r++)
                        {
                            for (int c = 0; c < dim1; c++)
                            {
                                dst[c * dim0 + r] = tempSpan[r * dim1 + c];
                            }
                        }
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(temp);
                }
                loadedCount++;
                if (isPissaTensor) loadedPissaCount++;
            }
            else
            {
                fs.Seek(byteCount, SeekOrigin.Current);
            }
        }

        if (fs.Position != fs.Length)
        {
            throw new InvalidDataException($"Unexpected {fs.Length - fs.Position} trailing byte(s) after reading {tensorCount} tensor(s) in '{binPath}'.");
        }

        if (tensorCount > 0 && loadedCount == 0)
        {
            throw new InvalidDataException($"LoRA adapter '{binPath}' matched 0/{tensorCount} tensors in the current model.");
        }

        if (loadedCount > 0 && loadedPissaCount == 0)
        {
            foreach (var adapter in EnumerateAllAdapters())
            {
                adapter.ClearPissaResidual();
            }
        }
        else if (loadedPissaCount > 0)
        {
            foreach (var adapter in EnumerateAllAdapters())
            {
                if (adapter.HasPartialPissaResidual)
                {
                    adapter.ClearPissaResidual();
                    throw new InvalidDataException($"LoRA adapter '{binPath}' contains an incomplete PiSSA residual pair (both pissa_a and pissa_b are required).");
                }
            }
        }

        if (rank > 0 && MathF.Abs(alpha - _config.Alpha) > 1e-6f)
        {
            _config.Alpha = alpha;
            foreach (var block in _layerBlocks)
            {
                if (block is TransformerBlock tb) tb.UpdateAlpha(alpha);
                else if (block is GdnBlock gb) gb.UpdateAlpha(alpha);
                else if (block is Lfm3ShortConvBlock sc) sc.UpdateAlpha(alpha);
                else if (block is Gemma4DenseBlock g4) g4.UpdateAlpha(alpha);
            }
        }

        GlacierDiagnostics.LogInformation($"[LORA] Successfully loaded {loadedCount}/{tensorCount} adapter tensors across {Math.Min(layerCount, _layerBlocks.Count)} layers (rank={rank}, alpha={alpha}).");
    }

    private Tensor<float>? FindTargetTensor(string name, int dim0, int dim1, out bool needsTranspose, out bool isPissaTensor)
    {
        needsTranspose = false;
        isPissaTensor = false;
        var parts = name.Split('.');
        if (parts.Length >= 5 && parts[0] == "blk" && parts[^1] == "weight" && int.TryParse(parts[1], out int layerIdx) && layerIdx >= 0 && layerIdx < _layerBlocks.Count)
        {
            var block = _layerBlocks[layerIdx];
            string matrix = parts[^2];
            string proj = parts.Length == 5 ? parts[2] : string.Join('.', parts, 2, parts.Length - 4);

            LoraAdapter? adapter = block.FindAdapter(proj);
            if (adapter != null && adapter.IsEnabled)
            {
                Tensor<float>? tensor = matrix switch
                {
                    "lora_a" => adapter.AdapterA,
                    "lora_b" => adapter.AdapterB,
                    "pissa_a" => adapter.EnsurePissaBaseA(),
                    "pissa_b" => adapter.EnsurePissaBaseB(),
                    _ => null
                };
                isPissaTensor = matrix is "pissa_a" or "pissa_b";

                if (tensor != null)
                {
                    if (tensor.Shape[0] == dim0 && tensor.Shape[1] == dim1)
                    {
                        needsTranspose = false;
                        return tensor;
                    }
                    if (tensor.Shape[0] == dim1 && tensor.Shape[1] == dim0)
                    {
                        needsTranspose = true;
                        return tensor;
                    }
                }
            }
        }

        return null;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _gpuEngine?.Dispose();
            foreach (var b in _layerBlocks) b.Dispose();
            _layerBlocks.Clear();
            _blocks.Clear();
            _gdnBlocks.Clear();
            _shortConvBlocks.Clear();
            _gemma4Blocks.Clear();
            _trainableParameters.Clear();
            _gguf.Dispose();
        }
    }
}
