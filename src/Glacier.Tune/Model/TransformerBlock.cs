using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.Inference.Model;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tune.Config;
using Glacier.Tune.Diagnostics;
using Glacier.Tune.Kernels;

namespace Glacier.Tune.Model;

/// <summary>
/// Intermediate activations saved for a single layer during forward pass for backward chain-rule propagation.
/// </summary>
public sealed class BlockActivationState : IDisposable
{
    public Tensor<float>? Norm1X { get; set; }
    public Tensor<float>? Q { get; set; }
    public Tensor<float>? K { get; set; }
    public Tensor<float>? V { get; set; }
    public Tensor<float>? QPreNorm { get; set; }
    public Tensor<float>? KPreNorm { get; set; }
    public Tensor<float>? QGate { get; set; }
    public Tensor<float>? AttnGatePre { get; set; }
    public Tensor<float>? AttnOutPreGate { get; set; }
    public Tensor<float>? AttnProbs { get; set; }
    public Tensor<float>? AttnLse { get; set; }
    public Tensor<float>? AttnOut { get; set; }
    public Tensor<float>? AttnOutPreNorm { get; set; }
    public Tensor<float>? X1 { get; set; }
    public Tensor<float>? Norm2X { get; set; }
    public Tensor<float>? Gate { get; set; }
    public Tensor<float>? Up { get; set; }
    public Tensor<float>? Hidden { get; set; }
    public Tensor<float>? FfnOutPreNorm { get; set; }

    public void Dispose()
    {
        Norm1X?.Dispose();
        Q?.Dispose();
        K?.Dispose();
        V?.Dispose();
        QPreNorm?.Dispose();
        KPreNorm?.Dispose();
        QGate?.Dispose();
        AttnGatePre?.Dispose();
        AttnOutPreGate?.Dispose();
        AttnProbs?.Dispose();
        AttnLse?.Dispose();
        AttnOut?.Dispose();
        AttnOutPreNorm?.Dispose();
        X1?.Dispose();
        Norm2X?.Dispose();
        Gate?.Dispose();
        Up?.Dispose();
        Hidden?.Dispose();
        FfnOutPreNorm?.Dispose();
    }
}

public sealed class ResidentBlockActivationState : IDisposable
{
    public DeviceResidentTensor<float>? Norm1X { get; set; }
    public DeviceResidentTensor<float>? Q { get; set; }
    public DeviceResidentTensor<float>? K { get; set; }
    public DeviceResidentTensor<float>? V { get; set; }
    public DeviceResidentTensor<float>? AttnLse { get; set; }
    public DeviceResidentTensor<float>? AttnOut { get; set; }
    public DeviceResidentTensor<float>? X1 { get; set; }
    public DeviceResidentTensor<float>? Norm2X { get; set; }
    public DeviceResidentTensor<float>? Gate { get; set; }
    public DeviceResidentTensor<float>? Up { get; set; }
    public DeviceResidentTensor<float>? Hidden { get; set; }

    public void Dispose()
    {
        Norm1X?.Dispose();
        Q?.Dispose();
        K?.Dispose();
        V?.Dispose();
        AttnLse?.Dispose();
        AttnOut?.Dispose();
        X1?.Dispose();
        Norm2X?.Dispose();
        Gate?.Dispose();
        Up?.Dispose();
        Hidden?.Dispose();
    }
}

/// <summary>
/// Encapsulates a full causal transformer block with zero-copy GGUF base weights
/// and trainable LoRA adapters on attention and FFN projections.
/// Supports exact forward pass and reverse-mode backpropagation, including Qwen 3.5 full-attention
/// features (Q-Gate, per-head QK-RMSNorm, partial RoPE, and fused QKV fallback).
/// </summary>
public sealed unsafe class TransformerBlock : ITuneBlock
{
    private readonly int _layerIndex;
    private readonly int _hiddenDim;
    private readonly int _ffnDim;
    private readonly int _nHeadsQ;
    private readonly int _nHeadsKv;
    private readonly int _headDim;
    private readonly int _ropeDim;
    private readonly int _slidingWindow;
    private readonly float* _ropeFreqs;
    private readonly float _ropeFreqBase;
    private readonly float _rmsNormEps;
    private readonly LayerWeights _weights;
    private readonly LoraConfig _config;
    private readonly bool _hasFusedUnslicedQkv;

    private readonly LoraAdapter _qProj;
    private readonly LoraAdapter _kProj;
    private readonly LoraAdapter _vProj;
    private readonly LoraAdapter? _qkvProj;
    private readonly LoraAdapter? _attnGateProj;
    private readonly LoraAdapter _oProj;
    private readonly LoraAdapter _gateProj;
    private readonly LoraAdapter _upProj;
    private readonly LoraAdapter _downProj;

    private readonly List<Tensor<float>> _trainableParameters = [];
    private Glacier.Tune.Gpu.GpuLoraEngine? _gpuEngine;
    private bool _disposed;

    public int LayerIndex => _layerIndex;
    public IReadOnlyList<Tensor<float>> TrainableParameters => _trainableParameters;

    public LoraAdapter QProj => _qProj;
    public LoraAdapter KProj => _kProj;
    public LoraAdapter VProj => _vProj;
    public LoraAdapter? QkvProj => _qkvProj;
    public LoraAdapter? AttnGateProj => _attnGateProj;
    public LoraAdapter OProj => _oProj;
    public LoraAdapter GateProj => _gateProj;
    public LoraAdapter UpProj => _upProj;
    public LoraAdapter DownProj => _downProj;

    public TransformerBlock(
        int layerIndex,
        LayerWeights weights,
        int hiddenDim,
        int ffnDim,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float ropeFreqBase,
        float rmsNormEps,
        LoraConfig config,
        GpuTarget target = GpuTarget.Auto,
        int ropeDim = -1,
        float* ropeFreqs = null,
        int slidingWindow = 0)
    {
        _layerIndex = layerIndex;
        _weights = weights;
        _hiddenDim = hiddenDim;
        _ffnDim = ffnDim;
        _nHeadsQ = nHeadsQ;
        _nHeadsKv = nHeadsKv;
        _headDim = headDim;
        _ropeDim = (ropeDim > 0 && ropeDim <= headDim) ? ropeDim : headDim;
        _slidingWindow = Math.Max(0, slidingWindow);
        _ropeFreqs = ropeFreqs;
        _ropeFreqBase = ropeFreqBase;
        _rmsNormEps = rmsNormEps;
        _config = config;

        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int qOutDim = _weights.HasQGate ? 2 * qDim : qDim;
        int baseSeed = config.Seed ?? 42;
        _hasFusedUnslicedQkv = _weights.QWeight == null && _weights.HasFusedQkv && _weights.QkvWeight != null;

        if (_weights.AttnNormWeight == null || _weights.FfnNormWeight == null ||
            _weights.AttnOutWeight == null ||
            _weights.FfnGateWeight == null || _weights.FfnUpWeight == null || _weights.FfnDownWeight == null ||
            (!_hasFusedUnslicedQkv && (_weights.QWeight == null || _weights.KWeight == null || _weights.VWeight == null)))
        {
            throw new InvalidDataException($"Missing required attention or FFN base weight tensor(s) on layer {layerIndex}.");
        }

        // Initialize LoRA adapters wrapping base weights with deterministic per-(layer, projection) seeds
        if (_hasFusedUnslicedQkv)
        {
            _qProj = new LoraAdapter(_hiddenDim, qOutDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 0), target, isEnabled: false);
            _kProj = new LoraAdapter(_hiddenDim, kvDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 1), target, isEnabled: false);
            _vProj = new LoraAdapter(_hiddenDim, kvDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 2), target, isEnabled: false);
            _qkvProj = new LoraAdapter(_hiddenDim, qOutDim + 2 * kvDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 7), target, HasTarget(config, "qkv_proj", "attn_qkv"));
        }
        else
        {
            _qProj = new LoraAdapter(_hiddenDim, qOutDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 0), target, HasTarget(config, "q_proj", "attn_q"));
            _kProj = new LoraAdapter(_hiddenDim, kvDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 1), target, HasTarget(config, "k_proj", "attn_k"));
            _vProj = new LoraAdapter(_hiddenDim, kvDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 2), target, HasTarget(config, "v_proj", "attn_v"));
        }

        if (_weights.AttnGateWeight != null && !_weights.IsGdn)
        {
            int gateOutDim = _weights.AttnGateOutDim > 0 ? _weights.AttnGateOutDim : _nHeadsQ;
            if (gateOutDim != _nHeadsQ)
            {
                throw new NotSupportedException(
                    $"Unsupported attn_gate output dimension {gateOutDim} on layer {layerIndex}; expected per-head scalar gate ({_nHeadsQ}).");
            }
            _attnGateProj = new LoraAdapter(_hiddenDim, _nHeadsQ, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 8), target, HasTarget(config, "attn_gate", "o_gate"));
        }

        _oProj = new LoraAdapter(qDim, _hiddenDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 3), target, HasTarget(config, "o_proj", "attn_output"));

        _gateProj = new LoraAdapter(_hiddenDim, _ffnDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 4), target, HasTarget(config, "gate_proj", "ffn_gate"));
        _upProj = new LoraAdapter(_hiddenDim, _ffnDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 5), target, HasTarget(config, "up_proj", "ffn_up"));
        _downProj = new LoraAdapter(_ffnDim, _hiddenDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 6), target, HasTarget(config, "down_proj", "ffn_down"));

        if (config.InitMethod == LoraInitMethod.Pissa)
        {
            int iters = config.PissaPowerIterations;
            int over = config.PissaOversampling;
            if (_hasFusedUnslicedQkv)
            {
                _qkvProj?.InitializePissa(_weights.QkvType, _weights.QkvWeight, DeriveSeed(baseSeed, layerIndex, 107), iters, over);
            }
            else
            {
                _qProj.InitializePissa(_weights.QType, _weights.QWeight, DeriveSeed(baseSeed, layerIndex, 100), iters, over);
                _kProj.InitializePissa(_weights.KType, _weights.KWeight, DeriveSeed(baseSeed, layerIndex, 101), iters, over);
                _vProj.InitializePissa(_weights.VType, _weights.VWeight, DeriveSeed(baseSeed, layerIndex, 102), iters, over);
            }
            _attnGateProj?.InitializePissa(_weights.AttnGateType, _weights.AttnGateWeight, DeriveSeed(baseSeed, layerIndex, 108), iters, over);
            _oProj.InitializePissa(_weights.AttnOutType, _weights.AttnOutWeight, DeriveSeed(baseSeed, layerIndex, 103), iters, over);
            _gateProj.InitializePissa(_weights.FfnGateType, _weights.FfnGateWeight, DeriveSeed(baseSeed, layerIndex, 104), iters, over);
            _upProj.InitializePissa(_weights.FfnUpType, _weights.FfnUpWeight, DeriveSeed(baseSeed, layerIndex, 105), iters, over);
            _downProj.InitializePissa(_weights.FfnDownType, _weights.FfnDownWeight, DeriveSeed(baseSeed, layerIndex, 106), iters, over);
        }

        RegisterAdapter(_qProj);
        RegisterAdapter(_kProj);
        RegisterAdapter(_vProj);
        if (_qkvProj != null) RegisterAdapter(_qkvProj);
        if (_attnGateProj != null) RegisterAdapter(_attnGateProj);
        RegisterAdapter(_oProj);
        RegisterAdapter(_gateProj);
        RegisterAdapter(_upProj);
        RegisterAdapter(_downProj);
    }

    private static int DeriveSeed(int baseSeed, int layerIndex, int projOrdinal) =>
        unchecked(baseSeed + layerIndex * 1009 + projOrdinal * 9176);

    private static bool HasTarget(LoraConfig config, string canonicalName, string ggufAlias)
    {
        if (config.TargetModules == null || config.TargetModules.Length == 0)
        {
            return true;
        }

        foreach (string module in config.TargetModules)
        {
            if (string.Equals(module, canonicalName, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(module, ggufAlias, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(module, "all", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(module, "all-linear", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private void RegisterAdapter(LoraAdapter lora)
    {
        _trainableParameters.AddRange(lora.TrainableParameters);
    }

    /// <summary>
    /// Binds VRAM pointers for frozen base weights to all LoRA adapters in this block.
    /// </summary>
    public void ConnectGpuWeights(Glacier.Tune.Gpu.GpuLoraEngine engine)
    {
        _gpuEngine = engine;
        _qProj.SetGpuBaseWeights(engine, engine.GetQ(_layerIndex), engine.GetQBias(_layerIndex));
        _kProj.SetGpuBaseWeights(engine, engine.GetK(_layerIndex), engine.GetKBias(_layerIndex));
        _vProj.SetGpuBaseWeights(engine, engine.GetV(_layerIndex), engine.GetVBias(_layerIndex));
        _attnGateProj?.SetGpuBaseWeights(engine, engine.GetAttnGate(_layerIndex));
        _oProj.SetGpuBaseWeights(engine, engine.GetAttnOut(_layerIndex), engine.GetAttnOutBias(_layerIndex));
        _gateProj.SetGpuBaseWeights(engine, engine.GetGate(_layerIndex));
        _upProj.SetGpuBaseWeights(engine, engine.GetUp(_layerIndex));
        _downProj.SetGpuBaseWeights(engine, engine.GetDown(_layerIndex));
    }

    Tensor<float> ITuneBlock.Forward(Tensor<float> x, int seqLen, bool saveActivations, out IDisposable? state)
    {
        var output = Forward(x, seqLen, saveActivations, out BlockActivationState? blockState);
        state = blockState;
        return output;
    }

    Tensor<float> ITuneBlock.Backward(Tensor<float> dOutput, IDisposable state, Tensor<float> xInput, int seqLen, AutogradScratchWorkspace? workspace)
    {
        if (state is not BlockActivationState blockState)
        {
            throw new ArgumentException($"Expected {nameof(BlockActivationState)} for layer {_layerIndex}.", nameof(state));
        }
        return Backward(dOutput, blockState, xInput, seqLen, workspace);
    }

    internal void UpdateAlpha(float alpha)
    {
        _qProj.UpdateAlpha(alpha);
        _kProj.UpdateAlpha(alpha);
        _vProj.UpdateAlpha(alpha);
        _qkvProj?.UpdateAlpha(alpha);
        _attnGateProj?.UpdateAlpha(alpha);
        _oProj.UpdateAlpha(alpha);
        _gateProj.UpdateAlpha(alpha);
        _upProj.UpdateAlpha(alpha);
        _downProj.UpdateAlpha(alpha);
    }

    public LoraAdapter? FindAdapter(string projectionName)
    {
        return projectionName switch
        {
            "attn_q" or "q_proj" => _qProj,
            "attn_k" or "k_proj" => _kProj,
            "attn_v" or "v_proj" => _vProj,
            "attn_qkv" or "qkv_proj" => _qkvProj,
            "attn_gate" or "o_gate" => _attnGateProj,
            "attn_output" or "o_proj" => _oProj,
            "ffn_gate" or "gate_proj" => _gateProj,
            "ffn_up" or "up_proj" => _upProj,
            "ffn_down" or "down_proj" => _downProj,
            _ => null
        };
    }

    public int CountEnabledTensors()
    {
        int count = 0;
        count += TuneBlockSerialization.CountAdapterTensors(_qProj);
        count += TuneBlockSerialization.CountAdapterTensors(_kProj);
        count += TuneBlockSerialization.CountAdapterTensors(_vProj);
        count += TuneBlockSerialization.CountAdapterTensors(_qkvProj);
        count += TuneBlockSerialization.CountAdapterTensors(_attnGateProj);
        count += TuneBlockSerialization.CountAdapterTensors(_oProj);
        count += TuneBlockSerialization.CountAdapterTensors(_gateProj);
        count += TuneBlockSerialization.CountAdapterTensors(_upProj);
        count += TuneBlockSerialization.CountAdapterTensors(_downProj);
        return count;
    }

    public void WriteAdapterTensors(BinaryWriter bw)
    {
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_q", _qProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_k", _kProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_v", _vProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_qkv", _qkvProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_gate", _attnGateProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_output", _oProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_gate", _gateProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_up", _upProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_down", _downProj);
    }

    public void WriteManifestEntries(StreamWriter writer)
    {
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "q_proj", _qProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "k_proj", _kProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "v_proj", _vProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "attn_qkv", _qkvProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "attn_gate", _attnGateProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "o_proj", _oProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "gate_proj", _gateProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "up_proj", _upProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "down_proj", _downProj);
    }

    /// <summary>
    /// Forward pass through the transformer block.
    /// If saveActivations is true, captures intermediate state required for backpropagation.
    /// </summary>
    public Tensor<float> Forward(Tensor<float> x, int seqLen, bool saveActivations, out BlockActivationState? state)
    {
        state = saveActivations ? new BlockActivationState() : null;

        Stopwatch? swDbg = _layerIndex == 0 && saveActivations ? Stopwatch.StartNew() : null;
        long tNorm1 = 0, tQkv = 0, tRope = 0, tAttn = 0, tO = 0, tNorm2 = 0, tDown = 0;

        // 1. Attention Pre-RMSNorm: norm1X = RMSNorm(x, attn_norm)
        var norm1X = new Tensor<float>(seqLen, _hiddenDim);
        using (var wNorm1 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnNormWeight, _hiddenDim), [_hiddenDim]))
        {
            ElementwiseKernels.RMSNorm(x, wNorm1, norm1X, _rmsNormEps);
        }
        if (state != null) state.Norm1X = norm1X;
        if (swDbg is not null) { tNorm1 = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // 2. Linear Projections Q, K, V with base weights + LoRA
        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int qOutDim = _weights.HasQGate ? 2 * qDim : qDim;

        var k = new Tensor<float>(seqLen, kvDim);
        var v = new Tensor<float>(seqLen, kvDim);
        Tensor<float> q;
        Tensor<float>? qGate = null;

        var gpu = _gpuEngine;
        bool canUseGpuQkv = gpu != null &&
                            !_hasFusedUnslicedQkv &&
                            !_weights.HasQGate &&
                            gpu.SupportsForwardGemm(_weights.QType) &&
                            gpu.SupportsForwardGemm(_weights.KType) &&
                            gpu.SupportsForwardGemm(_weights.VType);

        if (_hasFusedUnslicedQkv)
        {
            using var qkv = new Tensor<float>(seqLen, qOutDim + 2 * kvDim);
            _qkvProj!.Forward(_weights.QkvType, _weights.QkvWeight, _weights.QkvBias, norm1X, qkv, seqLen);
            float* pQkv = (float*)qkv.DataPointer;
            int totalCols = qOutDim + 2 * kvDim;

            if (_weights.HasQGate)
            {
                using var qFull = new Tensor<float>(seqLen, qOutDim);
                float* pQFull = (float*)qFull.DataPointer;
                float* pK = (float*)k.DataPointer;
                float* pV = (float*)v.DataPointer;
                for (int t = 0; t < seqLen; t++)
                {
                    float* src = pQkv + (long)t * totalCols;
                    Buffer.MemoryCopy(src, pQFull + (long)t * qOutDim, (ulong)(qOutDim * sizeof(float)), (ulong)(qOutDim * sizeof(float)));
                    Buffer.MemoryCopy(src + qOutDim, pK + (long)t * kvDim, (ulong)(kvDim * sizeof(float)), (ulong)(kvDim * sizeof(float)));
                    Buffer.MemoryCopy(src + qOutDim + kvDim, pV + (long)t * kvDim, (ulong)(kvDim * sizeof(float)), (ulong)(kvDim * sizeof(float)));
                }
                SplitQGate(qFull, seqLen, out q, out qGate);
            }
            else
            {
                q = new Tensor<float>(seqLen, qDim);
                float* pQ = (float*)q.DataPointer;
                float* pK = (float*)k.DataPointer;
                float* pV = (float*)v.DataPointer;
                for (int t = 0; t < seqLen; t++)
                {
                    float* src = pQkv + (long)t * totalCols;
                    Buffer.MemoryCopy(src, pQ + (long)t * qDim, (ulong)(qDim * sizeof(float)), (ulong)(qDim * sizeof(float)));
                    Buffer.MemoryCopy(src + qDim, pK + (long)t * kvDim, (ulong)(kvDim * sizeof(float)), (ulong)(kvDim * sizeof(float)));
                    Buffer.MemoryCopy(src + qDim + kvDim, pV + (long)t * kvDim, (ulong)(kvDim * sizeof(float)), (ulong)(kvDim * sizeof(float)));
                }
            }
        }
        else if (_weights.HasQGate)
        {
            using var qFull = new Tensor<float>(seqLen, qOutDim);
            Parallel.Invoke(
                () => _qProj.Forward(_weights.QType, _weights.QWeight, _weights.QBias, norm1X, qFull, seqLen),
                () => _kProj.Forward(_weights.KType, _weights.KWeight, _weights.KBias, norm1X, k, seqLen),
                () => _vProj.Forward(_weights.VType, _weights.VWeight, _weights.VBias, norm1X, v, seqLen)
            );
            SplitQGate(qFull, seqLen, out q, out qGate);
        }
        else
        {
            q = new Tensor<float>(seqLen, qDim);
            if (canUseGpuQkv)
            {
                gpu!.ForwardQKV(
                    _layerIndex, norm1X, q, k, v, _qProj, _kProj, _vProj, seqLen);
            }
            else
            {
                Parallel.Invoke(
                    () => _qProj.Forward(_weights.QType, _weights.QWeight, _weights.QBias, norm1X, q, seqLen),
                    () => _kProj.Forward(_weights.KType, _weights.KWeight, _weights.KBias, norm1X, k, seqLen),
                    () => _vProj.Forward(_weights.VType, _weights.VWeight, _weights.VBias, norm1X, v, seqLen)
                );
            }
        }
        if (swDbg is not null) { tQkv = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // 2b. Optional per-head Q/K RMSNorm (Qwen 3.5 full-attention layers)
        if (_weights.AttnQNormWeight != null)
        {
            if (state != null) state.QPreNorm = q.Clone();
            using var qView = q.Reshape(seqLen * _nHeadsQ, _headDim);
            using var wQNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnQNormWeight, _headDim), [_headDim]);
            ElementwiseKernels.RMSNorm(qView, wQNorm, qView, _rmsNormEps);
        }

        if (_weights.AttnKNormWeight != null)
        {
            if (state != null) state.KPreNorm = k.Clone();
            using var kView = k.Reshape(seqLen * _nHeadsKv, _headDim);
            using var wKNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnKNormWeight, _headDim), [_headDim]);
            ElementwiseKernels.RMSNorm(kView, wKNorm, kView, _rmsNormEps);
        }

        // 3 & 4. RoPE + Causal Multi-Head GQA Attention (+ optional Q-Gate)
        var attnOut = new Tensor<float>(seqLen, qDim);
        Tensor<float>? attnProbs = null;
        Tensor<float>? attnLse = null;

        bool canUseGpuAttn = gpu != null &&
                             !_weights.HasQGate &&
                             _attnGateProj == null &&
                             _slidingWindow <= 0 &&
                             _weights.AttnQNormWeight == null &&
                             _weights.AttnKNormWeight == null &&
                             _ropeDim == _headDim &&
                             _ropeFreqs == null &&
                             gpu.SupportsAttention(seqLen, _headDim);

        if (canUseGpuAttn)
        {
            attnLse = state != null ? new Tensor<float>(_nHeadsQ, seqLen) : null;
            gpu!.ForwardAttention(
                _layerIndex, q, k, v, attnOut, attnLse,
                seqLen, _nHeadsQ, _nHeadsKv, _headDim, _ropeFreqBase);
        }
        else
        {
            RoPEKernel.ForwardSequence(
                (float*)q.DataPointer, (float*)k.DataPointer,
                seqLen, _nHeadsQ, _nHeadsKv, _headDim, _ropeFreqBase,
                ropeDim: _ropeDim, ropeFreqs: _ropeFreqs);

            attnProbs = new Tensor<float>(_nHeadsQ, seqLen, seqLen);

            if (_weights.HasQGate)
            {
                var attnOutPreGate = new Tensor<float>(seqLen, qDim);
                CausalAttentionKernel.Forward(
                    (float*)q.DataPointer, (float*)k.DataPointer, (float*)v.DataPointer,
                    (float*)attnOutPreGate.DataPointer, (float*)attnProbs.DataPointer,
                    seqLen, _nHeadsQ, _nHeadsKv, _headDim, _slidingWindow);

                float* pPre = (float*)attnOutPreGate.DataPointer;
                float* pGate = (float*)qGate!.DataPointer;
                float* pOut = (float*)attnOut.DataPointer;
                int total = seqLen * qDim;
                for (int j = 0; j < total; j++)
                {
                    float sig = 1.0f / (1.0f + MathF.Exp(-pGate[j]));
                    pOut[j] = pPre[j] * sig;
                }

                if (state != null)
                {
                    state.QGate = qGate;
                    state.AttnOutPreGate = attnOutPreGate;
                }
                else
                {
                    qGate.Dispose();
                    attnOutPreGate.Dispose();
                }
            }
            else if (_attnGateProj != null)
            {
                var attnOutPreGate = new Tensor<float>(seqLen, qDim);
                CausalAttentionKernel.Forward(
                    (float*)q.DataPointer, (float*)k.DataPointer, (float*)v.DataPointer,
                    (float*)attnOutPreGate.DataPointer, (float*)attnProbs.DataPointer,
                    seqLen, _nHeadsQ, _nHeadsKv, _headDim, _slidingWindow);

                var attnGatePre = new Tensor<float>(seqLen, _nHeadsQ);
                _attnGateProj.Forward(_weights.AttnGateType, _weights.AttnGateWeight, null, norm1X, attnGatePre, seqLen);

                float* pPre = (float*)attnOutPreGate.DataPointer;
                float* pGate = (float*)attnGatePre.DataPointer;
                float* pOut = (float*)attnOut.DataPointer;
                for (int t = 0; t < seqLen; t++)
                {
                    for (int h = 0; h < _nHeadsQ; h++)
                    {
                        float sig = 1.0f / (1.0f + MathF.Exp(-pGate[(long)t * _nHeadsQ + h]));
                        long off = ((long)t * _nHeadsQ + h) * _headDim;
                        for (int dIdx = 0; dIdx < _headDim; dIdx++)
                        {
                            pOut[off + dIdx] = pPre[off + dIdx] * sig;
                        }
                    }
                }

                if (state != null)
                {
                    state.AttnGatePre = attnGatePre;
                    state.AttnOutPreGate = attnOutPreGate;
                }
                else
                {
                    attnGatePre.Dispose();
                    attnOutPreGate.Dispose();
                }
            }
            else
            {
                CausalAttentionKernel.Forward(
                    (float*)q.DataPointer, (float*)k.DataPointer, (float*)v.DataPointer,
                    (float*)attnOut.DataPointer, (float*)attnProbs.DataPointer,
                    seqLen, _nHeadsQ, _nHeadsKv, _headDim, _slidingWindow);
            }
        }
        if (swDbg is not null) { tAttn = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        if (state != null)
        {
            state.Q = q;
            state.K = k;
            state.V = v;
            state.AttnProbs = attnProbs;
            state.AttnLse = attnLse;
            state.AttnOut = attnOut;
        }
        else
        {
            attnProbs?.Dispose();
            attnLse?.Dispose();
        }

        // 5. Output projection + optional post_attention_norm + Residual
        var projOut = new Tensor<float>(seqLen, _hiddenDim);
        _oProj.Forward(_weights.AttnOutType, _weights.AttnOutWeight, _weights.AttnOutBias, attnOut, projOut, seqLen);
        Tensor<float> x1;
        if (_weights.AttnPostNormWeight != null)
        {
            using var projPost = new Tensor<float>(seqLen, _hiddenDim);
            using (var wPostAttn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnPostNormWeight, _hiddenDim), [_hiddenDim]))
            {
                ElementwiseKernels.RMSNorm(projOut, wPostAttn, projPost, _rmsNormEps);
            }
            x1 = TensorOps.Add(x, projPost);
            if (state != null) state.AttnOutPreNorm = projOut;
            else projOut.Dispose();
        }
        else
        {
            x1 = TensorOps.Add(x, projOut);
            projOut.Dispose();
        }
        if (state != null) state.X1 = x1;
        if (swDbg is not null) { tO = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        if (!saveActivations)
        {
            norm1X.Dispose();
            q.Dispose();
            k.Dispose();
            v.Dispose();
            attnOut.Dispose();
        }

        // 6. FFN Pre-RMSNorm: norm2X = RMSNorm(x1, ffn_norm)
        var norm2X = new Tensor<float>(seqLen, _hiddenDim);
        using (var wNorm2 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnNormWeight, _hiddenDim), [_hiddenDim]))
        {
            ElementwiseKernels.RMSNorm(x1, wNorm2, norm2X, _rmsNormEps);
        }
        if (state != null) state.Norm2X = norm2X;
        if (swDbg is not null) { tNorm2 = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // 7 & 8. Fused SwiGLU FFN & Down Projection in VRAM / CPU
        var downOut = new Tensor<float>(seqLen, _hiddenDim);
        Tensor<float>? gate = null;
        Tensor<float>? up = null;
        Tensor<float>? hidden = null;

        if (state != null)
        {
            gate = new Tensor<float>(seqLen, _ffnDim);
            up = new Tensor<float>(seqLen, _ffnDim);
            hidden = new Tensor<float>(seqLen, _ffnDim);
            state.Gate = gate;
            state.Up = up;
            state.Hidden = hidden;
        }

        if (gpu != null &&
            gpu.SupportsForwardGemm(_weights.FfnGateType) &&
            gpu.SupportsForwardGemm(_weights.FfnUpType) &&
            gpu.SupportsForwardGemm(_weights.FfnDownType))
        {
            gpu.ForwardFfn(
                _layerIndex, norm2X, gate, up, hidden, downOut,
                _gateProj, _upProj, _downProj, seqLen);
        }
        else
        {
            gate ??= new Tensor<float>(seqLen, _ffnDim);
            up ??= new Tensor<float>(seqLen, _ffnDim);
            hidden ??= new Tensor<float>(seqLen, _ffnDim);

            Parallel.Invoke(
                () => _gateProj.Forward(_weights.FfnGateType, _weights.FfnGateWeight, null, norm2X, gate, seqLen),
                () => _upProj.Forward(_weights.FfnUpType, _weights.FfnUpWeight, null, norm2X, up, seqLen)
            );

            SwiGluKernel.Forward(
                (float*)gate.DataPointer, (float*)up.DataPointer,
                (float*)hidden.DataPointer, seqLen * _ffnDim);

            _downProj.Forward(_weights.FfnDownType, _weights.FfnDownWeight, null, hidden, downOut, seqLen);

            if (state == null)
            {
                gate.Dispose();
                up.Dispose();
                hidden.Dispose();
            }
        }

        Tensor<float> output;
        if (_weights.FfnPostNormWeight != null)
        {
            using var downPost = new Tensor<float>(seqLen, _hiddenDim);
            using (var wPostFfn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnPostNormWeight, _hiddenDim), [_hiddenDim]))
            {
                ElementwiseKernels.RMSNorm(downOut, wPostFfn, downPost, _rmsNormEps);
            }
            output = TensorOps.Add(x1, downPost);
            if (state != null) state.FfnOutPreNorm = downOut;
            else downOut.Dispose();
        }
        else
        {
            output = TensorOps.Add(x1, downOut);
            downOut.Dispose();
        }

        if (swDbg is not null)
        {
            tDown = swDbg.ElapsedMilliseconds;
            GlacierDiagnostics.LogDebug($"[LAYER 0 FWD BREAKDOWN] Norm1: {tNorm1}ms | QKV: {tQkv}ms | RoPE: {tRope}ms | Attn: {tAttn}ms | O: {tO}ms | Norm2: {tNorm2}ms | FFN(Gate/Up/SwiGLU/Down): {tDown}ms");
        }

        if (!saveActivations)
        {
            x1.Dispose();
            norm2X.Dispose();
        }

        return output;
    }

    private void SplitQGate(Tensor<float> qFull, int seqLen, out Tensor<float> q, out Tensor<float> qGate)
    {
        int qDim = _nHeadsQ * _headDim;
        q = new Tensor<float>(seqLen, qDim);
        qGate = new Tensor<float>(seqLen, qDim);
        float* pFull = (float*)qFull.DataPointer;
        float* pQ = (float*)q.DataPointer;
        float* pGate = (float*)qGate.DataPointer;
        ulong headBytes = (ulong)(_headDim * sizeof(float));

        for (int t = 0; t < seqLen; t++)
        {
            for (int h = 0; h < _nHeadsQ; h++)
            {
                float* src = pFull + ((long)t * _nHeadsQ + h) * (2 * _headDim);
                long dstOff = ((long)t * _nHeadsQ + h) * _headDim;
                Buffer.MemoryCopy(src, pQ + dstOff, headBytes, headBytes);
                Buffer.MemoryCopy(src + _headDim, pGate + dstOff, headBytes, headBytes);
            }
        }
    }

    /// <summary>
    /// Executes full reverse-mode backpropagation through the transformer block.
    /// Propagates gradients through frozen base projections and LoRA adapters across
    /// DownProj, SwiGLU, Gate/Up, Norm2, OProj, QGate, CausalAttention, RoPE, QK-Norm, Q/K/V, and Norm1.
    /// Returns dXInput for the preceding layer.
    /// </summary>
    public Tensor<float> Backward(
        Tensor<float> dOutput,
        BlockActivationState state,
        Tensor<float> xInput,
        int seqLen,
        AutogradScratchWorkspace? workspace = null)
    {
        var ws = workspace ?? AutogradScratchWorkspace.GetOrCreate(seqLen, _hiddenDim, _ffnDim, _nHeadsQ, _nHeadsKv, _headDim);

        Stopwatch? swDbg = _layerIndex == 0 ? Stopwatch.StartNew() : null;
        long tDownBwd = 0, tSwigluBwd = 0, tGateUpBwd = 0, tNorm2Bwd = 0, tOBwd = 0, tAttnBwd = 0, tRopeBwd = 0, tQkvBwd = 0, tNorm1Bwd = 0;

        // -------------------------------------------------------------
        // A. FFN Backward Pass
        // -------------------------------------------------------------
        // Optional post_ffw_norm backward -> dDownIn
        Tensor<float>? dDownPreOwned = null;
        Tensor<float> dDownIn = dOutput;
        if (_weights.FfnPostNormWeight != null)
        {
            dDownPreOwned = AutogradScratchWorkspace.Wrap(ws.HiddenScratchA, seqLen, _hiddenDim);
            using (var wPostFfn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnPostNormWeight, _hiddenDim), [_hiddenDim]))
            {
                ElementwiseKernels.RMSNormBackward(dOutput, state.FfnOutPreNorm!, wPostFfn, dDownPreOwned, null, _rmsNormEps);
            }
            dDownIn = dDownPreOwned;
        }

        // Down projection backward: dHidden = dDownIn * (W_down + DeltaW_down)
        using var dHidden = AutogradScratchWorkspace.Wrap(ws.FfnScratchA, seqLen, _ffnDim);
        _downProj.Backward(_weights.FfnDownType, _weights.FfnDownWeight, dDownIn, state.Hidden!, dHidden);
        dDownPreOwned?.Dispose();
        if (swDbg is not null) { tDownBwd = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // SwiGLU backward: dGate, dUp
        using var dGate = AutogradScratchWorkspace.Wrap(ws.FfnScratchB, seqLen, _ffnDim);
        using var dUp = AutogradScratchWorkspace.Wrap(ws.FfnScratchC, seqLen, _ffnDim);
        SwiGluKernel.Backward(
            (float*)dHidden.DataPointer,
            (float*)state.Gate!.DataPointer,
            (float*)state.Up!.DataPointer,
            (float*)dGate.DataPointer,
            (float*)dUp.DataPointer,
            seqLen * _ffnDim);
        if (swDbg is not null) { tSwigluBwd = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // Gate & Up projections backward -> dNorm2X
        using var dNorm2X_Gate = AutogradScratchWorkspace.Wrap(ws.HiddenScratchA, seqLen, _hiddenDim);
        using var dNorm2X_Up = AutogradScratchWorkspace.Wrap(ws.HiddenScratchB, seqLen, _hiddenDim);
        Parallel.Invoke(
            () => _gateProj.Backward(_weights.FfnGateType, _weights.FfnGateWeight, dGate, state.Norm2X!, dNorm2X_Gate),
            () => _upProj.Backward(_weights.FfnUpType, _weights.FfnUpWeight, dUp, state.Norm2X!, dNorm2X_Up)
        );
        using var dNorm2X = AutogradScratchWorkspace.Wrap(ws.HiddenScratchC, seqLen, _hiddenDim);
        ElementwiseKernels.Add(dNorm2X_Gate, dNorm2X_Up, dNorm2X);
        if (swDbg is not null) { tGateUpBwd = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // RMSNorm2 backward -> dX1_norm
        using var dX1_norm = AutogradScratchWorkspace.Wrap(ws.HiddenScratchD, seqLen, _hiddenDim);
        using (var wNorm2 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnNormWeight, _hiddenDim), [_hiddenDim]))
        {
            ElementwiseKernels.RMSNormBackward(dNorm2X, state.X1!, wNorm2, dX1_norm, null, _rmsNormEps);
        }
        if (swDbg is not null) { tNorm2Bwd = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // Residual connection: dX1 = dOutput + dX1_norm
        var dX1 = TensorOps.Add(dOutput, dX1_norm);

        // -------------------------------------------------------------
        // B. Attention Backward Pass
        // -------------------------------------------------------------
        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;

        // Optional post_attention_norm backward -> dOProjIn
        Tensor<float>? dProjPreOwned = null;
        Tensor<float> dOProjIn = dX1;
        if (_weights.AttnPostNormWeight != null)
        {
            dProjPreOwned = AutogradScratchWorkspace.Wrap(ws.HiddenScratchA, seqLen, _hiddenDim);
            using (var wPostAttn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnPostNormWeight, _hiddenDim), [_hiddenDim]))
            {
                ElementwiseKernels.RMSNormBackward(dX1, state.AttnOutPreNorm!, wPostAttn, dProjPreOwned, null, _rmsNormEps);
            }
            dOProjIn = dProjPreOwned;
        }

        // OProj backward: dAttnOut = dOProjIn * (W_o + DeltaW_o)
        using var dAttnOut = AutogradScratchWorkspace.Wrap(ws.QDimScratchA, seqLen, qDim);
        _oProj.Backward(_weights.AttnOutType, _weights.AttnOutWeight, dOProjIn, state.AttnOut!, dAttnOut);
        dProjPreOwned?.Dispose();
        if (swDbg is not null) { tOBwd = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        Tensor<float>? dQGate = null;
        Tensor<float>? dAttnGatePre = null;
        if (_weights.HasQGate)
        {
            dQGate = new Tensor<float>(seqLen, qDim);
            float* pDAttnOut = (float*)dAttnOut.DataPointer;
            float* pPre = (float*)state.AttnOutPreGate!.DataPointer;
            float* pGate = (float*)state.QGate!.DataPointer;
            float* pDQGate = (float*)dQGate.DataPointer;
            int total = seqLen * qDim;
            for (int j = 0; j < total; j++)
            {
                float sig = 1.0f / (1.0f + MathF.Exp(-pGate[j]));
                float dy = pDAttnOut[j];
                pDQGate[j] = dy * pPre[j] * sig * (1.0f - sig);
                pDAttnOut[j] = dy * sig;
            }
        }
        else if (_attnGateProj != null)
        {
            dAttnGatePre = new Tensor<float>(seqLen, _nHeadsQ);
            float* pDAttnOut = (float*)dAttnOut.DataPointer;
            float* pPre = (float*)state.AttnOutPreGate!.DataPointer;
            float* pGate = (float*)state.AttnGatePre!.DataPointer;
            float* pDGate = (float*)dAttnGatePre.DataPointer;
            for (int t = 0; t < seqLen; t++)
            {
                for (int h = 0; h < _nHeadsQ; h++)
                {
                    float sig = 1.0f / (1.0f + MathF.Exp(-pGate[(long)t * _nHeadsQ + h]));
                    long off = ((long)t * _nHeadsQ + h) * _headDim;
                    float dot = 0f;
                    for (int dIdx = 0; dIdx < _headDim; dIdx++)
                    {
                        float dy = pDAttnOut[off + dIdx];
                        dot += dy * pPre[off + dIdx];
                        pDAttnOut[off + dIdx] = dy * sig;
                    }
                    pDGate[(long)t * _nHeadsQ + h] = dot * sig * (1.0f - sig);
                }
            }
        }

        // Causal Attention & RoPE backward -> dQ, dK, dV
        using var dQ = AutogradScratchWorkspace.Wrap(ws.QDimScratchB, seqLen, qDim);
        using var dK = AutogradScratchWorkspace.Wrap(ws.KvDimScratchA, seqLen, kvDim);
        using var dV = AutogradScratchWorkspace.Wrap(ws.KvDimScratchB, seqLen, kvDim);

        bool canUseGpuAttn = _gpuEngine != null &&
                             !_weights.HasQGate &&
                             _attnGateProj == null &&
                             _slidingWindow <= 0 &&
                             _weights.AttnQNormWeight == null &&
                             _weights.AttnKNormWeight == null &&
                             _ropeDim == _headDim &&
                             _ropeFreqs == null &&
                             state.AttnLse != null &&
                             _gpuEngine.SupportsAttention(seqLen, _headDim);

        if (canUseGpuAttn)
        {
            _gpuEngine!.BackwardAttention(
                _layerIndex, dAttnOut, state.AttnOut!,
                state.Q!, state.K!, state.V!, state.AttnLse!,
                dQ, dK, dV,
                seqLen, _nHeadsQ, _nHeadsKv, _headDim, _ropeFreqBase);
        }
        else
        {
            CausalAttentionKernel.Backward(
                (float*)dAttnOut.DataPointer,
                (float*)state.Q!.DataPointer, (float*)state.K!.DataPointer, (float*)state.V!.DataPointer,
                (float*)state.AttnProbs!.DataPointer,
                (float*)dQ.DataPointer, (float*)dK.DataPointer, (float*)dV.DataPointer,
                seqLen, _nHeadsQ, _nHeadsKv, _headDim, _slidingWindow);

            RoPEKernel.BackwardSequence(
                (float*)dQ.DataPointer, (float*)dK.DataPointer,
                seqLen, _nHeadsQ, _nHeadsKv, _headDim, _ropeFreqBase,
                ropeDim: _ropeDim, ropeFreqs: _ropeFreqs);
        }
        if (swDbg is not null) { tAttnBwd = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // Per-head QK-RMSNorm backward
        if (_weights.AttnQNormWeight != null)
        {
            using var dQView = dQ.Reshape(seqLen * _nHeadsQ, _headDim);
            using var qPreView = state.QPreNorm!.Reshape(seqLen * _nHeadsQ, _headDim);
            using var wQNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnQNormWeight, _headDim), [_headDim]);
            ElementwiseKernels.RMSNormBackward(dQView, qPreView, wQNorm, dQView, null, _rmsNormEps);
        }

        if (_weights.AttnKNormWeight != null)
        {
            using var dKView = dK.Reshape(seqLen * _nHeadsKv, _headDim);
            using var kPreView = state.KPreNorm!.Reshape(seqLen * _nHeadsKv, _headDim);
            using var wKNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnKNormWeight, _headDim), [_headDim]);
            ElementwiseKernels.RMSNormBackward(dKView, kPreView, wKNorm, dKView, null, _rmsNormEps);
        }

        // Re-interleave dQ and dQGate when HasQGate
        Tensor<float>? dQFull = null;
        if (_weights.HasQGate)
        {
            dQFull = new Tensor<float>(seqLen, 2 * qDim);
            float* pDQFull = (float*)dQFull.DataPointer;
            float* pDQ = (float*)dQ.DataPointer;
            float* pDQGate = (float*)dQGate!.DataPointer;
            ulong headBytes = (ulong)(_headDim * sizeof(float));

            for (int t = 0; t < seqLen; t++)
            {
                for (int h = 0; h < _nHeadsQ; h++)
                {
                    long srcOff = ((long)t * _nHeadsQ + h) * _headDim;
                    float* dst = pDQFull + ((long)t * _nHeadsQ + h) * (2 * _headDim);
                    Buffer.MemoryCopy(pDQ + srcOff, dst, headBytes, headBytes);
                    Buffer.MemoryCopy(pDQGate + srcOff, dst + _headDim, headBytes, headBytes);
                }
            }
            dQGate.Dispose();
        }

        // Q, K, V projections backward -> dNorm1X
        using var dNorm1X = AutogradScratchWorkspace.Wrap(ws.HiddenScratchD, seqLen, _hiddenDim);
        Tensor<float> dQTarget = dQFull ?? dQ;

        if (_hasFusedUnslicedQkv)
        {
            int qOutDim = _weights.HasQGate ? 2 * qDim : qDim;
            int totalCols = qOutDim + 2 * kvDim;
            using var dQkv = new Tensor<float>(seqLen, totalCols);
            float* pDQkv = (float*)dQkv.DataPointer;
            float* pDQT = (float*)dQTarget.DataPointer;
            float* pDK = (float*)dK.DataPointer;
            float* pDV = (float*)dV.DataPointer;
            for (int t = 0; t < seqLen; t++)
            {
                float* dst = pDQkv + (long)t * totalCols;
                Buffer.MemoryCopy(pDQT + (long)t * qOutDim, dst, (ulong)(qOutDim * sizeof(float)), (ulong)(qOutDim * sizeof(float)));
                Buffer.MemoryCopy(pDK + (long)t * kvDim, dst + qOutDim, (ulong)(kvDim * sizeof(float)), (ulong)(kvDim * sizeof(float)));
                Buffer.MemoryCopy(pDV + (long)t * kvDim, dst + qOutDim + kvDim, (ulong)(kvDim * sizeof(float)), (ulong)(kvDim * sizeof(float)));
            }
            _qkvProj!.Backward(_weights.QkvType, _weights.QkvWeight, dQkv, state.Norm1X!, dNorm1X);
        }
        else
        {
            using var dNorm1X_Q = AutogradScratchWorkspace.Wrap(ws.HiddenScratchA, seqLen, _hiddenDim);
            using var dNorm1X_K = AutogradScratchWorkspace.Wrap(ws.HiddenScratchB, seqLen, _hiddenDim);
            using var dNorm1X_V = AutogradScratchWorkspace.Wrap(ws.HiddenScratchC, seqLen, _hiddenDim);
            Parallel.Invoke(
                () => _qProj.Backward(_weights.QType, _weights.QWeight, dQTarget, state.Norm1X!, dNorm1X_Q),
                () => _kProj.Backward(_weights.KType, _weights.KWeight, dK, state.Norm1X!, dNorm1X_K),
                () => _vProj.Backward(_weights.VType, _weights.VWeight, dV, state.Norm1X!, dNorm1X_V)
            );
            ElementwiseKernels.Add(dNorm1X_Q, dNorm1X_K, dNorm1X);
            ElementwiseKernels.Add(dNorm1X, dNorm1X_V, dNorm1X);
        }
        dQFull?.Dispose();
        if (_attnGateProj != null && dAttnGatePre != null)
        {
            using var dNorm1X_AttnGate = AutogradScratchWorkspace.Wrap(ws.HiddenScratchA, seqLen, _hiddenDim);
            _attnGateProj.Backward(_weights.AttnGateType, _weights.AttnGateWeight, dAttnGatePre, state.Norm1X!, dNorm1X_AttnGate);
            ElementwiseKernels.Add(dNorm1X, dNorm1X_AttnGate, dNorm1X);
            dAttnGatePre.Dispose();
        }
        if (swDbg is not null) { tQkvBwd = swDbg.ElapsedMilliseconds; swDbg.Restart(); }

        // RMSNorm1 backward -> dX_norm
        using var dX_norm = AutogradScratchWorkspace.Wrap(ws.HiddenScratchE, seqLen, _hiddenDim);
        using (var wNorm1 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnNormWeight, _hiddenDim), [_hiddenDim]))
        {
            ElementwiseKernels.RMSNormBackward(dNorm1X, xInput, wNorm1, dX_norm, null, _rmsNormEps);
        }
        if (swDbg is not null)
        {
            tNorm1Bwd = swDbg.ElapsedMilliseconds;
            GlacierDiagnostics.LogDebug($"[LAYER 0 BWD BREAKDOWN] Down: {tDownBwd}ms | SwiGLU: {tSwigluBwd}ms | GateUp: {tGateUpBwd}ms | Norm2: {tNorm2Bwd}ms | O: {tOBwd}ms | Attn: {tAttnBwd}ms | RoPE: {tRopeBwd}ms | QKV: {tQkvBwd}ms | Norm1: {tNorm1Bwd}ms");
        }

        // Residual connection: dXInput = dX1 + dX_norm
        var dXInput = TensorOps.Add(dX1, dX_norm);
        dX1.Dispose();

        return dXInput;
    }

    public bool SupportsFullResidentGpu(int seqLen)
    {
        var gpu = _gpuEngine;
        if (gpu == null) return false;
        if (_hasFusedUnslicedQkv || _weights.HasQGate || _attnGateProj != null || _slidingWindow > 0 ||
            _weights.AttnQNormWeight != null || _weights.AttnKNormWeight != null ||
            _weights.AttnPostNormWeight != null || _weights.FfnPostNormWeight != null)
            return false;
        if (_ropeDim != _headDim || _ropeFreqs != null)
            return false;
        if (!gpu.SupportsAttention(seqLen, _headDim))
            return false;
        if (gpu.GetAttnNorm(_layerIndex) == IntPtr.Zero || gpu.GetFfnNorm(_layerIndex) == IntPtr.Zero)
            return false;

        return gpu.SupportsForwardGemm(_weights.QType) && gpu.SupportsBackwardGemm(_weights.QType) &&
               gpu.SupportsForwardGemm(_weights.KType) && gpu.SupportsBackwardGemm(_weights.KType) &&
               gpu.SupportsForwardGemm(_weights.VType) && gpu.SupportsBackwardGemm(_weights.VType) &&
               gpu.SupportsForwardGemm(_weights.AttnOutType) && gpu.SupportsBackwardGemm(_weights.AttnOutType) &&
               gpu.SupportsForwardGemm(_weights.FfnGateType) && gpu.SupportsBackwardGemm(_weights.FfnGateType) &&
               gpu.SupportsForwardGemm(_weights.FfnUpType) && gpu.SupportsBackwardGemm(_weights.FfnUpType) &&
               gpu.SupportsForwardGemm(_weights.FfnDownType) && gpu.SupportsBackwardGemm(_weights.FfnDownType);
    }

    public DeviceResidentTensor<float> ForwardResident(
        Glacier.Tune.Gpu.GpuLoraEngine gpu,
        DeviceResidentTensor<float> x,
        int seqLen,
        bool saveActivations,
        out ResidentBlockActivationState? state)
    {
        state = saveActivations ? new ResidentBlockActivationState() : null;
        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        float attnScale = 1.0f / MathF.Sqrt(_headDim);

        try
        {
            var norm1X = gpu.AllocateResident(seqLen, _hiddenDim);
            gpu.LaunchRmsNormBatch(x.DevicePointer, gpu.GetAttnNorm(_layerIndex), norm1X.DevicePointer, seqLen, _hiddenDim, _rmsNormEps);
            if (state != null) state.Norm1X = norm1X;

            var q = gpu.AllocateResident(seqLen, qDim);
            var k = gpu.AllocateResident(seqLen, kvDim);
            var v = gpu.AllocateResident(seqLen, kvDim);
            _qProj.ForwardResident(gpu, _weights.QType, norm1X, q, seqLen);
            _kProj.ForwardResident(gpu, _weights.KType, norm1X, k, seqLen);
            _vProj.ForwardResident(gpu, _weights.VType, norm1X, v, seqLen);

            gpu.LaunchRopeBatch(q.DevicePointer, k.DevicePointer, _nHeadsQ, _nHeadsKv, _headDim, seqLen, _ropeFreqBase, 1.0f);

            var attnOut = gpu.AllocateResident(seqLen, qDim);
            var attnLse = gpu.AllocateResident(_nHeadsQ, seqLen);
            gpu.LaunchAttnTrainFwd(q.DevicePointer, k.DevicePointer, v.DevicePointer, attnOut.DevicePointer, attnLse.DevicePointer, seqLen, _nHeadsQ, _nHeadsKv, _headDim, attnScale);

            if (state != null)
            {
                state.Q = q;
                state.K = k;
                state.V = v;
                state.AttnOut = attnOut;
                state.AttnLse = attnLse;
            }
            else
            {
                norm1X.Dispose();
                q.Dispose();
                k.Dispose();
                v.Dispose();
                attnLse.Dispose();
            }

            var x1 = gpu.AllocateResident(seqLen, _hiddenDim);
            _oProj.ForwardResident(gpu, _weights.AttnOutType, attnOut, x1, seqLen);
            gpu.LaunchVecAdd(x1.DevicePointer, x.DevicePointer, seqLen * _hiddenDim);
            if (state != null)
            {
                state.X1 = x1;
            }
            else
            {
                attnOut.Dispose();
            }

            var norm2X = gpu.AllocateResident(seqLen, _hiddenDim);
            gpu.LaunchRmsNormBatch(x1.DevicePointer, gpu.GetFfnNorm(_layerIndex), norm2X.DevicePointer, seqLen, _hiddenDim, _rmsNormEps);
            if (state != null) state.Norm2X = norm2X;

            var gate = gpu.AllocateResident(seqLen, _ffnDim);
            var up = gpu.AllocateResident(seqLen, _ffnDim);
            var hidden = gpu.AllocateResident(seqLen, _ffnDim);
            _gateProj.ForwardResident(gpu, _weights.FfnGateType, norm2X, gate, seqLen);
            _upProj.ForwardResident(gpu, _weights.FfnUpType, norm2X, up, seqLen);
            gpu.LaunchSwiglu(hidden.DevicePointer, gate.DevicePointer, up.DevicePointer, seqLen * _ffnDim);

            if (state != null)
            {
                state.Gate = gate;
                state.Up = up;
                state.Hidden = hidden;
            }
            else
            {
                gate.Dispose();
                up.Dispose();
                norm2X.Dispose();
            }

            var output = gpu.AllocateResident(seqLen, _hiddenDim);
            _downProj.ForwardResident(gpu, _weights.FfnDownType, hidden, output, seqLen);
            gpu.LaunchVecAdd(output.DevicePointer, x1.DevicePointer, seqLen * _hiddenDim);

            if (state == null)
            {
                hidden.Dispose();
                x1.Dispose();
            }

            return output;
        }
        catch
        {
            state?.Dispose();
            state = null;
            throw;
        }
    }

    public DeviceResidentTensor<float> BackwardResident(
        Glacier.Tune.Gpu.GpuLoraEngine gpu,
        DeviceResidentTensor<float> dOutput,
        ResidentBlockActivationState state,
        DeviceResidentTensor<float> xInput,
        int seqLen)
    {
        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        float attnScale = 1.0f / MathF.Sqrt(_headDim);

        using var dHidden = gpu.AllocateResident(seqLen, _ffnDim);
        gpu.ZeroResident(dHidden);
        _downProj.BackwardResident(gpu, _weights.FfnDownType, dOutput, state.Hidden!, dHidden, seqLen);

        using var dGate = gpu.AllocateResident(seqLen, _ffnDim);
        using var dUp = gpu.AllocateResident(seqLen, _ffnDim);
        gpu.LaunchSwigluBwd(dHidden.DevicePointer, state.Gate!.DevicePointer, state.Up!.DevicePointer, dGate.DevicePointer, dUp.DevicePointer, seqLen * _ffnDim);

        using var dNorm2X = gpu.AllocateResident(seqLen, _hiddenDim);
        gpu.ZeroResident(dNorm2X);
        _gateProj.BackwardResident(gpu, _weights.FfnGateType, dGate, state.Norm2X!, dNorm2X, seqLen);
        _upProj.BackwardResident(gpu, _weights.FfnUpType, dUp, state.Norm2X!, dNorm2X, seqLen);

        using var dX1Norm = gpu.AllocateResident(seqLen, _hiddenDim);
        gpu.LaunchRmsNormBwd(dNorm2X.DevicePointer, state.X1!.DevicePointer, gpu.GetFfnNorm(_layerIndex), dX1Norm.DevicePointer, seqLen, _hiddenDim, _rmsNormEps);

        using var dX1 = gpu.AllocateResident(seqLen, _hiddenDim);
        gpu.LaunchResAddOut(dX1.DevicePointer, dOutput.DevicePointer, dX1Norm.DevicePointer, seqLen * _hiddenDim);

        using var dAttnOut = gpu.AllocateResident(seqLen, qDim);
        gpu.ZeroResident(dAttnOut);
        _oProj.BackwardResident(gpu, _weights.AttnOutType, dX1, state.AttnOut!, dAttnOut, seqLen);

        using var dQ = gpu.AllocateResident(seqLen, qDim);
        using var dK = gpu.AllocateResident(seqLen, kvDim);
        using var dV = gpu.AllocateResident(seqLen, kvDim);
        gpu.LaunchAttnTrainBwd(
            dAttnOut.DevicePointer, state.AttnOut!.DevicePointer,
            state.Q!.DevicePointer, state.K!.DevicePointer, state.V!.DevicePointer, state.AttnLse!.DevicePointer,
            dQ.DevicePointer, dK.DevicePointer, dV.DevicePointer,
            seqLen, _nHeadsQ, _nHeadsKv, _headDim, attnScale);
        gpu.LaunchRopeBatch(dQ.DevicePointer, dK.DevicePointer, _nHeadsQ, _nHeadsKv, _headDim, seqLen, _ropeFreqBase, -1.0f);

        using var dNorm1X = gpu.AllocateResident(seqLen, _hiddenDim);
        gpu.ZeroResident(dNorm1X);
        _qProj.BackwardResident(gpu, _weights.QType, dQ, state.Norm1X!, dNorm1X, seqLen);
        _kProj.BackwardResident(gpu, _weights.KType, dK, state.Norm1X!, dNorm1X, seqLen);
        _vProj.BackwardResident(gpu, _weights.VType, dV, state.Norm1X!, dNorm1X, seqLen);

        using var dXNorm = gpu.AllocateResident(seqLen, _hiddenDim);
        gpu.LaunchRmsNormBwd(dNorm1X.DevicePointer, xInput.DevicePointer, gpu.GetAttnNorm(_layerIndex), dXNorm.DevicePointer, seqLen, _hiddenDim, _rmsNormEps);

        var dXInput = gpu.AllocateResident(seqLen, _hiddenDim);
        gpu.LaunchResAddOut(dXInput.DevicePointer, dX1.DevicePointer, dXNorm.DevicePointer, seqLen * _hiddenDim);
        return dXInput;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _qProj.Dispose();
            _kProj.Dispose();
            _vProj.Dispose();
            _qkvProj?.Dispose();
            _attnGateProj?.Dispose();
            _oProj.Dispose();
            _gateProj.Dispose();
            _upProj.Dispose();
            _downProj.Dispose();
        }
    }
}
