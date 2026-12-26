using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Glacier.Inference.Model;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tune.Config;
using Glacier.Tune.Kernels;

namespace Glacier.Tune.Model;

/// <summary>
/// Per-forward/backward shared KV cache &amp; gradient accumulator for Gemma 4 layers
/// that reuse post-norm/post-RoPE K and post-norm V from an earlier source layer
/// (<c>SharedKvSourceLayerIndex &gt;= 0</c>, e.g., Gemma 4 E4B layers 24..41).
/// </summary>
internal sealed class Gemma4SharedKvContext : IDisposable
{
    private readonly Dictionary<int, (Tensor<float> K, Tensor<float> V)> _cachedKv = [];
    private readonly Dictionary<int, (Tensor<float> DK, Tensor<float> DV)> _gradKv = [];
    private bool _disposed;

    public void StoreKv(int sourceLayerIndex, Tensor<float> k, Tensor<float> v)
    {
        if (_cachedKv.TryGetValue(sourceLayerIndex, out var old))
        {
            old.K.Dispose();
            old.V.Dispose();
        }
        _cachedKv[sourceLayerIndex] = (k.Clone(), v.Clone());
    }

    public bool TryGetKv(int sourceLayerIndex, out Tensor<float> k, out Tensor<float> v)
    {
        if (_cachedKv.TryGetValue(sourceLayerIndex, out var entry))
        {
            k = entry.K;
            v = entry.V;
            return true;
        }
        k = null!;
        v = null!;
        return false;
    }

    public void AccumulateGrad(int sourceLayerIndex, Tensor<float> dK, Tensor<float> dV)
    {
        if (_gradKv.TryGetValue(sourceLayerIndex, out var existing))
        {
            ElementwiseKernels.Add(existing.DK, dK, existing.DK);
            ElementwiseKernels.Add(existing.DV, dV, existing.DV);
        }
        else
        {
            _gradKv[sourceLayerIndex] = (dK.Clone(), dV.Clone());
        }
    }

    public bool TryTakeGrad(int sourceLayerIndex, out Tensor<float> dK, out Tensor<float> dV)
    {
        if (_gradKv.Remove(sourceLayerIndex, out var entry))
        {
            dK = entry.DK;
            dV = entry.DV;
            return true;
        }
        dK = null!;
        dV = null!;
        return false;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var kv in _cachedKv.Values)
        {
            kv.K.Dispose();
            kv.V.Dispose();
        }
        _cachedKv.Clear();
        foreach (var g in _gradKv.Values)
        {
            g.DK.Dispose();
            g.DV.Dispose();
        }
        _gradKv.Clear();
    }
}

/// <summary>
/// Intermediate activations saved for a single Gemma 4 Dense layer during forward pass.
/// </summary>
public sealed class Gemma4DenseActivationState : IDisposable
{
    public Tensor<float>? Norm1X { get; set; }
    public Tensor<float>? Q { get; set; }
    public Tensor<float>? K { get; set; }
    public Tensor<float>? V { get; set; }
    public Tensor<float>? QPreNorm { get; set; }
    public Tensor<float>? KPreNorm { get; set; }
    public Tensor<float>? VPreNorm { get; set; }
    public Tensor<float>? AttnProbs { get; set; }
    public Tensor<float>? AttnOut { get; set; }
    public Tensor<float>? AttnOutPreNorm { get; set; }
    public Tensor<float>? X1 { get; set; }
    public Tensor<float>? Norm2X { get; set; }
    public Tensor<float>? Gate { get; set; }
    public Tensor<float>? Up { get; set; }
    public Tensor<float>? Hidden { get; set; }
    public Tensor<float>? FfnOutPreNorm { get; set; }
    public Tensor<float>? XAfterFfn { get; set; }
    public Tensor<float>? PleGate { get; set; }
    public Tensor<float>? PleAct { get; set; }
    public Tensor<float>? PleOutPreNorm { get; set; }

    public void Dispose()
    {
        Norm1X?.Dispose();
        Q?.Dispose();
        K?.Dispose();
        V?.Dispose();
        QPreNorm?.Dispose();
        KPreNorm?.Dispose();
        VPreNorm?.Dispose();
        AttnProbs?.Dispose();
        AttnOut?.Dispose();
        AttnOutPreNorm?.Dispose();
        X1?.Dispose();
        Norm2X?.Dispose();
        Gate?.Dispose();
        Up?.Dispose();
        Hidden?.Dispose();
        FfnOutPreNorm?.Dispose();
        XAfterFfn?.Dispose();
        PleGate?.Dispose();
        PleAct?.Dispose();
        PleOutPreNorm?.Dispose();
    }
}

/// <summary>
/// Pure-C# Google Gemma 4 Dense (<c>E4B</c>, <c>12B</c>, <c>31B</c>) transformer layer block with zero-copy GGUF base weights,
/// optional CUDA/HIP GPU GEMM acceleration, and exact reverse-mode backpropagation.
/// Supports heterogeneous SWA/Global head dims &amp; KV heads, per-head QK-RMSNorm + unweighted V-RMSNorm,
/// intra-layer K=V sharing (12B/31B global layers), cross-layer KV sharing (E4B layers 24..41),
/// attention scale=1.0, optional attention logit softcapping, GeGLU FFN, sandwich post-norms,
/// Direct Per-Layer Embeddings (PLE), and layer output scaling.
/// </summary>
public sealed unsafe class Gemma4DenseBlock : ITuneBlock
{
    private readonly int _layerIndex;
    private readonly int _hiddenDim;
    private readonly int _ffnDim;
    private readonly int _nHeadsQ;
    private readonly int _nHeadsKv;
    private readonly int _headDim;
    private readonly int _ropeDim;
    private readonly float _ropeFreqBase;
    private readonly float* _ropeFreqs;
    private readonly float _rmsNormEps;
    private readonly int _slidingWindow;
    private readonly float _attentionScale;
    private readonly float _attnLogitSoftcapping;
    private readonly int _sharedKvSourceLayerIndex;
    private readonly bool _isSharedKv;
    private readonly bool _isIntraLayerKvEqual;
    private readonly int _pleDim;
    private readonly LayerWeights _weights;

    private readonly LoraAdapter _qProj;
    private readonly LoraAdapter? _kProj;
    private readonly LoraAdapter? _vProj;
    private readonly LoraAdapter _oProj;
    private readonly LoraAdapter _gateProj;
    private readonly LoraAdapter _upProj;
    private readonly LoraAdapter _downProj;
    private readonly LoraAdapter? _pleInpGateProj;
    private readonly LoraAdapter? _pleProj;

    private readonly List<Tensor<float>> _trainableParameters = [];
    private Glacier.Tune.Gpu.GpuLoraEngine? _gpuEngine;
    private bool _disposed;

    public int LayerIndex => _layerIndex;
    public IReadOnlyList<Tensor<float>> TrainableParameters => _trainableParameters;
    public int SharedKvSourceLayerIndex => _sharedKvSourceLayerIndex;
    public bool IsSharedKv => _isSharedKv;
    public bool IsIntraLayerKvEqual => _isIntraLayerKvEqual;
    public bool HasDirectPle => _pleDim > 0 && _pleInpGateProj != null && _pleProj != null;

    public LoraAdapter QProj => _qProj;
    public LoraAdapter? KProj => _kProj;
    public LoraAdapter? VProj => _vProj;
    public LoraAdapter OProj => _oProj;
    public LoraAdapter GateProj => _gateProj;
    public LoraAdapter UpProj => _upProj;
    public LoraAdapter DownProj => _downProj;
    public LoraAdapter? PleInpGateProj => _pleInpGateProj;
    public LoraAdapter? PleProj => _pleProj;

    internal Tensor<float>? CurrentPleInput { get; set; }
    internal Gemma4SharedKvContext? CurrentSharedKv { get; set; }
    public bool IsSharedKvProvider { get; internal set; }

    public Gemma4DenseBlock(
        int layerIndex,
        LayerWeights weights,
        ModelWeights modelWeights,
        LoraConfig config,
        GpuTarget target = GpuTarget.Auto)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(modelWeights);
        ArgumentNullException.ThrowIfNull(config);

        _layerIndex = layerIndex;
        _weights = weights;
        _hiddenDim = modelWeights.EmbeddingLength;
        _ffnDim = modelWeights.FeedForwardLength;
        _nHeadsQ = modelWeights.HeadCount;
        _headDim = weights.HeadDim > 0 ? weights.HeadDim : modelWeights.HeadDim;
        _rmsNormEps = modelWeights.RmsNormEps;

        bool isSwa = weights.IsSwa && modelWeights.SlidingWindow > 0;
        _slidingWindow = isSwa ? modelWeights.SlidingWindow : 0;
        _ropeFreqBase = isSwa ? modelWeights.RopeFreqBaseSwa : modelWeights.RopeFreqBase;
        _ropeFreqs = isSwa ? null : modelWeights.RopeFreqsWeight;
        int cfgRopeDim = isSwa ? modelWeights.RopeDimensionCountSwa : modelWeights.RopeDimensionCount;
        _ropeDim = (cfgRopeDim > 0 && cfgRopeDim <= _headDim) ? cfgRopeDim : _headDim;

        // Gemma 4 uses attention scale = 1.0 (QK-norm normalizes magnitude)
        _attentionScale = modelWeights.AttentionScale > 0f ? modelWeights.AttentionScale : 1.0f;
        _attnLogitSoftcapping = modelWeights.AttnLogitSoftcapping;

        _isSharedKv = weights.KWeight == null && weights.VWeight == null;
        _sharedKvSourceLayerIndex = _isSharedKv ? weights.SharedKvSourceLayerIndex : -1;
        _isIntraLayerKvEqual = !_isSharedKv && weights.KWeight != null && weights.VWeight == null;

        if (_isSharedKv)
        {
            if (_sharedKvSourceLayerIndex < 0 || _sharedKvSourceLayerIndex >= layerIndex)
            {
                throw new InvalidDataException(
                    $"Gemma 4 layer {layerIndex} has shared KV (missing K/V weights) without a valid prior source layer ({_sharedKvSourceLayerIndex}).");
            }
            _nHeadsKv = modelWeights.Layers[_sharedKvSourceLayerIndex].HeadsKv > 0
                ? modelWeights.Layers[_sharedKvSourceLayerIndex].HeadsKv
                : modelWeights.HeadCountKv;
        }
        else
        {
            _nHeadsKv = weights.HeadsKv > 0 ? weights.HeadsKv : modelWeights.HeadCountKv;
        }

        if (_weights.AttnNormWeight == null || _weights.QWeight == null || _weights.AttnOutWeight == null ||
            _weights.FfnNormWeight == null || _weights.FfnGateWeight == null || _weights.FfnUpWeight == null || _weights.FfnDownWeight == null)
        {
            throw new InvalidDataException($"Missing required Gemma 4 dense attention or FFN base weight tensor(s) on layer {layerIndex}.");
        }

        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;
        int baseSeed = config.Seed ?? 42;

        _qProj = new LoraAdapter(_hiddenDim, qDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 0), target, HasTarget(config, "q_proj", "attn_q"));
        if (!_isSharedKv)
        {
            _kProj = new LoraAdapter(_hiddenDim, kvDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 1), target, HasTarget(config, "k_proj", "attn_k"));
            if (!_isIntraLayerKvEqual)
            {
                _vProj = new LoraAdapter(_hiddenDim, kvDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 2), target, HasTarget(config, "v_proj", "attn_v"));
            }
        }

        _oProj = new LoraAdapter(qDim, _hiddenDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 3), target, HasTarget(config, "o_proj", "attn_output"));
        _gateProj = new LoraAdapter(_hiddenDim, _ffnDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 4), target, HasTarget(config, "gate_proj", "ffn_gate"));
        _upProj = new LoraAdapter(_hiddenDim, _ffnDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 5), target, HasTarget(config, "up_proj", "ffn_up"));
        _downProj = new LoraAdapter(_ffnDim, _hiddenDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 6), target, HasTarget(config, "down_proj", "ffn_down"));

        _pleDim = modelWeights.HasDirectPle && _weights.PleInpGateWeight != null && _weights.PleProjWeight != null
            ? modelWeights.EmbeddingLengthPerLayerInput
            : 0;
        if (_pleDim > 0)
        {
            _pleInpGateProj = new LoraAdapter(_hiddenDim, _pleDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 7), target, HasTarget(config, "ple_inp_gate", "inp_gate"));
            _pleProj = new LoraAdapter(_pleDim, _hiddenDim, config.Rank, config.Alpha, DeriveSeed(baseSeed, layerIndex, 8), target, HasTarget(config, "ple_proj", "proj"));
        }

        if (config.InitMethod == LoraInitMethod.Pissa)
        {
            int iters = config.PissaPowerIterations;
            int over = config.PissaOversampling;
            _qProj.InitializePissa(_weights.QType, _weights.QWeight, DeriveSeed(baseSeed, layerIndex, 100), iters, over);
            _kProj?.InitializePissa(_weights.KType, _weights.KWeight, DeriveSeed(baseSeed, layerIndex, 101), iters, over);
            _vProj?.InitializePissa(_weights.VType, _weights.VWeight, DeriveSeed(baseSeed, layerIndex, 102), iters, over);
            _oProj.InitializePissa(_weights.AttnOutType, _weights.AttnOutWeight, DeriveSeed(baseSeed, layerIndex, 103), iters, over);
            _gateProj.InitializePissa(_weights.FfnGateType, _weights.FfnGateWeight, DeriveSeed(baseSeed, layerIndex, 104), iters, over);
            _upProj.InitializePissa(_weights.FfnUpType, _weights.FfnUpWeight, DeriveSeed(baseSeed, layerIndex, 105), iters, over);
            _downProj.InitializePissa(_weights.FfnDownType, _weights.FfnDownWeight, DeriveSeed(baseSeed, layerIndex, 106), iters, over);
            _pleInpGateProj?.InitializePissa(_weights.PleInpGateType, _weights.PleInpGateWeight, DeriveSeed(baseSeed, layerIndex, 107), iters, over);
            _pleProj?.InitializePissa(_weights.PleProjType, _weights.PleProjWeight, DeriveSeed(baseSeed, layerIndex, 108), iters, over);
        }

        RegisterAdapter(_qProj);
        if (_kProj != null) RegisterAdapter(_kProj);
        if (_vProj != null) RegisterAdapter(_vProj);
        RegisterAdapter(_oProj);
        RegisterAdapter(_gateProj);
        RegisterAdapter(_upProj);
        RegisterAdapter(_downProj);
        if (_pleInpGateProj != null) RegisterAdapter(_pleInpGateProj);
        if (_pleProj != null) RegisterAdapter(_pleProj);
    }

    private static int DeriveSeed(int baseSeed, int layerIndex, int projOrdinal) =>
        unchecked(baseSeed + layerIndex * 1009 + projOrdinal * 9176);

    private static bool HasTarget(LoraConfig config, string canonicalName, string ggufAlias)
    {
        if (config.TargetModules == null || config.TargetModules.Length == 0)
            return true;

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

    private void RegisterAdapter(LoraAdapter lora) => _trainableParameters.AddRange(lora.TrainableParameters);

    public void ConnectGpuWeights(Glacier.Tune.Gpu.GpuLoraEngine engine)
    {
        _gpuEngine = engine;
        _qProj.SetGpuBaseWeights(engine, engine.GetQ(_layerIndex), engine.GetQBias(_layerIndex));
        _kProj?.SetGpuBaseWeights(engine, engine.GetK(_layerIndex), engine.GetKBias(_layerIndex));
        _vProj?.SetGpuBaseWeights(engine, engine.GetV(_layerIndex), engine.GetVBias(_layerIndex));
        _oProj.SetGpuBaseWeights(engine, engine.GetAttnOut(_layerIndex), engine.GetAttnOutBias(_layerIndex));
        _gateProj.SetGpuBaseWeights(engine, engine.GetGate(_layerIndex));
        _upProj.SetGpuBaseWeights(engine, engine.GetUp(_layerIndex));
        _downProj.SetGpuBaseWeights(engine, engine.GetDown(_layerIndex));
        _pleInpGateProj?.SetGpuBaseWeights(engine, engine.GetPleInpGate(_layerIndex));
        _pleProj?.SetGpuBaseWeights(engine, engine.GetPleProj(_layerIndex));
    }

    internal void UpdateAlpha(float alpha)
    {
        _qProj.UpdateAlpha(alpha);
        _kProj?.UpdateAlpha(alpha);
        _vProj?.UpdateAlpha(alpha);
        _oProj.UpdateAlpha(alpha);
        _gateProj.UpdateAlpha(alpha);
        _upProj.UpdateAlpha(alpha);
        _downProj.UpdateAlpha(alpha);
        _pleInpGateProj?.UpdateAlpha(alpha);
        _pleProj?.UpdateAlpha(alpha);
    }

    public LoraAdapter? FindAdapter(string projectionName)
    {
        return projectionName switch
        {
            "attn_q" or "q_proj" => _qProj,
            "attn_k" or "k_proj" => _kProj,
            "attn_v" or "v_proj" => _vProj,
            "attn_output" or "o_proj" => _oProj,
            "ffn_gate" or "gate_proj" => _gateProj,
            "ffn_up" or "up_proj" => _upProj,
            "ffn_down" or "down_proj" => _downProj,
            "inp_gate" or "ple_inp_gate" => _pleInpGateProj,
            "proj" or "ple_proj" => _pleProj,
            _ => null
        };
    }

    public int CountEnabledTensors()
    {
        int count = 0;
        count += TuneBlockSerialization.CountAdapterTensors(_qProj);
        count += TuneBlockSerialization.CountAdapterTensors(_kProj);
        count += TuneBlockSerialization.CountAdapterTensors(_vProj);
        count += TuneBlockSerialization.CountAdapterTensors(_oProj);
        count += TuneBlockSerialization.CountAdapterTensors(_gateProj);
        count += TuneBlockSerialization.CountAdapterTensors(_upProj);
        count += TuneBlockSerialization.CountAdapterTensors(_downProj);
        count += TuneBlockSerialization.CountAdapterTensors(_pleInpGateProj);
        count += TuneBlockSerialization.CountAdapterTensors(_pleProj);
        return count;
    }

    public void WriteAdapterTensors(BinaryWriter bw)
    {
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_q", _qProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_k", _kProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_v", _vProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "attn_output", _oProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_gate", _gateProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_up", _upProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_down", _downProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "inp_gate", _pleInpGateProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "proj", _pleProj);
    }

    public void WriteManifestEntries(StreamWriter writer)
    {
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "q_proj", _qProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "k_proj", _kProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "v_proj", _vProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "o_proj", _oProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "gate_proj", _gateProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "up_proj", _upProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "down_proj", _downProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "inp_gate", _pleInpGateProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "proj", _pleProj);
    }

    Tensor<float> ITuneBlock.Forward(Tensor<float> x, int seqLen, bool saveActivations, out IDisposable? state)
    {
        var output = Forward(x, seqLen, saveActivations, out Gemma4DenseActivationState? gState);
        state = gState;
        return output;
    }

    Tensor<float> ITuneBlock.Backward(Tensor<float> dOutput, IDisposable state, Tensor<float> xInput, int seqLen, AutogradScratchWorkspace? workspace)
    {
        if (state is not Gemma4DenseActivationState gState)
        {
            throw new ArgumentException($"Expected {nameof(Gemma4DenseActivationState)} for layer {_layerIndex}.", nameof(state));
        }
        return Backward(dOutput, gState, xInput, seqLen, workspace);
    }

    public Tensor<float> Forward(Tensor<float> x, int seqLen, bool saveActivations, out Gemma4DenseActivationState? state)
    {
        state = saveActivations ? new Gemma4DenseActivationState() : null;
        int d = _hiddenDim;
        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;

        // 1. Attention Pre-RMSNorm
        var norm1X = new Tensor<float>(seqLen, d);
        using (var wNorm1 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnNormWeight, d), [d]))
        {
            ElementwiseKernels.RMSNorm(x, wNorm1, norm1X, _rmsNormEps);
        }
        if (state != null) state.Norm1X = norm1X;

        // 2. Q, K, V projections
        var q = new Tensor<float>(seqLen, qDim);
        Tensor<float> k;
        Tensor<float> v;
        bool ownsKv = !_isSharedKv;

        if (_isSharedKv)
        {
            _qProj.Forward(_weights.QType, _weights.QWeight, _weights.QBias, norm1X, q, seqLen);

            if (CurrentSharedKv == null || !CurrentSharedKv.TryGetKv(_sharedKvSourceLayerIndex, out k, out v))
            {
                throw new InvalidOperationException(
                    $"Shared KV context missing source layer {_sharedKvSourceLayerIndex} required by Gemma 4 layer {_layerIndex}.");
            }
        }
        else if (_isIntraLayerKvEqual)
        {
            k = new Tensor<float>(seqLen, kvDim);
            Parallel.Invoke(
                () => _qProj.Forward(_weights.QType, _weights.QWeight, _weights.QBias, norm1X, q, seqLen),
                () => _kProj!.Forward(_weights.KType, _weights.KWeight, _weights.KBias, norm1X, k, seqLen)
            );
            // Intra-layer K=V: copy raw un-normalized K before K-norm
            v = k.Clone();
        }
        else
        {
            k = new Tensor<float>(seqLen, kvDim);
            v = new Tensor<float>(seqLen, kvDim);
            var gpu = _gpuEngine;
            if (gpu != null &&
                gpu.SupportsForwardGemm(_weights.QType) &&
                gpu.SupportsForwardGemm(_weights.KType) &&
                gpu.SupportsForwardGemm(_weights.VType))
            {
                gpu.ForwardQKV(_layerIndex, norm1X, q, k, v, _qProj, _kProj!, _vProj!, seqLen);
            }
            else
            {
                Parallel.Invoke(
                    () => _qProj.Forward(_weights.QType, _weights.QWeight, _weights.QBias, norm1X, q, seqLen),
                    () => _kProj!.Forward(_weights.KType, _weights.KWeight, _weights.KBias, norm1X, k, seqLen),
                    () => _vProj!.Forward(_weights.VType, _weights.VWeight, _weights.VBias, norm1X, v, seqLen)
                );
            }
        }

        // 2b. Per-head Q-RMSNorm
        if (_weights.AttnQNormWeight != null)
        {
            if (state != null) state.QPreNorm = q.Clone();
            using var qView = q.Reshape(seqLen * _nHeadsQ, _headDim);
            using var wQNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnQNormWeight, _headDim), [_headDim]);
            ElementwiseKernels.RMSNorm(qView, wQNorm, qView, _rmsNormEps);
        }

        // 2c. Per-head K-RMSNorm + unweighted V-RMSNorm + RoPE
        if (!_isSharedKv)
        {
            if (_weights.AttnKNormWeight != null)
            {
                if (state != null) state.KPreNorm = k.Clone();
                using var kView = k.Reshape(seqLen * _nHeadsKv, _headDim);
                using var wKNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnKNormWeight, _headDim), [_headDim]);
                ElementwiseKernels.RMSNorm(kView, wKNorm, kView, _rmsNormEps);
            }

            if (state != null) state.VPreNorm = v.Clone();
            UnweightedRmsNormForward((float*)v.DataPointer, seqLen * _nHeadsKv, _headDim, _rmsNormEps);

            RoPEKernel.ForwardSequence(
                (float*)q.DataPointer, (float*)k.DataPointer,
                seqLen, _nHeadsQ, _nHeadsKv, _headDim, _ropeFreqBase,
                ropeDim: _ropeDim, ropeFreqs: _ropeFreqs);

            if (IsSharedKvProvider && CurrentSharedKv != null)
            {
                CurrentSharedKv.StoreKv(_layerIndex, k, v);
            }
        }
        else
        {
            // Shared KV: K & V are already normalized + RoPE'd in source layer; only rotate Q
            RoPEKernel.ForwardSequence(
                (float*)q.DataPointer, null,
                seqLen, _nHeadsQ, 0, _headDim, _ropeFreqBase,
                ropeDim: _ropeDim, ropeFreqs: _ropeFreqs);
        }

        // 3. Causal / SWA Attention (Gemma 4 scale=1.0 + optional softcap)
        var attnOut = new Tensor<float>(seqLen, qDim);
        var attnProbs = new Tensor<float>(_nHeadsQ, seqLen, seqLen);
        CausalAttentionKernel.Forward(
            (float*)q.DataPointer, (float*)k.DataPointer, (float*)v.DataPointer,
            (float*)attnOut.DataPointer, (float*)attnProbs.DataPointer,
            seqLen, _nHeadsQ, _nHeadsKv, _headDim,
            slidingWindow: _slidingWindow,
            attentionScale: _attentionScale,
            logitSoftcap: _attnLogitSoftcapping);

        if (state != null)
        {
            state.Q = q;
            state.K = ownsKv ? k : k.Clone();
            state.V = ownsKv ? v : v.Clone();
            state.AttnProbs = attnProbs;
            state.AttnOut = attnOut;
        }
        else
        {
            attnProbs.Dispose();
        }

        // 4. Output projection + optional post_attention_norm + residual
        var projOut = new Tensor<float>(seqLen, d);
        _oProj.Forward(_weights.AttnOutType, _weights.AttnOutWeight, _weights.AttnOutBias, attnOut, projOut, seqLen);

        Tensor<float> x1;
        if (_weights.AttnPostNormWeight != null)
        {
            using var projPost = new Tensor<float>(seqLen, d);
            using (var wPostAttn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnPostNormWeight, d), [d]))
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

        if (!saveActivations)
        {
            norm1X.Dispose();
            q.Dispose();
            if (ownsKv)
            {
                k.Dispose();
                v.Dispose();
            }
            attnOut.Dispose();
        }

        // 5. FFN Pre-RMSNorm
        var norm2X = new Tensor<float>(seqLen, d);
        using (var wNorm2 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnNormWeight, d), [d]))
        {
            ElementwiseKernels.RMSNorm(x1, wNorm2, norm2X, _rmsNormEps);
        }
        if (state != null) state.Norm2X = norm2X;

        // 6. GeGLU FFN (GPU-accelerated base GEMMs via _gateProj/_upProj/_downProj)
        var gate = new Tensor<float>(seqLen, _ffnDim);
        var up = new Tensor<float>(seqLen, _ffnDim);
        var hidden = new Tensor<float>(seqLen, _ffnDim);

        Parallel.Invoke(
            () => _gateProj.Forward(_weights.FfnGateType, _weights.FfnGateWeight, null, norm2X, gate, seqLen),
            () => _upProj.Forward(_weights.FfnUpType, _weights.FfnUpWeight, null, norm2X, up, seqLen)
        );

        GeluGluKernel.Forward(
            (float*)gate.DataPointer, (float*)up.DataPointer,
            (float*)hidden.DataPointer, seqLen * _ffnDim);

        var downOut = new Tensor<float>(seqLen, d);
        _downProj.Forward(_weights.FfnDownType, _weights.FfnDownWeight, null, hidden, downOut, seqLen);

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
            hidden.Dispose();
        }

        // Optional post_ffw_norm + residual
        Tensor<float> xAfterFfn;
        if (_weights.FfnPostNormWeight != null)
        {
            using var downPost = new Tensor<float>(seqLen, d);
            using (var wPostFfn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnPostNormWeight, d), [d]))
            {
                ElementwiseKernels.RMSNorm(downOut, wPostFfn, downPost, _rmsNormEps);
            }
            xAfterFfn = TensorOps.Add(x1, downPost);
            if (state != null) state.FfnOutPreNorm = downOut;
            else downOut.Dispose();
        }
        else
        {
            xAfterFfn = TensorOps.Add(x1, downOut);
            downOut.Dispose();
        }

        if (!saveActivations)
        {
            x1.Dispose();
            norm2X.Dispose();
        }

        // 7. Direct Per-Layer Embedding (PLE) residual injection (Gemma 4 E4B)
        Tensor<float> output;
        if (HasDirectPle)
        {
            var pleLayer = CurrentPleInput ?? throw new InvalidOperationException(
                $"Missing precomputed PLE input for Gemma 4 layer {_layerIndex}.");

            var pleGate = new Tensor<float>(seqLen, _pleDim);
            _pleInpGateProj!.Forward(_weights.PleInpGateType, _weights.PleInpGateWeight, null, xAfterFfn, pleGate, seqLen);

            var pleAct = new Tensor<float>(seqLen, _pleDim);
            GeluGluKernel.Forward(
                (float*)pleGate.DataPointer, (float*)pleLayer.DataPointer,
                (float*)pleAct.DataPointer, seqLen * _pleDim);

            var pleOut = new Tensor<float>(seqLen, d);
            _pleProj!.Forward(_weights.PleProjType, _weights.PleProjWeight, null, pleAct, pleOut, seqLen);

            if (_weights.PlePostNormWeight != null)
            {
                using var plePost = new Tensor<float>(seqLen, d);
                using (var wPlePost = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.PlePostNormWeight, d), [d]))
                {
                    ElementwiseKernels.RMSNorm(pleOut, wPlePost, plePost, _rmsNormEps);
                }
                output = TensorOps.Add(xAfterFfn, plePost);
                if (state != null) state.PleOutPreNorm = pleOut;
                else pleOut.Dispose();
            }
            else
            {
                output = TensorOps.Add(xAfterFfn, pleOut);
                pleOut.Dispose();
            }

            if (state != null)
            {
                state.XAfterFfn = xAfterFfn;
                state.PleGate = pleGate;
                state.PleAct = pleAct;
            }
            else
            {
                xAfterFfn.Dispose();
                pleGate.Dispose();
                pleAct.Dispose();
            }
        }
        else
        {
            output = xAfterFfn;
        }

        // 8. Layer output scalar
        if (_weights.LayerOutputScaleWeight != null)
        {
            float outScale = _weights.LayerOutputScaleWeight[0];
            float* pOut = (float*)output.DataPointer;
            int total = seqLen * d;
            for (int i = 0; i < total; i++)
            {
                pOut[i] *= outScale;
            }
        }

        return output;
    }

    public Tensor<float> Backward(
        Tensor<float> dOutput,
        Gemma4DenseActivationState state,
        Tensor<float> xInput,
        int seqLen,
        AutogradScratchWorkspace? workspace = null)
    {
        int d = _hiddenDim;
        int qDim = _nHeadsQ * _headDim;
        int kvDim = _nHeadsKv * _headDim;

        // -------------------------------------------------------------
        // 0. Layer output scalar backward
        // -------------------------------------------------------------
        Tensor<float>? dScaledOwned = null;
        Tensor<float> dCur = dOutput;
        if (_weights.LayerOutputScaleWeight != null)
        {
            float outScale = _weights.LayerOutputScaleWeight[0];
            dScaledOwned = new Tensor<float>(seqLen, d);
            float* pSrc = (float*)dOutput.DataPointer;
            float* pDst = (float*)dScaledOwned.DataPointer;
            int total = seqLen * d;
            for (int i = 0; i < total; i++)
            {
                pDst[i] = pSrc[i] * outScale;
            }
            dCur = dScaledOwned;
        }

        // -------------------------------------------------------------
        // 1. Direct PLE backward (if enabled)
        // -------------------------------------------------------------
        Tensor<float>? dAfterFfnOwned = null;
        Tensor<float> dAfterFfn = dCur;
        if (HasDirectPle)
        {
            var pleLayer = CurrentPleInput ?? throw new InvalidOperationException(
                $"Missing precomputed PLE input during backward for Gemma 4 layer {_layerIndex}.");

            Tensor<float>? dPlePreOwned = null;
            Tensor<float> dPleOutIn = dCur;
            if (_weights.PlePostNormWeight != null)
            {
                dPlePreOwned = new Tensor<float>(seqLen, d);
                using (var wPlePost = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.PlePostNormWeight, d), [d]))
                {
                    ElementwiseKernels.RMSNormBackward(dCur, state.PleOutPreNorm!, wPlePost, dPlePreOwned, null, _rmsNormEps);
                }
                dPleOutIn = dPlePreOwned;
            }

            using var dPleAct = new Tensor<float>(seqLen, _pleDim);
            _pleProj!.Backward(_weights.PleProjType, _weights.PleProjWeight, dPleOutIn, state.PleAct!, dPleAct);
            dPlePreOwned?.Dispose();

            using var dPleGate = new Tensor<float>(seqLen, _pleDim);
            GeluGluKernel.Backward(
                (float*)dPleAct.DataPointer,
                (float*)state.PleGate!.DataPointer,
                (float*)pleLayer.DataPointer,
                (float*)dPleGate.DataPointer,
                null, // pleLayer is frozen wrt LoRA params
                seqLen * _pleDim);

            using var dX_ple = new Tensor<float>(seqLen, d);
            _pleInpGateProj!.Backward(_weights.PleInpGateType, _weights.PleInpGateWeight, dPleGate, state.XAfterFfn!, dX_ple);

            dAfterFfnOwned = TensorOps.Add(dCur, dX_ple);
            dAfterFfn = dAfterFfnOwned;
        }

        // -------------------------------------------------------------
        // 2. GeGLU FFN backward
        // -------------------------------------------------------------
        Tensor<float>? dDownPreOwned = null;
        Tensor<float> dDownIn = dAfterFfn;
        if (_weights.FfnPostNormWeight != null)
        {
            dDownPreOwned = new Tensor<float>(seqLen, d);
            using (var wPostFfn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnPostNormWeight, d), [d]))
            {
                ElementwiseKernels.RMSNormBackward(dAfterFfn, state.FfnOutPreNorm!, wPostFfn, dDownPreOwned, null, _rmsNormEps);
            }
            dDownIn = dDownPreOwned;
        }

        using var dHidden = new Tensor<float>(seqLen, _ffnDim);
        _downProj.Backward(_weights.FfnDownType, _weights.FfnDownWeight, dDownIn, state.Hidden!, dHidden);
        dDownPreOwned?.Dispose();

        using var dGate = new Tensor<float>(seqLen, _ffnDim);
        using var dUp = new Tensor<float>(seqLen, _ffnDim);
        GeluGluKernel.Backward(
            (float*)dHidden.DataPointer,
            (float*)state.Gate!.DataPointer,
            (float*)state.Up!.DataPointer,
            (float*)dGate.DataPointer,
            (float*)dUp.DataPointer,
            seqLen * _ffnDim);

        using var dNorm2X_Gate = new Tensor<float>(seqLen, d);
        using var dNorm2X_Up = new Tensor<float>(seqLen, d);
        Parallel.Invoke(
            () => _gateProj.Backward(_weights.FfnGateType, _weights.FfnGateWeight, dGate, state.Norm2X!, dNorm2X_Gate),
            () => _upProj.Backward(_weights.FfnUpType, _weights.FfnUpWeight, dUp, state.Norm2X!, dNorm2X_Up)
        );
        using var dNorm2X = new Tensor<float>(seqLen, d);
        ElementwiseKernels.Add(dNorm2X_Gate, dNorm2X_Up, dNorm2X);

        using var dX1_norm = new Tensor<float>(seqLen, d);
        using (var wNorm2 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnNormWeight, d), [d]))
        {
            ElementwiseKernels.RMSNormBackward(dNorm2X, state.X1!, wNorm2, dX1_norm, null, _rmsNormEps);
        }

        var dX1 = TensorOps.Add(dAfterFfn, dX1_norm);
        dAfterFfnOwned?.Dispose();
        dScaledOwned?.Dispose();

        // -------------------------------------------------------------
        // 3. Attention backward
        // -------------------------------------------------------------
        Tensor<float>? dProjPreOwned = null;
        Tensor<float> dOProjIn = dX1;
        if (_weights.AttnPostNormWeight != null)
        {
            dProjPreOwned = new Tensor<float>(seqLen, d);
            using (var wPostAttn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnPostNormWeight, d), [d]))
            {
                ElementwiseKernels.RMSNormBackward(dX1, state.AttnOutPreNorm!, wPostAttn, dProjPreOwned, null, _rmsNormEps);
            }
            dOProjIn = dProjPreOwned;
        }

        using var dAttnOut = new Tensor<float>(seqLen, qDim);
        _oProj.Backward(_weights.AttnOutType, _weights.AttnOutWeight, dOProjIn, state.AttnOut!, dAttnOut);
        dProjPreOwned?.Dispose();

        using var dQ = new Tensor<float>(seqLen, qDim);
        using var dK = new Tensor<float>(seqLen, kvDim);
        using var dV = new Tensor<float>(seqLen, kvDim);

        CausalAttentionKernel.Backward(
            (float*)dAttnOut.DataPointer,
            (float*)state.Q!.DataPointer, (float*)state.K!.DataPointer, (float*)state.V!.DataPointer,
            (float*)state.AttnProbs!.DataPointer,
            (float*)dQ.DataPointer, (float*)dK.DataPointer, (float*)dV.DataPointer,
            seqLen, _nHeadsQ, _nHeadsKv, _headDim,
            slidingWindow: _slidingWindow,
            attentionScale: _attentionScale,
            logitSoftcap: _attnLogitSoftcapping);

        using var dNorm1X = new Tensor<float>(seqLen, d);

        if (_isSharedKv)
        {
            // Propagate dK and dV back to the source KV layer!
            CurrentSharedKv?.AccumulateGrad(_sharedKvSourceLayerIndex, dK, dV);

            // Only Q came from this layer's norm1X
            RoPEKernel.BackwardSequence(
                (float*)dQ.DataPointer, null,
                seqLen, _nHeadsQ, 0, _headDim, _ropeFreqBase,
                ropeDim: _ropeDim, ropeFreqs: _ropeFreqs);

            if (_weights.AttnQNormWeight != null)
            {
                using var dQView = dQ.Reshape(seqLen * _nHeadsQ, _headDim);
                using var qPreView = state.QPreNorm!.Reshape(seqLen * _nHeadsQ, _headDim);
                using var wQNorm = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnQNormWeight, _headDim), [_headDim]);
                ElementwiseKernels.RMSNormBackward(dQView, qPreView, wQNorm, dQView, null, _rmsNormEps);
            }

            _qProj.Backward(_weights.QType, _weights.QWeight, dQ, state.Norm1X!, dNorm1X);
        }
        else
        {
            // Fold in any gradients accumulated from downstream shared-KV consumer layers!
            if (IsSharedKvProvider && CurrentSharedKv != null &&
                CurrentSharedKv.TryTakeGrad(_layerIndex, out var sharedDK, out var sharedDV))
            {
                try
                {
                    ElementwiseKernels.Add(dK, sharedDK, dK);
                    ElementwiseKernels.Add(dV, sharedDV, dV);
                }
                finally
                {
                    sharedDK.Dispose();
                    sharedDV.Dispose();
                }
            }

            // RoPE backward on Q and K
            RoPEKernel.BackwardSequence(
                (float*)dQ.DataPointer, (float*)dK.DataPointer,
                seqLen, _nHeadsQ, _nHeadsKv, _headDim, _ropeFreqBase,
                ropeDim: _ropeDim, ropeFreqs: _ropeFreqs);

            // Per-head Q-norm, K-norm, and unweighted V-norm backward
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

            UnweightedRmsNormBackward((float*)dV.DataPointer, (float*)state.VPreNorm!.DataPointer, seqLen * _nHeadsKv, _headDim, _rmsNormEps);

            if (_isIntraLayerKvEqual)
            {
                // Both K-branch and V-branch originated from _kProj output
                ElementwiseKernels.Add(dK, dV, dK);

                using var dNorm1X_Q = new Tensor<float>(seqLen, d);
                using var dNorm1X_K = new Tensor<float>(seqLen, d);
                Parallel.Invoke(
                    () => _qProj.Backward(_weights.QType, _weights.QWeight, dQ, state.Norm1X!, dNorm1X_Q),
                    () => _kProj!.Backward(_weights.KType, _weights.KWeight, dK, state.Norm1X!, dNorm1X_K)
                );
                ElementwiseKernels.Add(dNorm1X_Q, dNorm1X_K, dNorm1X);
            }
            else
            {
                using var dNorm1X_Q = new Tensor<float>(seqLen, d);
                using var dNorm1X_K = new Tensor<float>(seqLen, d);
                using var dNorm1X_V = new Tensor<float>(seqLen, d);
                Parallel.Invoke(
                    () => _qProj.Backward(_weights.QType, _weights.QWeight, dQ, state.Norm1X!, dNorm1X_Q),
                    () => _kProj!.Backward(_weights.KType, _weights.KWeight, dK, state.Norm1X!, dNorm1X_K),
                    () => _vProj!.Backward(_weights.VType, _weights.VWeight, dV, state.Norm1X!, dNorm1X_V)
                );
                ElementwiseKernels.Add(dNorm1X_Q, dNorm1X_K, dNorm1X);
                ElementwiseKernels.Add(dNorm1X, dNorm1X_V, dNorm1X);
            }
        }

        // Attention Pre-RMSNorm backward + residual
        using var dX_norm = new Tensor<float>(seqLen, d);
        using (var wNorm1 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnNormWeight, d), [d]))
        {
            ElementwiseKernels.RMSNormBackward(dNorm1X, xInput, wNorm1, dX_norm, null, _rmsNormEps);
        }

        var dXInput = TensorOps.Add(dX1, dX_norm);
        dX1.Dispose();
        return dXInput;
    }

    private static void UnweightedRmsNormForward(float* data, int numRows, int dim, float eps)
    {
        float invDim = 1.0f / dim;
        for (int r = 0; r < numRows; r++)
        {
            float* row = data + (long)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; c++)
            {
                double v = row[c];
                ss += v * v;
            }
            float invRms = 1.0f / MathF.Sqrt((float)(ss * invDim) + eps);
            for (int c = 0; c < dim; c++)
            {
                row[c] *= invRms;
            }
        }
    }

    private static void UnweightedRmsNormBackward(float* dYInPlace, float* xPre, int numRows, int dim, float eps)
    {
        float invDim = 1.0f / dim;
        for (int r = 0; r < numRows; r++)
        {
            float* dy = dYInPlace + (long)r * dim;
            float* x = xPre + (long)r * dim;
            double ss = 0.0;
            double dot = 0.0;
            for (int c = 0; c < dim; c++)
            {
                double xv = x[c];
                ss += xv * xv;
                dot += (double)dy[c] * xv;
            }
            float invRms = 1.0f / MathF.Sqrt((float)(ss * invDim) + eps);
            float coeff = (float)(dot * invDim) * invRms * invRms;
            for (int c = 0; c < dim; c++)
            {
                dy[c] = (dy[c] - x[c] * coeff) * invRms;
            }
        }
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _qProj.Dispose();
            _kProj?.Dispose();
            _vProj?.Dispose();
            _oProj.Dispose();
            _gateProj.Dispose();
            _upProj.Dispose();
            _downProj.Dispose();
            _pleInpGateProj?.Dispose();
            _pleProj?.Dispose();
        }
    }
}
