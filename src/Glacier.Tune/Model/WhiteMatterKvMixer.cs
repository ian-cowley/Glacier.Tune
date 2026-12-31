using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.Tensor.Core;
using Glacier.Tune.Kernels;

namespace Glacier.Tune.Model;

/// <summary>
/// Iteration schedule for <see cref="WhiteMatterKvMixer"/> all-to-all cross-layer KV mixing.
/// </summary>
public enum WhiteMatterIterationMode
{
    /// <summary>
    /// Parallel Jacobi cyclic iteration (Zhang &amp; Ren): cycle 0 uses causal-depth sources (<c>j &lt;= l</c>),
    /// and cycles <c>c &gt;= 1</c> read the full previous-cycle bank (<c>0..L-1</c>) so all layers remain
    /// parallelizable during training and prefill.
    /// </summary>
    JacobiParallel = 0,

    /// <summary>
    /// Gauss-Seidel cyclic iteration: layer <c>l</c> reads fresh current-cycle sources for <c>j &lt;= l</c>
    /// and previous-cycle sources for deeper layers <c>j &gt; l</c>.
    /// </summary>
    GaussSeidelCyclic = 1
}

/// <summary>
/// Configuration for <see cref="WhiteMatterKvMixer"/> (FUTURE_RESEARCH Item 3.1:
/// WhiteMatter All-to-All Cross-Layer Connections via KV Source Mixing).
/// </summary>
public sealed class WhiteMatterConfig
{
    /// <summary>Number of transformer layers participating in the all-to-all KV bank.</summary>
    public int LayerCount { get; set; }

    /// <summary>Number of cyclic refinement passes (<c>&gt;= 1</c>; <c>2</c> enables deeper-to-shallower flow).</summary>
    public int Cycles { get; set; } = 2;

    /// <summary>Softmax temperature <c>tau &gt; 0</c> for convex KV source weights.</summary>
    public float Temperature { get; set; } = 1.0f;

    /// <summary>
    /// Initial diagonal logit advantage on self-layer (<c>j == l</c>) so step-0 starts near standard
    /// single-layer attention and smoothly learns cross-layer KV routing.
    /// </summary>
    public float DiagonalInitBias { get; set; } = 2.0f;

    /// <summary>Cyclic iteration mode for resolving deeper-layer (<c>j &gt; l</c>) dependencies.</summary>
    public WhiteMatterIterationMode IterationMode { get; set; } = WhiteMatterIterationMode.JacobiParallel;

    /// <summary>
    /// Optional per-KV-head mixing granularity (<c>1</c> = layer-shared convex weights across KV heads;
    /// <c>&gt; 1</c> = independent learned depth routing per KV head).
    /// </summary>
    public int HeadGroups { get; set; } = 1;

    public void Validate()
    {
        if (LayerCount <= 0 || LayerCount > LoraBinaryFormat.MaxLayerCount)
            throw new ArgumentOutOfRangeException(nameof(LayerCount), $"LayerCount must be in 1..{LoraBinaryFormat.MaxLayerCount}.");
        if (Cycles <= 0 || Cycles > 16)
            throw new ArgumentOutOfRangeException(nameof(Cycles), "Cycles must be in 1..16.");
        if (!float.IsFinite(Temperature) || Temperature <= 0f)
            throw new ArgumentOutOfRangeException(nameof(Temperature), "Temperature must be finite and positive.");
        if (!float.IsFinite(DiagonalInitBias))
            throw new ArgumentOutOfRangeException(nameof(DiagonalInitBias), "DiagonalInitBias must be finite.");
        if (HeadGroups <= 0 || HeadGroups > 512)
            throw new ArgumentOutOfRangeException(nameof(HeadGroups), "HeadGroups must be in 1..512.");
        if (!Enum.IsDefined(IterationMode))
            throw new ArgumentOutOfRangeException(nameof(IterationMode), $"Unsupported IterationMode: {IterationMode}.");
    }
}

/// <summary>
/// Saved forward state for a single layer's WhiteMatter KV mixing step, required for exact backpropagation.
/// </summary>
public sealed class WhiteMatterMixState : IDisposable
{
    public int TargetLayer { get; }
    public int Cycle { get; }
    public int ActiveSourceCount { get; }
    public int HeadGroups { get; }
    public float[] KeyWeights { get; }
    public float[] ValueWeights { get; }
    public Tensor<float>[] SourceKeysSnapshot { get; }
    public Tensor<float>[] SourceValuesSnapshot { get; }
    private bool _disposed;

    internal WhiteMatterMixState(
        int targetLayer,
        int cycle,
        int activeSourceCount,
        int headGroups,
        float[] keyWeights,
        float[] valueWeights,
        Tensor<float>[] sourceKeysSnapshot,
        Tensor<float>[] sourceValuesSnapshot)
    {
        TargetLayer = targetLayer;
        Cycle = cycle;
        ActiveSourceCount = activeSourceCount;
        HeadGroups = headGroups;
        KeyWeights = keyWeights;
        ValueWeights = valueWeights;
        SourceKeysSnapshot = sourceKeysSnapshot;
        SourceValuesSnapshot = sourceValuesSnapshot;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        for (int i = 0; i < SourceKeysSnapshot.Length; i++)
        {
            SourceKeysSnapshot[i].Dispose();
            SourceValuesSnapshot[i].Dispose();
        }
    }
}

/// <summary>
/// Saved forward state across all layers for one WhiteMatter cyclic pass.
/// </summary>
public sealed class WhiteMatterCycleState : IDisposable
{
    public int Cycle { get; }
    public WhiteMatterMixState[] LayerStates { get; }
    private bool _disposed;

    internal WhiteMatterCycleState(int cycle, WhiteMatterMixState[] layerStates)
    {
        Cycle = cycle;
        LayerStates = layerStates;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        for (int i = 0; i < LayerStates.Length; i++)
        {
            LayerStates[i].Dispose();
        }
    }
}

/// <summary>
/// Diagnostic summary of learned WhiteMatter cross-layer KV routing weights.
/// </summary>
public sealed record WhiteMatterTelemetry(
    int LayerCount,
    int HeadGroups,
    double MeanSelfKeyWeight,
    double MeanShallowerKeyWeight,
    double MeanDeeperKeyWeight,
    double MeanSelfValueWeight,
    double MeanShallowerValueWeight,
    double MeanDeeperValueWeight,
    double MeanKeyNormalizedEntropy,
    double MeanValueNormalizedEntropy);

/// <summary>
/// Pure C# Native AOT-safe implementation of <b>WhiteMatter</b> all-to-all cross-layer KV source mixing
/// with learned convex softmax depth weights, cyclic iteration (<c>c = 0..C-1</c>), SIMD-accelerated forward/backward
/// kernels, and exact analytical gradients through both source KV tensors and mixing logits.
/// </summary>
public sealed unsafe class WhiteMatterKvMixer : IDisposable
{
    public const uint BinaryMagic = 0x4D544D57u; // 'WMTM'
    public const uint BinaryVersion = 1;

    private readonly WhiteMatterConfig _config;
    private readonly int _layerCount;
    private readonly int _headGroups;
    private readonly Tensor<float> _keyMixingLogits;   // [LayerCount * HeadGroups, LayerCount]
    private readonly Tensor<float> _valueMixingLogits; // [LayerCount * HeadGroups, LayerCount]
    private readonly List<Tensor<float>> _trainableParameters;
    private bool _disposed;

    public WhiteMatterConfig Config => _config;
    public int LayerCount => _layerCount;
    public int HeadGroups => _headGroups;
    public Tensor<float> KeyMixingLogits => _keyMixingLogits;
    public Tensor<float> ValueMixingLogits => _valueMixingLogits;
    public IReadOnlyList<Tensor<float>> TrainableParameters => _trainableParameters;

    public WhiteMatterKvMixer(WhiteMatterConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();

        _config = new WhiteMatterConfig
        {
            LayerCount = config.LayerCount,
            Cycles = config.Cycles,
            Temperature = config.Temperature,
            DiagonalInitBias = config.DiagonalInitBias,
            IterationMode = config.IterationMode,
            HeadGroups = config.HeadGroups
        };
        _layerCount = _config.LayerCount;
        _headGroups = _config.HeadGroups;

        int rows = _layerCount * _headGroups;
        _keyMixingLogits = Tensor<float>.Zeros(rows, _layerCount);
        _valueMixingLogits = Tensor<float>.Zeros(rows, _layerCount);

        var kSpan = _keyMixingLogits.AsSpan();
        var vSpan = _valueMixingLogits.AsSpan();
        for (int l = 0; l < _layerCount; l++)
        {
            for (int g = 0; g < _headGroups; g++)
            {
                int row = l * _headGroups + g;
                kSpan[row * _layerCount + l] = _config.DiagonalInitBias;
                vSpan[row * _layerCount + l] = _config.DiagonalInitBias;
            }
        }

        _keyMixingLogits.RequiresGrad = true;
        _valueMixingLogits.RequiresGrad = true;
        _keyMixingLogits.Grad = Tensor<float>.Zeros(rows, _layerCount);
        _valueMixingLogits.Grad = Tensor<float>.Zeros(rows, _layerCount);
        _trainableParameters = [_keyMixingLogits, _valueMixingLogits];
    }

    /// <summary>
    /// Computes the number of eligible KV source layers for <paramref name="targetLayer"/> on <paramref name="cycle"/>.
    /// On cycle 0, only causal-depth layers <c>0..targetLayer</c> are populated; on cycles <c>&gt;= 1</c>,
    /// all <c>0..LayerCount-1</c> depths (including deeper layers <c>j &gt; targetLayer</c>) are available.
    /// </summary>
    public int GetActiveSourceCount(int targetLayer, int cycle)
    {
        if (targetLayer < 0 || targetLayer >= _layerCount)
            throw new ArgumentOutOfRangeException(nameof(targetLayer));
        if (cycle < 0)
            throw new ArgumentOutOfRangeException(nameof(cycle));
        return cycle == 0 ? targetLayer + 1 : _layerCount;
    }

    /// <summary>
    /// Computes normalized convex softmax routing weights <c>[HeadGroups * ActiveSourceCount]</c>
    /// for <paramref name="targetLayer"/> on <paramref name="cycle"/>.
    /// </summary>
    public float[] ComputeMixingWeights(int targetLayer, int cycle, bool isValue)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int activeSources = GetActiveSourceCount(targetLayer, cycle);
        var weights = new float[_headGroups * activeSources];
        ComputeMixingWeightsInto(
            isValue ? _valueMixingLogits.AsSpan() : _keyMixingLogits.AsSpan(),
            targetLayer,
            activeSources,
            weights);
        return weights;
    }

    /// <summary>
    /// Mixes cross-layer KV sources for a single target layer and cycle:
    /// <c>mixedK = sum_j alphaK[l,j] * K_j</c>, <c>mixedV = sum_j alphaV[l,j] * V_j</c>.
    /// </summary>
    public void MixLayerKv(
        int targetLayer,
        int cycle,
        IReadOnlyList<Tensor<float>> sourceKeys,
        IReadOnlyList<Tensor<float>> sourceValues,
        out Tensor<float> mixedK,
        out Tensor<float> mixedV,
        bool saveState,
        out WhiteMatterMixState? state)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(sourceKeys);
        ArgumentNullException.ThrowIfNull(sourceValues);

        int activeSources = GetActiveSourceCount(targetLayer, cycle);
        if (sourceKeys.Count < activeSources || sourceValues.Count < activeSources)
            throw new ArgumentException($"Expected at least {activeSources} KV source tensors for layer {targetLayer} cycle {cycle}.");

        var proto = sourceKeys[0];
        if (proto.Rank != 2)
            throw new ArgumentException("WhiteMatter KV tensors must be 2D [seqLen, kvDim].", nameof(sourceKeys));

        int seqLen = proto.Shape[0];
        int kvDim = proto.Shape[1];
        if (kvDim % _headGroups != 0)
            throw new ArgumentException($"kvDim ({kvDim}) must be divisible by HeadGroups ({_headGroups}).");

        for (int j = 0; j < activeSources; j++)
        {
            ValidateKvShape(sourceKeys[j], seqLen, kvDim, nameof(sourceKeys), j);
            ValidateKvShape(sourceValues[j], seqLen, kvDim, nameof(sourceValues), j);
        }

        var keyWeights = new float[_headGroups * activeSources];
        var valWeights = new float[_headGroups * activeSources];
        ComputeMixingWeightsInto(_keyMixingLogits.AsSpan(), targetLayer, activeSources, keyWeights);
        ComputeMixingWeightsInto(_valueMixingLogits.AsSpan(), targetLayer, activeSources, valWeights);

        mixedK = Tensor<float>.Zeros(seqLen, kvDim);
        mixedV = Tensor<float>.Zeros(seqLen, kvDim);

        int groupDim = kvDim / _headGroups;
        float* pOutK = mixedK.DataPointer;
        float* pOutV = mixedV.DataPointer;
        int totalElements = seqLen * kvDim;

        if (_headGroups == 1)
        {
            for (int j = 0; j < activeSources; j++)
            {
                float wk = keyWeights[j];
                float wv = valWeights[j];
                if (wk != 0f)
                {
                    LoraKernels.AxpySimd(pOutK, sourceKeys[j].DataPointer, wk, totalElements);
                }
                if (wv != 0f)
                {
                    LoraKernels.AxpySimd(pOutV, sourceValues[j].DataPointer, wv, totalElements);
                }
            }
        }
        else
        {
            for (int j = 0; j < activeSources; j++)
            {
                float* pSrcK = sourceKeys[j].DataPointer;
                float* pSrcV = sourceValues[j].DataPointer;
                for (int t = 0; t < seqLen; t++)
                {
                    long rowOff = (long)t * kvDim;
                    for (int g = 0; g < _headGroups; g++)
                    {
                        float wk = keyWeights[g * activeSources + j];
                        float wv = valWeights[g * activeSources + j];
                        long off = rowOff + (long)g * groupDim;
                        if (wk != 0f)
                        {
                            LoraKernels.AxpySimd(pOutK + off, pSrcK + off, wk, groupDim);
                        }
                        if (wv != 0f)
                        {
                            LoraKernels.AxpySimd(pOutV + off, pSrcV + off, wv, groupDim);
                        }
                    }
                }
            }
        }

        if (saveState)
        {
            var snapK = new Tensor<float>[activeSources];
            var snapV = new Tensor<float>[activeSources];
            for (int j = 0; j < activeSources; j++)
            {
                snapK[j] = sourceKeys[j].Clone();
                snapV[j] = sourceValues[j].Clone();
            }
            state = new WhiteMatterMixState(targetLayer, cycle, activeSources, _headGroups, keyWeights, valWeights, snapK, snapV);
        }
        else
        {
            state = null;
        }
    }

    /// <summary>
    /// Executes all-to-all KV mixing across every layer for one cyclic pass.
    /// </summary>
    public (Tensor<float>[] MixedKeys, Tensor<float>[] MixedValues) MixAllLayers(
        int cycle,
        IReadOnlyList<Tensor<float>> sourceKeys,
        IReadOnlyList<Tensor<float>> sourceValues,
        bool saveState,
        out WhiteMatterCycleState? cycleState)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(sourceKeys);
        ArgumentNullException.ThrowIfNull(sourceValues);
        if (sourceKeys.Count != _layerCount || sourceValues.Count != _layerCount)
            throw new ArgumentException($"Expected {_layerCount} source layers.");

        var mixedKeys = new Tensor<float>[_layerCount];
        var mixedValues = new Tensor<float>[_layerCount];
        var states = saveState ? new WhiteMatterMixState[_layerCount] : null;

        try
        {
            for (int l = 0; l < _layerCount; l++)
            {
                MixLayerKv(l, cycle, sourceKeys, sourceValues, out mixedKeys[l], out mixedValues[l], saveState, out var layerState);
                if (states != null)
                {
                    states[l] = layerState!;
                }
            }
            cycleState = states != null ? new WhiteMatterCycleState(cycle, states) : null;
            return (mixedKeys, mixedValues);
        }
        catch
        {
            for (int l = 0; l < _layerCount; l++)
            {
                mixedKeys[l]?.Dispose();
                mixedValues[l]?.Dispose();
                states?[l]?.Dispose();
            }
            throw;
        }
    }

    /// <summary>
    /// Exact reverse-mode backpropagation for a single layer's WhiteMatter KV mixing step.
    /// Accumulates gradients into <paramref name="dSourceKeys"/>, <paramref name="dSourceValues"/>,
    /// <see cref="KeyMixingLogits"/>.<c>Grad</c>, and <see cref="ValueMixingLogits"/>.<c>Grad</c>.
    /// </summary>
    public void BackwardLayer(
        Tensor<float> dMixedK,
        Tensor<float> dMixedV,
        WhiteMatterMixState state,
        IReadOnlyList<Tensor<float>> dSourceKeys,
        IReadOnlyList<Tensor<float>> dSourceValues)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(dMixedK);
        ArgumentNullException.ThrowIfNull(dMixedV);
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(dSourceKeys);
        ArgumentNullException.ThrowIfNull(dSourceValues);

        int activeSources = state.ActiveSourceCount;
        if (dSourceKeys.Count < activeSources || dSourceValues.Count < activeSources)
            throw new ArgumentException($"Expected at least {activeSources} destination source-gradient tensors.");

        int seqLen = state.SourceKeysSnapshot[0].Shape[0];
        int kvDim = state.SourceKeysSnapshot[0].Shape[1];
        ValidateKvShape(dMixedK, seqLen, kvDim, nameof(dMixedK), state.TargetLayer);
        ValidateKvShape(dMixedV, seqLen, kvDim, nameof(dMixedV), state.TargetLayer);
        for (int j = 0; j < activeSources; j++)
        {
            ValidateKvShape(dSourceKeys[j], seqLen, kvDim, nameof(dSourceKeys), j);
            ValidateKvShape(dSourceValues[j], seqLen, kvDim, nameof(dSourceValues), j);
        }
        int groupDim = kvDim / _headGroups;
        float invTemp = 1.0f / _config.Temperature;

        float* pDMixK = dMixedK.DataPointer;
        float* pDMixV = dMixedV.DataPointer;
        var kLogitGrad = _keyMixingLogits.Grad!.AsSpan();
        var vLogitGrad = _valueMixingLogits.Grad!.AsSpan();

        int totalElements = seqLen * kvDim;

        if (_headGroups == 1)
        {
            Span<float> dAlphaK = activeSources <= 128 ? stackalloc float[activeSources] : new float[activeSources];
            Span<float> dAlphaV = activeSources <= 128 ? stackalloc float[activeSources] : new float[activeSources];
            float dotK = 0f;
            float dotV = 0f;

            for (int j = 0; j < activeSources; j++)
            {
                float wk = state.KeyWeights[j];
                float wv = state.ValueWeights[j];

                if (wk != 0f)
                {
                    LoraKernels.AxpySimd(dSourceKeys[j].DataPointer, pDMixK, wk, totalElements);
                }
                if (wv != 0f)
                {
                    LoraKernels.AxpySimd(dSourceValues[j].DataPointer, pDMixV, wv, totalElements);
                }

                float dAk = LoraKernels.DotSimd(pDMixK, state.SourceKeysSnapshot[j].DataPointer, totalElements);
                float dAv = LoraKernels.DotSimd(pDMixV, state.SourceValuesSnapshot[j].DataPointer, totalElements);
                dAlphaK[j] = dAk;
                dAlphaV[j] = dAv;
                dotK += wk * dAk;
                dotV += wv * dAv;
            }

            int rowOff = state.TargetLayer * _layerCount;
            for (int j = 0; j < activeSources; j++)
            {
                kLogitGrad[rowOff + j] += state.KeyWeights[j] * (dAlphaK[j] - dotK) * invTemp;
                vLogitGrad[rowOff + j] += state.ValueWeights[j] * (dAlphaV[j] - dotV) * invTemp;
            }
        }
        else
        {
            var dAlphaK = new float[_headGroups * activeSources];
            var dAlphaV = new float[_headGroups * activeSources];

            for (int j = 0; j < activeSources; j++)
            {
                float* pSrcK = state.SourceKeysSnapshot[j].DataPointer;
                float* pSrcV = state.SourceValuesSnapshot[j].DataPointer;
                float* pDstDK = dSourceKeys[j].DataPointer;
                float* pDstDV = dSourceValues[j].DataPointer;

                for (int t = 0; t < seqLen; t++)
                {
                    long rowOff = (long)t * kvDim;
                    for (int g = 0; g < _headGroups; g++)
                    {
                        int wIdx = g * activeSources + j;
                        float wk = state.KeyWeights[wIdx];
                        float wv = state.ValueWeights[wIdx];
                        long off = rowOff + (long)g * groupDim;

                        if (wk != 0f)
                        {
                            LoraKernels.AxpySimd(pDstDK + off, pDMixK + off, wk, groupDim);
                        }
                        if (wv != 0f)
                        {
                            LoraKernels.AxpySimd(pDstDV + off, pDMixV + off, wv, groupDim);
                        }

                        dAlphaK[wIdx] += LoraKernels.DotSimd(pDMixK + off, pSrcK + off, groupDim);
                        dAlphaV[wIdx] += LoraKernels.DotSimd(pDMixV + off, pSrcV + off, groupDim);
                    }
                }
            }

            for (int g = 0; g < _headGroups; g++)
            {
                float dotK = 0f;
                float dotV = 0f;
                int baseW = g * activeSources;
                for (int j = 0; j < activeSources; j++)
                {
                    dotK += state.KeyWeights[baseW + j] * dAlphaK[baseW + j];
                    dotV += state.ValueWeights[baseW + j] * dAlphaV[baseW + j];
                }

                int rowOff = (state.TargetLayer * _headGroups + g) * _layerCount;
                for (int j = 0; j < activeSources; j++)
                {
                    kLogitGrad[rowOff + j] += state.KeyWeights[baseW + j] * (dAlphaK[baseW + j] - dotK) * invTemp;
                    vLogitGrad[rowOff + j] += state.ValueWeights[baseW + j] * (dAlphaV[baseW + j] - dotV) * invTemp;
                }
            }
        }
    }

    /// <summary>
    /// Backpropagates upstream gradients across all layers for a single cyclic pass.
    /// </summary>
    public void BackwardCycle(
        IReadOnlyList<Tensor<float>> dMixedKeys,
        IReadOnlyList<Tensor<float>> dMixedValues,
        WhiteMatterCycleState cycleState,
        IReadOnlyList<Tensor<float>> dSourceKeys,
        IReadOnlyList<Tensor<float>> dSourceValues)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(cycleState);
        if (dMixedKeys.Count != _layerCount || dMixedValues.Count != _layerCount)
            throw new ArgumentException($"Expected {_layerCount} mixed gradient tensors.");

        for (int l = 0; l < _layerCount; l++)
        {
            BackwardLayer(dMixedKeys[l], dMixedValues[l], cycleState.LayerStates[l], dSourceKeys, dSourceValues);
        }
    }

    /// <summary>
    /// Computes routing telemetry (self-layer vs shallower vs deeper KV mass and normalized entropy)
    /// for full all-to-all cyclic routing (<c>cycle &gt;= 1</c>).
    /// </summary>
    public WhiteMatterTelemetry ComputeTelemetry()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        double selfK = 0, shallowK = 0, deepK = 0, entK = 0;
        double selfV = 0, shallowV = 0, deepV = 0, entV = 0;
        double logL = _layerCount > 1 ? Math.Log(_layerCount) : 1.0;
        int totalRows = _layerCount * _headGroups;

        for (int l = 0; l < _layerCount; l++)
        {
            var wk = ComputeMixingWeights(l, cycle: 1, isValue: false);
            var wv = ComputeMixingWeights(l, cycle: 1, isValue: true);
            for (int g = 0; g < _headGroups; g++)
            {
                int row = g * _layerCount;
                double hK = 0.0;
                double hV = 0.0;
                for (int j = 0; j < _layerCount; j++)
                {
                    double pk = wk[row + j];
                    double pv = wv[row + j];
                    if (j == l) { selfK += pk; selfV += pv; }
                    else if (j < l) { shallowK += pk; shallowV += pv; }
                    else { deepK += pk; deepV += pv; }

                    if (pk > 1e-12) hK -= pk * Math.Log(pk);
                    if (pv > 1e-12) hV -= pv * Math.Log(pv);
                }
                entK += _layerCount > 1 ? hK / logL : 0.0;
                entV += _layerCount > 1 ? hV / logL : 0.0;
            }
        }

        return new WhiteMatterTelemetry(
            _layerCount,
            _headGroups,
            selfK / totalRows,
            shallowK / totalRows,
            deepK / totalRows,
            selfV / totalRows,
            shallowV / totalRows,
            deepV / totalRows,
            entK / totalRows,
            entV / totalRows);
    }

    public void Save(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        LoraBinaryFormat.ValidateFinite(_keyMixingLogits.AsSpan(), nameof(KeyMixingLogits));
        LoraBinaryFormat.ValidateFinite(_valueMixingLogits.AsSpan(), nameof(ValueMixingLogits));

        string tmpPath = LoraBinaryFormat.CreateTempSiblingPath(filePath);
        try
        {
            using (var fs = File.Create(tmpPath))
            using (var bw = new BinaryWriter(fs))
            {
                bw.Write(BinaryMagic);
                bw.Write(BinaryVersion);
                bw.Write(_layerCount);
                bw.Write(_headGroups);
                bw.Write(_config.Cycles);
                bw.Write(_config.Temperature);
                bw.Write(_config.DiagonalInitBias);
                bw.Write((int)_config.IterationMode);
                bw.Write(MemoryMarshal.AsBytes(_keyMixingLogits.AsSpan()));
                bw.Write(MemoryMarshal.AsBytes(_valueMixingLogits.AsSpan()));
                bw.Flush();
                fs.Flush(true);
            }
            File.Move(tmpPath, filePath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }
    }

    public static WhiteMatterKvMixer Load(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"WhiteMatter mixer file not found: {filePath}");

        using var fs = File.OpenRead(filePath);
        using var br = new BinaryReader(fs);
        if (fs.Length < 32)
            throw new InvalidDataException("Truncated WhiteMatter mixer header.");

        uint magic = br.ReadUInt32();
        if (magic != BinaryMagic)
            throw new InvalidDataException($"Invalid WhiteMatter magic: 0x{magic:X8}.");
        uint version = br.ReadUInt32();
        if (version != BinaryVersion)
            throw new InvalidDataException($"Unsupported WhiteMatter version: {version}.");

        int layerCount = br.ReadInt32();
        int headGroups = br.ReadInt32();
        int cycles = br.ReadInt32();
        float temperature = br.ReadSingle();
        float diagBias = br.ReadSingle();
        var iterMode = (WhiteMatterIterationMode)br.ReadInt32();

        var cfg = new WhiteMatterConfig
        {
            LayerCount = layerCount,
            HeadGroups = headGroups,
            Cycles = cycles,
            Temperature = temperature,
            DiagonalInitBias = diagBias,
            IterationMode = iterMode
        };
        cfg.Validate();

        long expectedFloats = (long)layerCount * headGroups * layerCount;
        long expectedBytes = expectedFloats * sizeof(float) * 2L;
        if (fs.Length - fs.Position != expectedBytes)
            throw new InvalidDataException($"Unexpected WhiteMatter payload length: expected {expectedBytes} B, found {fs.Length - fs.Position} B.");

        var mixer = new WhiteMatterKvMixer(cfg);
        try
        {
            fs.ReadExactly(MemoryMarshal.AsBytes(mixer._keyMixingLogits.AsSpan()));
            fs.ReadExactly(MemoryMarshal.AsBytes(mixer._valueMixingLogits.AsSpan()));
            LoraBinaryFormat.ValidateFinite(mixer._keyMixingLogits.AsSpan(), nameof(KeyMixingLogits));
            LoraBinaryFormat.ValidateFinite(mixer._valueMixingLogits.AsSpan(), nameof(ValueMixingLogits));
            return mixer;
        }
        catch
        {
            mixer.Dispose();
            throw;
        }
    }

    private void ComputeMixingWeightsInto(ReadOnlySpan<float> logits, int targetLayer, int activeSources, Span<float> dst)
    {
        float invTemp = 1.0f / _config.Temperature;
        for (int g = 0; g < _headGroups; g++)
        {
            int srcOff = (targetLayer * _headGroups + g) * _layerCount;
            int dstOff = g * activeSources;

            float maxVal = float.NegativeInfinity;
            for (int j = 0; j < activeSources; j++)
            {
                float s = logits[srcOff + j] * invTemp;
                if (s > maxVal) maxVal = s;
            }

            double sum = 0.0;
            for (int j = 0; j < activeSources; j++)
            {
                float e = MathF.Exp(logits[srcOff + j] * invTemp - maxVal);
                dst[dstOff + j] = e;
                sum += e;
            }

            float invSum = sum > 0.0 ? (float)(1.0 / sum) : (1.0f / activeSources);
            for (int j = 0; j < activeSources; j++)
            {
                dst[dstOff + j] *= invSum;
            }
        }
    }

    private static void ValidateKvShape(Tensor<float> t, int seqLen, int kvDim, string paramName, int idx)
    {
        if (t.Rank != 2 || t.Shape[0] != seqLen || t.Shape[1] != kvDim)
            throw new ArgumentException($"Tensor {paramName}[{idx}] shape mismatch: expected [{seqLen}, {kvDim}], got [{string.Join(",", t.Shape)}].", paramName);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _keyMixingLogits.Dispose();
        _valueMixingLogits.Dispose();
    }
}
