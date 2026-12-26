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
/// Intermediate activations saved for a single Liquid AI LFM2 / LFM3 ShortConv layer
/// during forward pass for exact reverse-mode backpropagation.
/// </summary>
public sealed class Lfm3ShortConvActivationState : IDisposable
{
    public Tensor<float>? Norm1X { get; set; }
    public Tensor<float>? Bcx { get; set; }
    public Tensor<float>? ConvOut { get; set; }
    public Tensor<float>? YGate { get; set; }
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
        Bcx?.Dispose();
        ConvOut?.Dispose();
        YGate?.Dispose();
        AttnOutPreNorm?.Dispose();
        X1?.Dispose();
        Norm2X?.Dispose();
        Gate?.Dispose();
        Up?.Dispose();
        Hidden?.Dispose();
        FfnOutPreNorm?.Dispose();
    }
}

/// <summary>
/// Pure-C# Liquid AI LFM2 / LFM3 Gated Short-Convolution hybrid layer block with zero-copy GGUF base weights,
/// optional sandwich post-RMSNorms (<c>post_attention_norm</c>, <c>post_ffw_norm</c>),
/// trainable LoRA adapters on ShortConv and SwiGLU FFN projections, and exact reverse-mode backpropagation.
/// </summary>
public sealed unsafe class Lfm3ShortConvBlock : ITuneBlock
{
    private readonly int _layerIndex;
    private readonly int _hiddenDim;
    private readonly int _ffnDim;
    private readonly float _rmsNormEps;
    private readonly int _lCache;
    private readonly LayerWeights _weights;

    private readonly LoraAdapter _inProj;
    private readonly LoraAdapter _outProj;
    private readonly LoraAdapter _gateProj;
    private readonly LoraAdapter _upProj;
    private readonly LoraAdapter _downProj;

    private readonly List<Tensor<float>> _trainableParameters = [];
    private Glacier.Tune.Gpu.GpuLoraEngine? _gpuEngine;
    private bool _disposed;

    public int LayerIndex => _layerIndex;
    public IReadOnlyList<Tensor<float>> TrainableParameters => _trainableParameters;

    public LoraAdapter InProj => _inProj;
    public LoraAdapter OutProj => _outProj;
    public LoraAdapter GateProj => _gateProj;
    public LoraAdapter UpProj => _upProj;
    public LoraAdapter DownProj => _downProj;

    public Lfm3ShortConvBlock(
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
        _rmsNormEps = modelWeights.RmsNormEps;

        if (_weights.ShortConvInProjWeight == null ||
            _weights.ShortConvConvWeight == null ||
            _weights.ShortConvOutProjWeight == null ||
            _weights.AttnNormWeight == null ||
            _weights.FfnNormWeight == null ||
            _weights.FfnGateWeight == null ||
            _weights.FfnUpWeight == null ||
            _weights.FfnDownWeight == null)
        {
            throw new InvalidDataException(
                $"Missing required ShortConv or FFN base weight tensor(s) on layer {layerIndex}.");
        }

        int resolvedLCache = modelWeights.ShortConvLCache;
        if (_weights.ShortConvConvDimensions is { Length: >= 2 } convDims)
        {
            int dim0 = (int)convDims[0];
            int dim1 = (int)convDims[1];
            if (dim1 != _hiddenDim)
            {
                throw new InvalidDataException(
                    $"Invalid 'blk.{layerIndex}.shortconv.conv.weight' shape [{dim0}, {dim1}]; expected [l_cache, {_hiddenDim}].");
            }
            if (resolvedLCache > 0 && resolvedLCache != dim0)
            {
                throw new InvalidDataException(
                    $"ShortConv l_cache mismatch on layer {layerIndex}: metadata={resolvedLCache}, tensor dim0={dim0}.");
            }
            resolvedLCache = dim0;
        }
        else if (_weights.ShortConvConvDimensions is { Length: 1 } flatDims && _hiddenDim > 0 && flatDims[0] % (ulong)_hiddenDim == 0)
        {
            int inferred = (int)(flatDims[0] / (ulong)_hiddenDim);
            if (resolvedLCache <= 0) resolvedLCache = inferred;
        }

        if (resolvedLCache <= 0)
        {
            throw new InvalidDataException(
                $"Invalid ShortConv l_cache ({resolvedLCache}) on layer {layerIndex}.");
        }
        _lCache = resolvedLCache;

        int baseSeed = config.Seed ?? 42;

        _inProj = new LoraAdapter(
            _hiddenDim, 3 * _hiddenDim, config.Rank, config.Alpha,
            DeriveSeed(baseSeed, layerIndex, 0), target,
            HasTarget(config, "shortconv.in_proj", "in_proj", "shortconv_in_proj"));

        _outProj = new LoraAdapter(
            _hiddenDim, _hiddenDim, config.Rank, config.Alpha,
            DeriveSeed(baseSeed, layerIndex, 1), target,
            HasTarget(config, "shortconv.out_proj", "shortconv_out_proj", "out_proj"));

        _gateProj = new LoraAdapter(
            _hiddenDim, _ffnDim, config.Rank, config.Alpha,
            DeriveSeed(baseSeed, layerIndex, 2), target,
            HasTarget(config, "gate_proj", "ffn_gate"));

        _upProj = new LoraAdapter(
            _hiddenDim, _ffnDim, config.Rank, config.Alpha,
            DeriveSeed(baseSeed, layerIndex, 3), target,
            HasTarget(config, "up_proj", "ffn_up"));

        _downProj = new LoraAdapter(
            _ffnDim, _hiddenDim, config.Rank, config.Alpha,
            DeriveSeed(baseSeed, layerIndex, 4), target,
            HasTarget(config, "down_proj", "ffn_down"));

        if (config.InitMethod == LoraInitMethod.Pissa)
        {
            int iters = config.PissaPowerIterations;
            int over = config.PissaOversampling;
            _inProj.InitializePissa(_weights.ShortConvInProjType, _weights.ShortConvInProjWeight, DeriveSeed(baseSeed, layerIndex, 100), iters, over);
            _outProj.InitializePissa(_weights.ShortConvOutProjType, _weights.ShortConvOutProjWeight, DeriveSeed(baseSeed, layerIndex, 101), iters, over);
            _gateProj.InitializePissa(_weights.FfnGateType, _weights.FfnGateWeight, DeriveSeed(baseSeed, layerIndex, 102), iters, over);
            _upProj.InitializePissa(_weights.FfnUpType, _weights.FfnUpWeight, DeriveSeed(baseSeed, layerIndex, 103), iters, over);
            _downProj.InitializePissa(_weights.FfnDownType, _weights.FfnDownWeight, DeriveSeed(baseSeed, layerIndex, 104), iters, over);
        }

        RegisterAdapter(_inProj);
        RegisterAdapter(_outProj);
        RegisterAdapter(_gateProj);
        RegisterAdapter(_upProj);
        RegisterAdapter(_downProj);
    }

    private static int DeriveSeed(int baseSeed, int layerIndex, int projOrdinal) =>
        unchecked(baseSeed + layerIndex * 1009 + projOrdinal * 9176);

    private static bool HasTarget(LoraConfig config, string primaryName, string alias1, string? alias2 = null)
    {
        if (config.TargetModules == null || config.TargetModules.Length == 0)
        {
            return true;
        }

        foreach (string module in config.TargetModules)
        {
            if (string.Equals(module, primaryName, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(module, alias1, StringComparison.OrdinalIgnoreCase) ||
                (alias2 != null && string.Equals(module, alias2, StringComparison.OrdinalIgnoreCase)) ||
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

    public void ConnectGpuWeights(Glacier.Tune.Gpu.GpuLoraEngine engine)
    {
        _gpuEngine = engine;
        _inProj.SetGpuBaseWeights(engine, engine.GetShortConvIn(_layerIndex));
        _outProj.SetGpuBaseWeights(engine, engine.GetShortConvOut(_layerIndex));
        _gateProj.SetGpuBaseWeights(engine, engine.GetGate(_layerIndex));
        _upProj.SetGpuBaseWeights(engine, engine.GetUp(_layerIndex));
        _downProj.SetGpuBaseWeights(engine, engine.GetDown(_layerIndex));
    }

    internal void UpdateAlpha(float alpha)
    {
        _inProj.UpdateAlpha(alpha);
        _outProj.UpdateAlpha(alpha);
        _gateProj.UpdateAlpha(alpha);
        _upProj.UpdateAlpha(alpha);
        _downProj.UpdateAlpha(alpha);
    }

    public LoraAdapter? FindAdapter(string projectionName)
    {
        return projectionName switch
        {
            "shortconv.in_proj" or "in_proj" or "shortconv_in_proj" => _inProj,
            "shortconv.out_proj" or "shortconv_out_proj" or "out_proj" => _outProj,
            "ffn_gate" or "gate_proj" => _gateProj,
            "ffn_up" or "up_proj" => _upProj,
            "ffn_down" or "down_proj" => _downProj,
            _ => null
        };
    }

    public int CountEnabledTensors()
    {
        int count = 0;
        count += TuneBlockSerialization.CountAdapterTensors(_inProj);
        count += TuneBlockSerialization.CountAdapterTensors(_outProj);
        count += TuneBlockSerialization.CountAdapterTensors(_gateProj);
        count += TuneBlockSerialization.CountAdapterTensors(_upProj);
        count += TuneBlockSerialization.CountAdapterTensors(_downProj);
        return count;
    }

    public void WriteAdapterTensors(BinaryWriter bw)
    {
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "shortconv.in_proj", _inProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "shortconv.out_proj", _outProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_gate", _gateProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_up", _upProj);
        TuneBlockSerialization.WriteAdapterPair(bw, _layerIndex, "ffn_down", _downProj);
    }

    public void WriteManifestEntries(StreamWriter writer)
    {
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "shortconv.in_proj", _inProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "shortconv.out_proj", _outProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "gate_proj", _gateProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "up_proj", _upProj);
        TuneBlockSerialization.WriteManifestEntry(writer, _layerIndex, "down_proj", _downProj);
    }

    Tensor<float> ITuneBlock.Forward(Tensor<float> x, int seqLen, bool saveActivations, out IDisposable? state)
    {
        var output = Forward(x, seqLen, saveActivations, out Lfm3ShortConvActivationState? scState);
        state = scState;
        return output;
    }

    Tensor<float> ITuneBlock.Backward(Tensor<float> dOutput, IDisposable state, Tensor<float> xInput, int seqLen, AutogradScratchWorkspace? workspace)
    {
        if (state is not Lfm3ShortConvActivationState scState)
        {
            throw new ArgumentException($"Expected {nameof(Lfm3ShortConvActivationState)} for layer {_layerIndex}.", nameof(state));
        }
        return Backward(dOutput, scState, xInput, seqLen, workspace);
    }

    /// <summary>
    /// Exact LFM2 / LFM3 ShortConv + SwiGLU FFN forward pass:
    /// 1. h = RMSNorm(x, attn_norm)
    /// 2. [B, C, X] = in_proj(h)
    /// 3. bx = B * X
    /// 4. conv_out[t, d] = sum_{lag=0}^{min(t, L-1)} bx[t - lag, d] * W_conv[d, L - 1 - lag]
    /// 5. y_gate = C * conv_out
    /// 6. op = out_proj(y_gate); optional RMSNorm(op, post_attention_norm); x1 = x + op
    /// 7. SwiGLU FFN + optional RMSNorm(ffn, post_ffw_norm); out = x1 + ffn
    /// </summary>
    public Tensor<float> Forward(Tensor<float> x, int seqLen, bool saveActivations, out Lfm3ShortConvActivationState? state)
    {
        state = saveActivations ? new Lfm3ShortConvActivationState() : null;
        int d = _hiddenDim;
        int stride3D = 3 * d;
        int lCache = _lCache;

        // 1. Pre-RMSNorm
        var norm1X = new Tensor<float>(seqLen, d);
        using (var wNorm1 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnNormWeight, d), [d]))
        {
            ElementwiseKernels.RMSNorm(x, wNorm1, norm1X, _rmsNormEps);
        }
        if (state != null) state.Norm1X = norm1X;

        // 2. ShortConv input projection [S, D] -> [S, 3*D] (B, C, X)
        var bcx = new Tensor<float>(seqLen, stride3D);
        _inProj.Forward(_weights.ShortConvInProjType, _weights.ShortConvInProjWeight, null, norm1X, bcx, seqLen);
        if (state != null) state.Bcx = bcx;

        // 3. bx[t, c] = B[t, c] * X[t, c]
        using var bx = new Tensor<float>(seqLen, d);
        float* pBcx = (float*)bcx.DataPointer;
        float* pBx = (float*)bx.DataPointer;
        Parallel.For(0, seqLen, t =>
        {
            float* rowBcx = pBcx + (long)t * stride3D;
            float* rowB = rowBcx;
            float* rowX = rowBcx + 2 * d;
            float* rowBx = pBx + (long)t * d;
            for (int c = 0; c < d; c++)
            {
                rowBx[c] = rowB[c] * rowX[c];
            }
        });

        // 4. Causal depthwise conv1d + 5. Gate by C
        var convOut = new Tensor<float>(seqLen, d);
        var yGate = new Tensor<float>(seqLen, d);
        float* pConvOut = (float*)convOut.DataPointer;
        float* pYGate = (float*)yGate.DataPointer;
        float* pWConv = _weights.ShortConvConvWeight;

        Parallel.For(0, seqLen, t =>
        {
            int maxLag = Math.Min(t, lCache - 1);
            float* rowConv = pConvOut + (long)t * d;
            float* rowC = pBcx + (long)t * stride3D + d;
            float* rowY = pYGate + (long)t * d;

            for (int c = 0; c < d; c++)
            {
                float* wC = pWConv + (long)c * lCache;
                float acc = 0f;
                for (int lag = 0; lag <= maxLag; lag++)
                {
                    acc += pBx[(long)(t - lag) * d + c] * wC[lCache - 1 - lag];
                }
                rowConv[c] = acc;
                rowY[c] = rowC[c] * acc;
            }
        });

        if (state != null)
        {
            state.ConvOut = convOut;
            state.YGate = yGate;
        }
        else
        {
            norm1X.Dispose();
            bcx.Dispose();
            convOut.Dispose();
        }

        // 6. Output projection + optional post_attention_norm + residual
        var projOut = new Tensor<float>(seqLen, d);
        _outProj.Forward(_weights.ShortConvOutProjType, _weights.ShortConvOutProjWeight, null, yGate, projOut, seqLen);
        if (!saveActivations) yGate.Dispose();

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

        // 7. FFN Pre-RMSNorm
        var norm2X = new Tensor<float>(seqLen, d);
        using (var wNorm2 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnNormWeight, d), [d]))
        {
            ElementwiseKernels.RMSNorm(x1, wNorm2, norm2X, _rmsNormEps);
        }
        if (state != null) state.Norm2X = norm2X;

        // 8. SwiGLU FFN (GPU-accelerated when GpuLoraEngine is bound)
        var downOut = new Tensor<float>(seqLen, d);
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

        var gpu = _gpuEngine;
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

        // Optional post_ffw_norm + residual
        Tensor<float> output;
        if (_weights.FfnPostNormWeight != null)
        {
            using var downPost = new Tensor<float>(seqLen, d);
            using (var wPostFfn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnPostNormWeight, d), [d]))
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

        if (!saveActivations)
        {
            x1.Dispose();
            norm2X.Dispose();
        }

        return output;
    }

    /// <summary>
    /// Exact reverse-mode backpropagation through the LFM2 / LFM3 ShortConv + SwiGLU block.
    /// </summary>
    public Tensor<float> Backward(
        Tensor<float> dOutput,
        Lfm3ShortConvActivationState state,
        Tensor<float> xInput,
        int seqLen,
        AutogradScratchWorkspace? workspace = null)
    {
        int d = _hiddenDim;
        int stride3D = 3 * d;
        int lCache = _lCache;

        // -------------------------------------------------------------
        // A. FFN Backward Pass
        // -------------------------------------------------------------
        Tensor<float>? dDownPreOwned = null;
        Tensor<float> dDownIn = dOutput;
        if (_weights.FfnPostNormWeight != null)
        {
            dDownPreOwned = new Tensor<float>(seqLen, d);
            using (var wPostFfn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.FfnPostNormWeight, d), [d]))
            {
                ElementwiseKernels.RMSNormBackward(dOutput, state.FfnOutPreNorm!, wPostFfn, dDownPreOwned, null, _rmsNormEps);
            }
            dDownIn = dDownPreOwned;
        }

        using var dHidden = new Tensor<float>(seqLen, _ffnDim);
        _downProj.Backward(_weights.FfnDownType, _weights.FfnDownWeight, dDownIn, state.Hidden!, dHidden);
        dDownPreOwned?.Dispose();

        using var dGate = new Tensor<float>(seqLen, _ffnDim);
        using var dUp = new Tensor<float>(seqLen, _ffnDim);
        SwiGluKernel.Backward(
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

        // Residual connection: dX1 = dOutput + dX1_norm
        var dX1 = TensorOps.Add(dOutput, dX1_norm);

        // -------------------------------------------------------------
        // B. ShortConv Backward Pass
        // -------------------------------------------------------------
        Tensor<float>? dProjPreOwned = null;
        Tensor<float> dOutProjIn = dX1;
        if (_weights.AttnPostNormWeight != null)
        {
            dProjPreOwned = new Tensor<float>(seqLen, d);
            using (var wPostAttn = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnPostNormWeight, d), [d]))
            {
                ElementwiseKernels.RMSNormBackward(dX1, state.AttnOutPreNorm!, wPostAttn, dProjPreOwned, null, _rmsNormEps);
            }
            dOutProjIn = dProjPreOwned;
        }

        using var dYGate = new Tensor<float>(seqLen, d);
        _outProj.Backward(_weights.ShortConvOutProjType, _weights.ShortConvOutProjWeight, dOutProjIn, state.YGate!, dYGate);
        dProjPreOwned?.Dispose();

        // dConvOut[t, c] = dYGate[t, c] * C[t, c]
        // dC[t, c]       = dYGate[t, c] * ConvOut[t, c]
        using var dConvOut = new Tensor<float>(seqLen, d);
        using var dBcx = new Tensor<float>(seqLen, stride3D);

        float* pDYGate = (float*)dYGate.DataPointer;
        float* pBcx = (float*)state.Bcx!.DataPointer;
        float* pConvOut = (float*)state.ConvOut!.DataPointer;
        float* pDConvOut = (float*)dConvOut.DataPointer;
        float* pDBcx = (float*)dBcx.DataPointer;
        float* pWConv = _weights.ShortConvConvWeight;

        Parallel.For(0, seqLen, t =>
        {
            float* rowDY = pDYGate + (long)t * d;
            float* rowC = pBcx + (long)t * stride3D + d;
            float* rowConv = pConvOut + (long)t * d;
            float* rowDConv = pDConvOut + (long)t * d;
            float* rowDC = pDBcx + (long)t * stride3D + d;
            for (int c = 0; c < d; c++)
            {
                float dy = rowDY[c];
                rowDConv[c] = dy * rowC[c];
                rowDC[c] = dy * rowConv[c];
            }
        });

        // Causal depthwise conv1d transpose -> dBx -> dB, dX
        Parallel.For(0, seqLen, u =>
        {
            int maxLag = Math.Min(lCache - 1, seqLen - 1 - u);
            float* rowBcx = pBcx + (long)u * stride3D;
            float* rowB = rowBcx;
            float* rowX = rowBcx + 2 * d;
            float* rowDB = pDBcx + (long)u * stride3D;
            float* rowDX = pDBcx + (long)u * stride3D + 2 * d;

            for (int c = 0; c < d; c++)
            {
                float* wC = pWConv + (long)c * lCache;
                float dBxVal = 0f;
                for (int lag = 0; lag <= maxLag; lag++)
                {
                    dBxVal += pDConvOut[(long)(u + lag) * d + c] * wC[lCache - 1 - lag];
                }
                rowDB[c] = dBxVal * rowX[c];
                rowDX[c] = dBxVal * rowB[c];
            }
        });

        using var dNorm1X = new Tensor<float>(seqLen, d);
        _inProj.Backward(_weights.ShortConvInProjType, _weights.ShortConvInProjWeight, dBcx, state.Norm1X!, dNorm1X);

        using var dX_norm = new Tensor<float>(seqLen, d);
        using (var wNorm1 = Tensor<float>.FromSpan(new ReadOnlySpan<float>(_weights.AttnNormWeight, d), [d]))
        {
            ElementwiseKernels.RMSNormBackward(dNorm1X, xInput, wNorm1, dX_norm, null, _rmsNormEps);
        }

        // Residual connection: dXInput = dX1 + dX_norm
        var dXInput = TensorOps.Add(dX1, dX_norm);
        dX1.Dispose();
        return dXInput;
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _inProj.Dispose();
            _outProj.Dispose();
            _gateProj.Dispose();
            _upProj.Dispose();
            _downProj.Dispose();
        }
    }
}
