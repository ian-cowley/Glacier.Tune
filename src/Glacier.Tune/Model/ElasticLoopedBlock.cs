using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Tensor.Core;
using Glacier.Tune.Kernels;

namespace Glacier.Tune.Model;

/// <summary>
/// Configuration for <see cref="ElasticLoopedBlock"/> (FUTURE_RESEARCH Item 3.5:
/// NVIDIA Dory 2.0 style <c>K = 1..4</c> Elastic Latent Recurrence).
/// </summary>
public sealed class ElasticLoopConfig
{
    /// <summary>Maximum number of shared-weight recurrent loops supported by this block (default <c>4</c>).</summary>
    public int MaxLoops { get; set; } = 4;

    /// <summary>Active number of recurrent loops to execute (<c>1..MaxLoops</c>). Can be varied elastically at test time.</summary>
    public int ActiveLoops { get; set; } = 4;

    /// <summary>
    /// Enables learned input-anchor grounding <c>u_k = (1 - beta_k) * h_k + beta_k * x_0</c> for loops <c>k &gt;= 1</c>
    /// so repeated recurrence preserves original token representations without drift.
    /// </summary>
    public bool UseAnchorInjection { get; set; } = true;

    /// <summary>
    /// Enables learned per-loop residual gate <c>h_{k+1} = (1 - g_k) * h_k + g_k * trunk(u_k)</c>.
    /// </summary>
    public bool UseResidualGate { get; set; } = true;

    /// <summary>Initial logit for anchor weight <c>beta_k = sigmoid(AnchorInitLogit)</c> (default <c>-2.2</c> -> ~0.10).</summary>
    public float AnchorInitLogit { get; set; } = -2.2f;

    /// <summary>Initial logit for loop residual gate <c>g_k = sigmoid(ResidualGateInitLogit)</c> (default <c>2.0</c> -> ~0.88).</summary>
    public float ResidualGateInitLogit { get; set; } = 2.0f;

    /// <summary>Initial bias for per-loop exit gate <c>p_k = sigmoid(w_exit . mean(h) + b_k)</c>.</summary>
    public float ExitBiasInit { get; set; } = -1.0f;

    /// <summary>Cumulative halting threshold <c>(0, 1]</c> for recommended or dynamic early exit during inference.</summary>
    public float ExitThreshold { get; set; } = 0.85f;

    /// <summary>
    /// When <c>true</c> and <c>saveActivations == false</c> (inference mode), exits early once cumulative halting mass
    /// reaches <see cref="ExitThreshold"/>. Always unrolls all <see cref="ActiveLoops"/> steps during training.
    /// </summary>
    public bool EnableDynamicEarlyExit { get; set; } = false;

    public void Validate()
    {
        if (MaxLoops < 1 || MaxLoops > 32)
            throw new ArgumentOutOfRangeException(nameof(MaxLoops), "MaxLoops must be in 1..32.");
        if (ActiveLoops < 1 || ActiveLoops > MaxLoops)
            throw new ArgumentOutOfRangeException(nameof(ActiveLoops), $"ActiveLoops must be in 1..{MaxLoops}.");
        if (!float.IsFinite(AnchorInitLogit) || !float.IsFinite(ResidualGateInitLogit) || !float.IsFinite(ExitBiasInit))
            throw new ArgumentOutOfRangeException(nameof(AnchorInitLogit), "Initial logits must be finite.");
        if (!float.IsFinite(ExitThreshold) || ExitThreshold <= 0f || ExitThreshold > 1.0f)
            throw new ArgumentOutOfRangeException(nameof(ExitThreshold), "ExitThreshold must be in (0, 1].");
    }
}

/// <summary>
/// Per-loop telemetry emitted by <see cref="ElasticLoopedBlock"/> capturing convergence, gating, and halting mass.
/// </summary>
public sealed record ElasticLoopStepTelemetry(
    int LoopIndex,
    float AnchorWeight,
    float ResidualGate,
    float ExitProbability,
    float CumulativeHaltMass,
    float RelativeResidualDelta,
    float ConsecutiveCosineSimilarity,
    float StateL2Norm);

/// <summary>
/// Aggregate forward-pass telemetry for an <see cref="ElasticLoopedBlock"/> invocation.
/// </summary>
public sealed record ElasticLoopTelemetry(
    int ActiveLoops,
    int ExecutedLoops,
    int RecommendedExitLoop,
    bool EarlyExited,
    IReadOnlyList<ElasticLoopStepTelemetry> Steps);

/// <summary>
/// Saved forward activations across all unrolled loop iterations for exact reverse-mode BPTT.
/// </summary>
public sealed class ElasticLoopActivationState : IDisposable
{
    public int ExecutedLoops { get; }
    internal Tensor<float>[] LoopInputH { get; }
    internal Tensor<float>[] TrunkInputU { get; }
    internal Tensor<float>[] TrunkOutputY { get; }
    internal float[][] MeanPooledStates { get; }
    internal Tensor<float>[][] SubBlockInputs { get; }
    internal IDisposable?[][] SubBlockStates { get; }
    internal float[] AnchorBetas { get; }
    internal float[] ResidualGates { get; }
    public ElasticLoopTelemetry Telemetry { get; }
    private bool _disposed;

    internal ElasticLoopActivationState(
        int executedLoops,
        Tensor<float>[] loopInputH,
        Tensor<float>[] trunkInputU,
        Tensor<float>[] trunkOutputY,
        float[][] meanPooledStates,
        Tensor<float>[][] subBlockInputs,
        IDisposable?[][] subBlockStates,
        float[] anchorBetas,
        float[] residualGates,
        ElasticLoopTelemetry telemetry)
    {
        ExecutedLoops = executedLoops;
        LoopInputH = loopInputH;
        TrunkInputU = trunkInputU;
        TrunkOutputY = trunkOutputY;
        MeanPooledStates = meanPooledStates;
        SubBlockInputs = subBlockInputs;
        SubBlockStates = subBlockStates;
        AnchorBetas = anchorBetas;
        ResidualGates = residualGates;
        Telemetry = telemetry;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        for (int k = 0; k < ExecutedLoops; k++)
        {
            LoopInputH[k]?.Dispose();
            if (!ReferenceEquals(TrunkInputU[k], LoopInputH[k]))
            {
                TrunkInputU[k]?.Dispose();
            }
            TrunkOutputY[k]?.Dispose();
            if (SubBlockInputs[k] != null)
            {
                for (int b = 1; b < SubBlockInputs[k].Length; b++)
                {
                    SubBlockInputs[k][b]?.Dispose();
                }
            }
            if (SubBlockStates[k] != null)
            {
                for (int b = 0; b < SubBlockStates[k].Length; b++)
                {
                    SubBlockStates[k][b]?.Dispose();
                }
            }
        }
    }
}

/// <summary>
/// Pure C# Native AOT-safe <b>Elastic Latent Recurrence</b> looped block (Dory 2.0 style <c>K = 1..4</c>).
/// Routes activations back through a shared <see cref="ITuneBlock"/> trunk <c>K</c> times with zero extra trunk
/// parameter footprint, learned per-loop anchor grounding &amp; residual gating, per-loop exit/convergence telemetry,
/// and exact unrolled backpropagation-through-time (BPTT).
/// </summary>
public sealed unsafe class ElasticLoopedBlock : ITuneBlock
{
    private readonly int _layerIndex;
    private readonly int _hiddenDim;
    private readonly IReadOnlyList<ITuneBlock> _sharedTrunk;
    private readonly bool _ownsTrunk;
    private readonly ElasticLoopConfig _config;
    private readonly Tensor<float> _anchorLogits;       // [MaxLoops, 1]
    private readonly Tensor<float> _residualGateLogits; // [MaxLoops, 1]
    private readonly Tensor<float> _exitWeight;         // [HiddenDim, 1]
    private readonly Tensor<float> _exitBias;           // [MaxLoops, 1]
    private readonly List<Tensor<float>> _trainableParameters = [];
    private ElasticLoopTelemetry? _lastTelemetry;
    private bool _disposed;

    public int LayerIndex => _layerIndex;
    public int HiddenDim => _hiddenDim;
    public ElasticLoopConfig Config => _config;
    public IReadOnlyList<ITuneBlock> SharedTrunk => _sharedTrunk;
    public Tensor<float> AnchorLogits => _anchorLogits;
    public Tensor<float> ResidualGateLogits => _residualGateLogits;
    public Tensor<float> ExitWeight => _exitWeight;
    public Tensor<float> ExitBias => _exitBias;
    public IReadOnlyList<Tensor<float>> TrainableParameters => _trainableParameters;
    public ElasticLoopTelemetry? LastTelemetry => _lastTelemetry;

    /// <summary>
    /// Elastic loop depth <c>K in [1, MaxLoops]</c>. Can be adjusted dynamically between forward passes
    /// without changing parameter count or reallocating trunk weights.
    /// </summary>
    public int ActiveLoops
    {
        get => _config.ActiveLoops;
        set
        {
            if (value < 1 || value > _config.MaxLoops)
                throw new ArgumentOutOfRangeException(nameof(value), $"ActiveLoops must be in 1..{_config.MaxLoops}.");
            _config.ActiveLoops = value;
        }
    }

    public ElasticLoopedBlock(
        int layerIndex,
        int hiddenDim,
        ITuneBlock sharedBlock,
        ElasticLoopConfig? config = null,
        bool ownsTrunk = false)
        : this(layerIndex, hiddenDim, [sharedBlock ?? throw new ArgumentNullException(nameof(sharedBlock))], config, ownsTrunk)
    {
    }

    public ElasticLoopedBlock(
        int layerIndex,
        int hiddenDim,
        IReadOnlyList<ITuneBlock> sharedTrunk,
        ElasticLoopConfig? config = null,
        bool ownsTrunk = false)
    {
        ArgumentNullException.ThrowIfNull(sharedTrunk);
        if (sharedTrunk.Count == 0)
            throw new ArgumentException("Shared trunk must contain at least one ITuneBlock.", nameof(sharedTrunk));
        if (hiddenDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenDim), "HiddenDim must be positive.");

        _config = config is not null
            ? new ElasticLoopConfig
            {
                MaxLoops = config.MaxLoops,
                ActiveLoops = config.ActiveLoops,
                UseAnchorInjection = config.UseAnchorInjection,
                UseResidualGate = config.UseResidualGate,
                AnchorInitLogit = config.AnchorInitLogit,
                ResidualGateInitLogit = config.ResidualGateInitLogit,
                ExitBiasInit = config.ExitBiasInit,
                ExitThreshold = config.ExitThreshold,
                EnableDynamicEarlyExit = config.EnableDynamicEarlyExit
            }
            : new ElasticLoopConfig();
        _config.Validate();

        _layerIndex = layerIndex;
        _hiddenDim = hiddenDim;
        _sharedTrunk = sharedTrunk;
        _ownsTrunk = ownsTrunk;

        _anchorLogits = new Tensor<float>(_config.MaxLoops, 1);
        _residualGateLogits = new Tensor<float>(_config.MaxLoops, 1);
        _exitWeight = Tensor<float>.Zeros(_hiddenDim, 1);
        _exitBias = new Tensor<float>(_config.MaxLoops, 1);

        _anchorLogits.AsSpan().Fill(_config.AnchorInitLogit);
        _residualGateLogits.AsSpan().Fill(_config.ResidualGateInitLogit);
        _exitBias.AsSpan().Fill(_config.ExitBiasInit);

        _anchorLogits.RequiresGrad = true;
        _residualGateLogits.RequiresGrad = true;
        _exitWeight.RequiresGrad = true;
        _exitBias.RequiresGrad = true;

        _anchorLogits.Grad = Tensor<float>.Zeros(_config.MaxLoops, 1);
        _residualGateLogits.Grad = Tensor<float>.Zeros(_config.MaxLoops, 1);
        _exitWeight.Grad = Tensor<float>.Zeros(_hiddenDim, 1);
        _exitBias.Grad = Tensor<float>.Zeros(_config.MaxLoops, 1);

        for (int b = 0; b < _sharedTrunk.Count; b++)
        {
            _trainableParameters.AddRange(_sharedTrunk[b].TrainableParameters);
        }
        _trainableParameters.Add(_anchorLogits);
        _trainableParameters.Add(_residualGateLogits);
        _trainableParameters.Add(_exitWeight);
        _trainableParameters.Add(_exitBias);
    }

    public Tensor<float> Forward(Tensor<float> x, int seqLen, bool saveActivations, out IDisposable? state)
    {
        var output = Forward(x, seqLen, saveActivations, out ElasticLoopActivationState? loopState, out _);
        state = loopState;
        return output;
    }

    public Tensor<float> Forward(
        Tensor<float> x,
        int seqLen,
        bool saveActivations,
        out ElasticLoopActivationState? state,
        out ElasticLoopTelemetry telemetry)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(x);
        if (x.Rank != 2 || x.Shape[0] != seqLen || x.Shape[1] != _hiddenDim)
            throw new ArgumentException($"Expected input shape [{seqLen}, {_hiddenDim}], got [{string.Join(",", x.Shape)}].", nameof(x));

        int activeLoops = _config.ActiveLoops;
        int trunkLen = _sharedTrunk.Count;
        int elemCount = seqLen * _hiddenDim;

        var loopInputH = saveActivations ? new Tensor<float>[activeLoops] : null;
        var trunkInputU = saveActivations ? new Tensor<float>[activeLoops] : null;
        var trunkOutputY = saveActivations ? new Tensor<float>[activeLoops] : null;
        var meanPooledStates = saveActivations ? new float[activeLoops][] : null;
        var subInputs = saveActivations ? new Tensor<float>[activeLoops][] : null;
        var subStates = saveActivations ? new IDisposable?[activeLoops][] : null;
        var anchorBetas = new float[activeLoops];
        var residualGates = new float[activeLoops];
        var stepTelemetries = new List<ElasticLoopStepTelemetry>(activeLoops);

        var anchorSpan = _anchorLogits.AsSpan();
        var resGateSpan = _residualGateLogits.AsSpan();
        var exitBiasSpan = _exitBias.AsSpan();
        float* pExitW = _exitWeight.DataPointer;
        float* pX0 = x.DataPointer;

        Tensor<float> hCurr = x.Clone();
        float cumulativeHalt = 0f;
        int recommendedExit = activeLoops;
        bool earlyExited = false;
        int executedLoops = 0;

        try
        {
            for (int k = 0; k < activeLoops; k++)
            {
                executedLoops = k + 1;
                float beta = (_config.UseAnchorInjection && k > 0) ? Sigmoid(anchorSpan[k]) : 0f;
                float gate = _config.UseResidualGate ? Sigmoid(resGateSpan[k]) : 1.0f;
                anchorBetas[k] = beta;
                residualGates[k] = gate;

                Tensor<float> u;
                if (_config.UseAnchorInjection && k > 0)
                {
                    u = new Tensor<float>(seqLen, _hiddenDim);
                    BlendLinear(hCurr.DataPointer, pX0, u.DataPointer, 1.0f - beta, beta, elemCount);
                }
                else
                {
                    u = hCurr;
                }

                // Pass through shared trunk blocks
                Tensor<float>[]? stepSubInputs = saveActivations ? new Tensor<float>[trunkLen] : null;
                IDisposable?[]? stepSubStates = saveActivations ? new IDisposable?[trunkLen] : null;
                Tensor<float> cur = u;

                for (int b = 0; b < trunkLen; b++)
                {
                    if (stepSubInputs != null) stepSubInputs[b] = cur;
                    var next = _sharedTrunk[b].Forward(cur, seqLen, saveActivations, out IDisposable? subState);
                    if (stepSubStates != null) stepSubStates[b] = subState;

                    if (!saveActivations && !ReferenceEquals(cur, u) && !ReferenceEquals(cur, hCurr))
                    {
                        cur.Dispose();
                    }
                    cur = next;
                }

                Tensor<float> y = cur;
                Tensor<float> hNext;
                if (_config.UseResidualGate)
                {
                    hNext = new Tensor<float>(seqLen, _hiddenDim);
                    BlendLinear(hCurr.DataPointer, y.DataPointer, hNext.DataPointer, 1.0f - gate, gate, elemCount);
                }
                else
                {
                    hNext = y.Clone();
                }

                // Compute per-loop exit gate probability & convergence diagnostics
                float[]? pooledMean = saveActivations ? new float[_hiddenDim] : null;
                ComputeStepDiagnostics(
                    hCurr.DataPointer,
                    hNext.DataPointer,
                    pExitW,
                    exitBiasSpan[k],
                    seqLen,
                    _hiddenDim,
                    pooledMean,
                    out float exitProb,
                    out float relDelta,
                    out float cosSim,
                    out float l2Norm);

                float remaining = MathF.Max(0f, 1.0f - cumulativeHalt);
                cumulativeHalt = MathF.Min(1.0f, cumulativeHalt + remaining * exitProb);
                if (recommendedExit == activeLoops && cumulativeHalt >= _config.ExitThreshold)
                {
                    recommendedExit = k + 1;
                }

                stepTelemetries.Add(new ElasticLoopStepTelemetry(
                    LoopIndex: k,
                    AnchorWeight: beta,
                    ResidualGate: gate,
                    ExitProbability: exitProb,
                    CumulativeHaltMass: cumulativeHalt,
                    RelativeResidualDelta: relDelta,
                    ConsecutiveCosineSimilarity: cosSim,
                    StateL2Norm: l2Norm));

                if (saveActivations)
                {
                    loopInputH![k] = hCurr;
                    trunkInputU![k] = u;
                    trunkOutputY![k] = y;
                    meanPooledStates![k] = pooledMean!;
                    subInputs![k] = stepSubInputs!;
                    subStates![k] = stepSubStates!;
                }
                else
                {
                    if (!ReferenceEquals(u, hCurr)) u.Dispose();
                    hCurr.Dispose();
                    y.Dispose();
                }

                hCurr = hNext;

                if (!saveActivations && _config.EnableDynamicEarlyExit && cumulativeHalt >= _config.ExitThreshold && k + 1 < activeLoops)
                {
                    earlyExited = true;
                    break;
                }
            }

            telemetry = new ElasticLoopTelemetry(
                ActiveLoops: activeLoops,
                ExecutedLoops: executedLoops,
                RecommendedExitLoop: recommendedExit,
                EarlyExited: earlyExited,
                Steps: stepTelemetries);
            _lastTelemetry = telemetry;

            state = saveActivations
                ? new ElasticLoopActivationState(
                    executedLoops,
                    loopInputH!,
                    trunkInputU!,
                    trunkOutputY!,
                    meanPooledStates!,
                    subInputs!,
                    subStates!,
                    anchorBetas,
                    residualGates,
                    telemetry)
                : null;

            return hCurr;
        }
        catch
        {
            hCurr.Dispose();
            if (saveActivations)
            {
                for (int k = 0; k < executedLoops; k++)
                {
                    loopInputH?[k]?.Dispose();
                    if (trunkInputU != null && loopInputH != null && !ReferenceEquals(trunkInputU[k], loopInputH[k]))
                        trunkInputU[k]?.Dispose();
                    trunkOutputY?[k]?.Dispose();
                    if (subInputs?[k] != null)
                    {
                        for (int b = 1; b < subInputs[k].Length; b++)
                            subInputs[k][b]?.Dispose();
                    }
                    if (subStates?[k] != null)
                    {
                        for (int b = 0; b < subStates[k].Length; b++)
                            subStates[k][b]?.Dispose();
                    }
                }
            }
            throw;
        }
    }

    public Tensor<float> Backward(
        Tensor<float> dOutput,
        IDisposable state,
        Tensor<float> xInput,
        int seqLen,
        AutogradScratchWorkspace? workspace = null)
    {
        if (state is not ElasticLoopActivationState loopState)
            throw new ArgumentException($"Expected {nameof(ElasticLoopActivationState)} for layer {_layerIndex}.", nameof(state));
        return Backward(dOutput, loopState, xInput, seqLen, workspace);
    }

    /// <summary>
    /// Exact reverse-mode backpropagation through time (BPTT) across all executed loop iterations.
    /// Accumulates gradients into the shared trunk weights as well as <see cref="AnchorLogits"/> and
    /// <see cref="ResidualGateLogits"/>.
    /// </summary>
    public Tensor<float> Backward(
        Tensor<float> dOutput,
        ElasticLoopActivationState state,
        Tensor<float> xInput,
        int seqLen,
        AutogradScratchWorkspace? workspace = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(dOutput);
        ArgumentNullException.ThrowIfNull(state);
        ArgumentNullException.ThrowIfNull(xInput);
        if (dOutput.Rank != 2 || dOutput.Shape[0] != seqLen || dOutput.Shape[1] != _hiddenDim)
            throw new ArgumentException($"Expected dOutput shape [{seqLen}, {_hiddenDim}], got [{string.Join(",", dOutput.Shape)}].", nameof(dOutput));
        if (xInput.Rank != 2 || xInput.Shape[0] != seqLen || xInput.Shape[1] != _hiddenDim)
            throw new ArgumentException($"Expected xInput shape [{seqLen}, {_hiddenDim}], got [{string.Join(",", xInput.Shape)}].", nameof(xInput));

        int elemCount = seqLen * _hiddenDim;
        int trunkLen = _sharedTrunk.Count;
        var dAnchorGrad = _anchorLogits.Grad!.AsSpan();
        var dGateGrad = _residualGateLogits.Grad!.AsSpan();

        var dXTotal = Tensor<float>.Zeros(seqLen, _hiddenDim);
        Tensor<float> dH = dOutput.Clone();

        try
        {
            for (int k = state.ExecutedLoops - 1; k >= 0; k--)
            {
                float gate = state.ResidualGates[k];
                float beta = state.AnchorBetas[k];

                Tensor<float> dY;
                Tensor<float>? dHSkip = null;
                if (_config.UseResidualGate)
                {
                    dY = new Tensor<float>(seqLen, _hiddenDim);
                    dHSkip = new Tensor<float>(seqLen, _hiddenDim);
                    ScaleCopy(dH.DataPointer, dY.DataPointer, gate, elemCount);
                    ScaleCopy(dH.DataPointer, dHSkip.DataPointer, 1.0f - gate, elemCount);

                    float dotDiff = DotDiff(dH.DataPointer, state.TrunkOutputY[k].DataPointer, state.LoopInputH[k].DataPointer, elemCount);
                    dGateGrad[k] += dotDiff * gate * (1.0f - gate);
                }
                else
                {
                    dY = dH.Clone();
                }

                // Backprop through shared trunk in reverse block order
                Tensor<float> dCur = dY;
                for (int b = trunkLen - 1; b >= 0; b--)
                {
                    var dPrev = _sharedTrunk[b].Backward(
                        dCur,
                        state.SubBlockStates[k][b]!,
                        state.SubBlockInputs[k][b],
                        seqLen,
                        workspace);
                    dCur.Dispose();
                    dCur = dPrev;
                }

                Tensor<float> dU = dCur;
                dH.Dispose();

                if (k > 0)
                {
                    if (_config.UseAnchorInjection)
                    {
                        // u_k = (1 - beta) * h_k + beta * x_0
                        float dotAnchor = DotDiff(dU.DataPointer, xInput.DataPointer, state.LoopInputH[k].DataPointer, elemCount);
                        dAnchorGrad[k] += dotAnchor * beta * (1.0f - beta);

                        LoraKernels.AxpySimd(dXTotal.DataPointer, dU.DataPointer, beta, elemCount);

                        var dHPrev = dHSkip ?? Tensor<float>.Zeros(seqLen, _hiddenDim);
                        dHSkip = null;
                        LoraKernels.AxpySimd(dHPrev.DataPointer, dU.DataPointer, 1.0f - beta, elemCount);
                        dH = dHPrev;
                    }
                    else
                    {
                        var dHPrev = dHSkip ?? Tensor<float>.Zeros(seqLen, _hiddenDim);
                        dHSkip = null;
                        LoraKernels.AxpySimd(dHPrev.DataPointer, dU.DataPointer, 1.0f, elemCount);
                        dH = dHPrev;
                    }
                }
                else
                {
                    if (dHSkip != null)
                    {
                        LoraKernels.AxpySimd(dXTotal.DataPointer, dHSkip.DataPointer, 1.0f, elemCount);
                        dHSkip.Dispose();
                        dHSkip = null;
                    }
                    LoraKernels.AxpySimd(dXTotal.DataPointer, dU.DataPointer, 1.0f, elemCount);
                    dH = Tensor<float>.Zeros(1, 1); // loop ends
                }

                dU.Dispose();
                dHSkip?.Dispose();
            }

            dH.Dispose();
            return dXTotal;
        }
        catch
        {
            dH.Dispose();
            dXTotal.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Computes binary cross-entropy supervision loss for the per-loop exit gate (<see cref="ExitWeight"/> and
    /// <see cref="ExitBias"/>) targeting exit at 1-based <paramref name="targetExitLoop"/> and accumulates exact
    /// analytical gradients into <see cref="ExitWeight"/>.<c>Grad</c> and <see cref="ExitBias"/>.<c>Grad</c>.
    /// </summary>
    public float ComputeExitSupervisionLossAndBackward(
        ElasticLoopActivationState state,
        int targetExitLoop,
        float lossWeight = 1.0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(state);
        if (targetExitLoop < 1 || targetExitLoop > state.ExecutedLoops)
            throw new ArgumentOutOfRangeException(nameof(targetExitLoop), $"targetExitLoop must be in 1..{state.ExecutedLoops}.");
        if (!float.IsFinite(lossWeight) || lossWeight < 0f)
            throw new ArgumentOutOfRangeException(nameof(lossWeight), "lossWeight must be finite and non-negative.");

        var wGrad = _exitWeight.Grad!.AsSpan();
        var bGrad = _exitBias.Grad!.AsSpan();
        float invSteps = 1.0f / state.ExecutedLoops;
        double totalLoss = 0.0;

        for (int k = 0; k < state.ExecutedLoops; k++)
        {
            float p = Math.Clamp(state.Telemetry.Steps[k].ExitProbability, 1e-7f, 1.0f - 1e-7f);
            float target = (k + 1 >= targetExitLoop) ? 1.0f : 0.0f;
            double bce = -(target * Math.Log(p) + (1.0 - target) * Math.Log(1.0 - p));
            totalLoss += bce;

            float dLogit = lossWeight * invSteps * (p - target);
            bGrad[k] += dLogit;
            float[] pooled = state.MeanPooledStates[k];
            for (int d = 0; d < _hiddenDim; d++)
            {
                wGrad[d] += dLogit * pooled[d];
            }
        }

        return (float)(lossWeight * totalLoss * invSteps);
    }

    public void ConnectGpuWeights(Glacier.Tune.Gpu.GpuLoraEngine engine)
    {
        for (int b = 0; b < _sharedTrunk.Count; b++)
        {
            _sharedTrunk[b].ConnectGpuWeights(engine);
        }
    }

    public LoraAdapter? FindAdapter(string projectionName)
    {
        for (int b = 0; b < _sharedTrunk.Count; b++)
        {
            var found = _sharedTrunk[b].FindAdapter(projectionName);
            if (found != null) return found;
        }
        return null;
    }

    public int CountEnabledTensors()
    {
        int total = 0;
        for (int b = 0; b < _sharedTrunk.Count; b++)
            total += _sharedTrunk[b].CountEnabledTensors();
        return total;
    }

    public void WriteAdapterTensors(BinaryWriter bw)
    {
        for (int b = 0; b < _sharedTrunk.Count; b++)
            _sharedTrunk[b].WriteAdapterTensors(bw);
    }

    public void WriteManifestEntries(StreamWriter writer)
    {
        writer.WriteLine($"elastic_loop.layer.{_layerIndex}: active_loops={_config.ActiveLoops}, max_loops={_config.MaxLoops}, trunk_blocks={_sharedTrunk.Count}");
        for (int b = 0; b < _sharedTrunk.Count; b++)
            _sharedTrunk[b].WriteManifestEntries(writer);
    }

    private static float Sigmoid(float x)
    {
        if (x >= 20f) return 1f;
        if (x <= -20f) return 0f;
        return 1.0f / (1.0f + MathF.Exp(-x));
    }

    private static void BlendLinear(float* a, float* b, float* dst, float wa, float wb, int count)
    {
        for (int i = 0; i < count; i++)
        {
            dst[i] = wa * a[i] + wb * b[i];
        }
    }

    private static void ScaleCopy(float* src, float* dst, float scale, int count)
    {
        for (int i = 0; i < count; i++)
        {
            dst[i] = src[i] * scale;
        }
    }

    private static float DotDiff(float* g, float* a, float* b, int count)
    {
        double sum = 0.0;
        for (int i = 0; i < count; i++)
        {
            sum += (double)g[i] * (a[i] - b[i]);
        }
        return (float)sum;
    }

    private static void ComputeStepDiagnostics(
        float* hPrev,
        float* hNext,
        float* exitW,
        float exitBias,
        int seqLen,
        int hiddenDim,
        float[]? pooledMeanOut,
        out float exitProb,
        out float relDelta,
        out float cosSim,
        out float l2Norm)
    {
        double dotExit = 0.0;
        double invSeq = 1.0 / Math.Max(1, seqLen);
        for (int d = 0; d < hiddenDim; d++)
        {
            double meanD = 0.0;
            for (int t = 0; t < seqLen; t++)
            {
                meanD += hNext[(long)t * hiddenDim + d];
            }
            double meanVal = meanD * invSeq;
            if (pooledMeanOut != null) pooledMeanOut[d] = (float)meanVal;
            dotExit += meanVal * exitW[d];
        }
        exitProb = Sigmoid((float)dotExit + exitBias);

        int count = seqLen * hiddenDim;
        double diffSq = 0.0;
        double prevSq = 0.0;
        double nextSq = 0.0;
        double dot = 0.0;
        for (int i = 0; i < count; i++)
        {
            double a = hPrev[i];
            double b = hNext[i];
            double diff = b - a;
            diffSq += diff * diff;
            prevSq += a * a;
            nextSq += b * b;
            dot += a * b;
        }

        double prevNorm = Math.Sqrt(prevSq);
        double nextNorm = Math.Sqrt(nextSq);
        l2Norm = (float)nextNorm;
        relDelta = (float)(Math.Sqrt(diffSq) / (prevNorm + 1e-8));
        cosSim = (prevNorm > 1e-8 && nextNorm > 1e-8) ? (float)(dot / (prevNorm * nextNorm)) : 1.0f;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _anchorLogits.Dispose();
        _residualGateLogits.Dispose();
        _exitWeight.Dispose();
        _exitBias.Dispose();
        if (_ownsTrunk)
        {
            for (int b = 0; b < _sharedTrunk.Count; b++)
            {
                _sharedTrunk[b].Dispose();
            }
        }
    }
}
