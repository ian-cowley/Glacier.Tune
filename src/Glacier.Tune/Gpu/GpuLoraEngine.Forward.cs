namespace Glacier.Tune.Gpu;

using System;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tune.Kernels;
using Glacier.Tune.Model;

public sealed unsafe partial class GpuLoraEngine
{
    public bool SupportsForwardGemm(GgufType type) =>
        type is GgufType.Q4_K or GgufType.Q6_K or GgufType.Q8_0 or GgufType.Q4_0 or GgufType.F32;

    public void ForwardProjection(
        GgufType type,
        IntPtr dW,
        IntPtr dBias,
        Tensor<float> x,
        Tensor<float> output,
        int inFeatures,
        int outFeatures,
        int seqLen)
    {
        nuint bytesIn = (nuint)((long)seqLen * inFeatures * sizeof(float));
        nuint bytesOut = (nuint)((long)seqLen * outFeatures * sizeof(float));

        lock (_scratchLock)
        {
            if (bytesIn > _scratchXCap)
            {
                ReallocScratch(ref _dScratchX, ref _scratchXCap, checked(bytesIn * 2));
            }
            if (bytesOut > _scratchYCap)
            {
                ReallocScratch(ref _dScratchY, ref _scratchYCap, checked(bytesOut * 2));
            }

            CopyHtoD(_dScratchX, (IntPtr)x.DataPointer, bytesIn);
            LaunchGemmBatch(type, _dScratchY, _dScratchX, dW, inFeatures, outFeatures, seqLen, dBias);
            CopyDtoH((IntPtr)output.DataPointer, _dScratchY, bytesOut);
        }
    }

    public void ComputeLmHeadLogits(
        GgufType lmHeadType,
        IntPtr dLmHeadWeight,
        float* pValidHidden,
        float* pValidLogits,
        int hiddenDim,
        int vocabSize,
        int validCount)
    {
        nuint bytesIn = (nuint)((long)validCount * hiddenDim * sizeof(float));
        nuint bytesOut = (nuint)((long)validCount * vocabSize * sizeof(float));

        lock (_scratchLock)
        {
            if (bytesIn > _scratchXCap)
            {
                ReallocScratch(ref _dScratchX, ref _scratchXCap, checked(bytesIn * 2));
            }
            if (bytesOut > _scratchYCap)
            {
                ReallocScratch(ref _dScratchY, ref _scratchYCap, checked(bytesOut * 2));
            }

            CopyHtoD(_dScratchX, (IntPtr)pValidHidden, bytesIn);
            LaunchGemmBatch(lmHeadType, _dScratchY, _dScratchX, dLmHeadWeight, hiddenDim, vocabSize, validCount);
            CopyDtoH((IntPtr)pValidLogits, _dScratchY, bytesOut);
        }
    }

    public void LaunchGemmBatch(
        GgufType type,
        IntPtr dY,
        IntPtr dX,
        IntPtr dW,
        int kCols,
        int mRows,
        int batchSize,
        IntPtr dBias = default,
        IntPtr dResidual = default,
        IntPtr hStream = default)
    {
        if (_metal != null)
        {
            MetalDispatchGemmBatch(type, dY, dX, dW, kCols, mRows, batchSize, dBias, dResidual);
            return;
        }

        IntPtr fn = type switch
        {
            GgufType.Q4_K => _fnGemmQ4KBatch,
            GgufType.Q6_K => _fnGemmQ6KBatch,
            GgufType.Q8_0 => _fnGemmQ8_0Batch,
            GgufType.Q4_0 => _fnGemmQ4_0Batch,
            GgufType.F32 => _fnGemmF32Batch,
            _ => throw new NotSupportedException($"GPU batch GEMM does not support type {type}")
        };

        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);
        int tileTokens = type == GgufType.Q4_K ? 16 : 8;
        uint gridY = (uint)((batchSize + tileTokens - 1) / tileTokens);

        void** pArgs = stackalloc void*[8];
        pArgs[0] = &dY;
        pArgs[1] = &dX;
        pArgs[2] = &dW;
        pArgs[3] = &kCols;
        pArgs[4] = &mRows;
        pArgs[5] = &batchSize;
        pArgs[6] = &dBias;
        pArgs[7] = &dResidual;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            fn,
            gridX, gridY, 1,
            blockSize, 1, 1,
            0, hStream,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_batch)");
    }

    public void LaunchSwiglu(IntPtr dDst, IntPtr dGate, IntPtr dUp, int size)
    {
        if (_metal != null)
        {
            MetalDispatchSwiglu(dDst, dGate, dUp, size);
            return;
        }

        uint blockSize = 256;
        uint gridX = (uint)((size + 255) / 256);

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dGate;
        pArgs[1] = &dUp;
        pArgs[2] = &dDst;
        pArgs[3] = &size;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnSwiglu,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(swiglu_kernel)");
    }

    public void LaunchGemmSwigluBatch(
        IntPtr dDst,
        IntPtr dX,
        IntPtr dWGate,
        IntPtr dWUp,
        int kCols,
        int mRows,
        int batchSize)
    {
        if (_metal != null)
        {
            nuint ffnBytes = checked((nuint)((long)batchSize * mRows * sizeof(float)));
            EnsureFfnCapacity(0, ffnBytes);
            bool batched = TryBeginMetalBatch();
            try
            {
                MetalDispatchGemmBatch(GgufType.Q4_K, _dFfnGate, dX, dWGate, kCols, mRows, batchSize, IntPtr.Zero, IntPtr.Zero);
                MetalDispatchGemmBatch(GgufType.Q4_K, _dFfnUp, dX, dWUp, kCols, mRows, batchSize, IntPtr.Zero, IntPtr.Zero);
                MetalDispatchSwiglu(dDst, _dFfnGate, _dFfnUp, checked(batchSize * mRows));
            }
            catch
            {
                EndMetalBatch(batched, faulted: true);
                throw;
            }
            EndMetalBatch(batched);
            return;
        }

        uint blockSize = 128;
        uint numWarps = 4;
        uint gridX = (uint)((mRows + (int)numWarps - 1) / (int)numWarps);
        uint gridY = (uint)((batchSize + 15) / 16);

        void** pArgs = stackalloc void*[7];
        pArgs[0] = &dDst;
        pArgs[1] = &dX;
        pArgs[2] = &dWGate;
        pArgs[3] = &dWUp;
        pArgs[4] = &kCols;
        pArgs[5] = &mRows;
        pArgs[6] = &batchSize;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnGemmSwigluBatch,
            gridX, gridY, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(gemm_q4_k_swiglu_batch)");
    }

    public void LaunchVecAdd(IntPtr dA, IntPtr dB, int size)
    {
        if (_metal != null)
        {
            MetalDispatchVecAdd(dA, dB, size);
            return;
        }

        uint blockSize = 256;
        uint gridX = (uint)((size + 255) / 256);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dA;
        pArgs[1] = &dB;
        pArgs[2] = &size;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnVecAdd,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(vec_add_kernel)");
    }

    public void ForwardQKV(
        int layerIndex,
        Tensor<float> norm1X,
        Tensor<float> q,
        Tensor<float> k,
        Tensor<float> v,
        LoraAdapter qLora,
        LoraAdapter kLora,
        LoraAdapter vLora,
        int seqLen)
    {
        var lw = _weights.Layers[layerIndex];
        int hiddenDim = _weights.EmbeddingLength;
        int headDim = lw.HeadDim > 0 ? lw.HeadDim : _weights.HeadDim;
        int nHeadsKv = lw.HeadsKv > 0 ? lw.HeadsKv : _weights.HeadCountKv;
        int qDim = _weights.HeadCount * headDim;
        int kvDim = nHeadsKv * headDim;

        nuint normBytes = (nuint)((long)seqLen * hiddenDim * sizeof(float));
        nuint qBytes = (nuint)((long)seqLen * qDim * sizeof(float));
        nuint kvBytes = (nuint)((long)seqLen * kvDim * sizeof(float));

        lock (_scratchLock)
        {
            EnsureQkvCapacity(normBytes, qBytes, kvBytes);

            CopyHtoD(_dFfnNormX, (IntPtr)norm1X.DataPointer, normBytes);

            bool batched = TryBeginMetalBatch();
            try
            {
                LaunchGemmBatch(lw.QType, _dQBuf, _dFfnNormX, _dQLayers[layerIndex], hiddenDim, qDim, seqLen, _dQBiasLayers[layerIndex]);
                LaunchGemmBatch(lw.KType, _dKBuf, _dFfnNormX, _dKLayers[layerIndex], hiddenDim, kvDim, seqLen, _dKBiasLayers[layerIndex]);
                LaunchGemmBatch(lw.VType, _dVBuf, _dFfnNormX, _dVLayers[layerIndex], hiddenDim, kvDim, seqLen, _dVBiasLayers[layerIndex]);
            }
            catch
            {
                EndMetalBatch(batched, faulted: true);
                throw;
            }
            EndMetalBatch(batched);

            CopyDtoH((IntPtr)q.DataPointer, _dQBuf, qBytes);
            CopyDtoH((IntPtr)k.DataPointer, _dKBuf, kvBytes);
            CopyDtoH((IntPtr)v.DataPointer, _dVBuf, kvBytes);
        }

        AddLoraDeltaHost(norm1X, qLora, q);
        AddLoraDeltaHost(norm1X, kLora, k);
        AddLoraDeltaHost(norm1X, vLora, v);
    }

    public void ForwardFfn(
        int layerIndex,
        Tensor<float> norm2X,
        Tensor<float>? outGate,
        Tensor<float>? outUp,
        Tensor<float>? outHidden,
        Tensor<float> outDown,
        LoraAdapter gateLora,
        LoraAdapter upLora,
        LoraAdapter downLora,
        int seqLen)
    {
        int hiddenDim = _weights.EmbeddingLength;
        int ffnDim = _weights.FeedForwardLength;

        nuint normBytes = (nuint)((long)seqLen * hiddenDim * sizeof(float));
        nuint ffnBytes = (nuint)((long)seqLen * ffnDim * sizeof(float));
        int totalFfnElements = seqLen * ffnDim;

        var lw = _weights.Layers[layerIndex];
        bool gateZero = gateLora.IsZeroDelta;
        bool upZero = upLora.IsZeroDelta;
        bool downZero = downLora.IsZeroDelta;

        // Fast path: when Gate & Up LoRA deltas are identically zero (e.g., step 0 cold start or disabled adapters)
        if (gateZero && upZero)
        {
            Tensor<float>? tempHidden = (!downZero && outHidden == null) ? new Tensor<float>(seqLen, ffnDim) : null;
            try
            {
                lock (_scratchLock)
                {
                    EnsureFfnCapacity(normBytes, ffnBytes);
                    CopyHtoD(_dFfnNormX, (IntPtr)norm2X.DataPointer, normBytes);

                    bool batched = TryBeginMetalBatch();
                    try
                    {
                        if (!IsMetal && outGate == null && outUp == null && lw.FfnGateType == GgufType.Q4_K && lw.FfnUpType == GgufType.Q4_K)
                        {
                            LaunchGemmSwigluBatch(_dFfnHidden, _dFfnNormX, _dGateLayers[layerIndex], _dUpLayers[layerIndex], hiddenDim, ffnDim, seqLen);
                        }
                        else
                        {
                            LaunchGemmBatch(lw.FfnGateType, _dFfnGate, _dFfnNormX, _dGateLayers[layerIndex], hiddenDim, ffnDim, seqLen);
                            LaunchGemmBatch(lw.FfnUpType, _dFfnUp, _dFfnNormX, _dUpLayers[layerIndex], hiddenDim, ffnDim, seqLen);
                            LaunchSwiglu(_dFfnHidden, _dFfnGate, _dFfnUp, totalFfnElements);
                        }

                        LaunchGemmBatch(lw.FfnDownType, _dFfnDownOut, _dFfnHidden, _dDownLayers[layerIndex], ffnDim, hiddenDim, seqLen);
                    }
                    catch
                    {
                        EndMetalBatch(batched, faulted: true);
                        throw;
                    }
                    EndMetalBatch(batched);

                    if (outGate != null) CopyDtoH((IntPtr)outGate.DataPointer, _dFfnGate, ffnBytes);
                    if (outUp != null) CopyDtoH((IntPtr)outUp.DataPointer, _dFfnUp, ffnBytes);
                    Tensor<float>? hiddenTarget = outHidden ?? tempHidden;
                    if (hiddenTarget != null)
                    {
                        CopyDtoH((IntPtr)hiddenTarget.DataPointer, _dFfnHidden, ffnBytes);
                    }
                    CopyDtoH((IntPtr)outDown.DataPointer, _dFfnDownOut, normBytes);
                }

                if (!downZero)
                {
                    AddLoraDeltaHost((outHidden ?? tempHidden)!, downLora, outDown);
                }
            }
            finally
            {
                tempHidden?.Dispose();
            }
            return;
        }

        // Exact trained-adapter path: apply Gate & Up LoRA deltas BEFORE SwiGLU and Down projection
        Tensor<float> gateBuf = outGate ?? new Tensor<float>(seqLen, ffnDim);
        Tensor<float> upBuf = outUp ?? new Tensor<float>(seqLen, ffnDim);
        Tensor<float> hiddenBuf = outHidden ?? new Tensor<float>(seqLen, ffnDim);

        try
        {
            lock (_scratchLock)
            {
                EnsureFfnCapacity(normBytes, ffnBytes);
                CopyHtoD(_dFfnNormX, (IntPtr)norm2X.DataPointer, normBytes);
                bool batched = TryBeginMetalBatch();
                try
                {
                    LaunchGemmBatch(lw.FfnGateType, _dFfnGate, _dFfnNormX, _dGateLayers[layerIndex], hiddenDim, ffnDim, seqLen);
                    LaunchGemmBatch(lw.FfnUpType, _dFfnUp, _dFfnNormX, _dUpLayers[layerIndex], hiddenDim, ffnDim, seqLen);
                }
                catch
                {
                    EndMetalBatch(batched, faulted: true);
                    throw;
                }
                EndMetalBatch(batched);
                CopyDtoH((IntPtr)gateBuf.DataPointer, _dFfnGate, ffnBytes);
                CopyDtoH((IntPtr)upBuf.DataPointer, _dFfnUp, ffnBytes);
            }

            if (!gateZero) AddLoraDeltaHost(norm2X, gateLora, gateBuf);
            if (!upZero) AddLoraDeltaHost(norm2X, upLora, upBuf);

            SwiGluKernel.Forward(
                (float*)gateBuf.DataPointer,
                (float*)upBuf.DataPointer,
                (float*)hiddenBuf.DataPointer,
                totalFfnElements);

            lock (_scratchLock)
            {
                EnsureFfnCapacity(normBytes, ffnBytes);
                CopyHtoD(_dFfnHidden, (IntPtr)hiddenBuf.DataPointer, ffnBytes);
                LaunchGemmBatch(lw.FfnDownType, _dFfnDownOut, _dFfnHidden, _dDownLayers[layerIndex], ffnDim, hiddenDim, seqLen);
                CopyDtoH((IntPtr)outDown.DataPointer, _dFfnDownOut, normBytes);
            }

            if (!downZero)
            {
                AddLoraDeltaHost(hiddenBuf, downLora, outDown);
            }
        }
        finally
        {
            if (outGate == null) gateBuf.Dispose();
            if (outUp == null) upBuf.Dispose();
            if (outHidden == null) hiddenBuf.Dispose();
        }
    }

    private static void AddLoraDeltaHost(Tensor<float> x, LoraAdapter adapter, Tensor<float> output)
    {
        if (!adapter.IsEnabled || adapter.IsZeroDelta) return;

        if (x.IsContiguous && output.IsContiguous && adapter.AdapterA.IsContiguous && adapter.AdapterB.IsContiguous)
        {
            int seqLen = x.Shape[0];
            int inFeatures = adapter.AdapterA.Shape[0];
            int outFeatures = adapter.AdapterB.Shape[1];
            int rank = adapter.AdapterA.Shape[1];
            LoraKernels.ApplyLoraDelta(
                x.DataPointer,
                adapter.AdapterA.DataPointer,
                adapter.AdapterB.DataPointer,
                output.DataPointer,
                seqLen,
                inFeatures,
                outFeatures,
                rank,
                adapter.Scaling);
            if (adapter.HasPissaResidual)
            {
                LoraKernels.ApplyLoraDelta(
                    x.DataPointer,
                    adapter.PissaBaseA!.DataPointer,
                    adapter.PissaBaseB!.DataPointer,
                    output.DataPointer,
                    seqLen,
                    inFeatures,
                    outFeatures,
                    rank,
                    -adapter.Scaling);
            }
            return;
        }

        using var lowRank = TensorOps.MatMul(x, adapter.AdapterA, GpuTarget.Cpu);
        using var delta = TensorOps.MatMul(lowRank, adapter.AdapterB, GpuTarget.Cpu);
        using var scaled = TensorOps.Scale(delta, adapter.Scaling);

        var outSpan = output.AsSpan();
        var deltaSpan = scaled.AsSpan();
        for (int i = 0; i < outSpan.Length; i++)
        {
            outSpan[i] += deltaSpan[i];
        }

        if (adapter.HasPissaResidual)
        {
            using var pissaLr = TensorOps.MatMul(x, adapter.PissaBaseA!, GpuTarget.Cpu);
            using var pissaDelta = TensorOps.MatMul(pissaLr, adapter.PissaBaseB!, GpuTarget.Cpu);
            using var pissaScaled = TensorOps.Scale(pissaDelta, -adapter.Scaling);
            var pissaSpan = pissaScaled.AsSpan();
            for (int i = 0; i < outSpan.Length; i++)
            {
                outSpan[i] += pissaSpan[i];
            }
        }
    }

    private static int AttnTileBc(int headDim) =>
        headDim <= 128 ? 32 : (headDim <= 256 ? 16 : (headDim <= 512 ? 8 : 4));

    public void LaunchRmsNormBatch(IntPtr dX, IntPtr dWeight, IntPtr dDst, int batchSize, int size, float eps)
    {
        if (_metal != null)
        {
            MetalDispatchRmsNormBatch(dX, dWeight, dDst, batchSize, size, eps);
            return;
        }

        uint blockSize = 256;
        uint gridX = (uint)batchSize;

        void** pArgs = stackalloc void*[5];
        pArgs[0] = &dX;
        pArgs[1] = &dWeight;
        pArgs[2] = &dDst;
        pArgs[3] = &size;
        pArgs[4] = &eps;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnRmsNormBatch,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rms_norm_batch)");
    }

    public void LaunchResAddOut(IntPtr dDst, IntPtr dA, IntPtr dB, int totalElements)
    {
        if (totalElements <= 0) return;
        if (_metal != null)
        {
            MetalDispatchResAddOut(dDst, dA, dB, totalElements);
            return;
        }

        uint blockSize = 256;
        uint gridX = (uint)((totalElements + 255) / 256);

        void** pArgs = stackalloc void*[4];
        pArgs[0] = &dDst;
        pArgs[1] = &dA;
        pArgs[2] = &dB;
        pArgs[3] = &totalElements;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnResAddOut,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(tune_res_add_out)");
    }

    public void LaunchScaleBuf(IntPtr dBuf, float scale, int totalElements)
    {
        if (totalElements <= 0) return;
        if (_metal != null)
        {
            MetalDispatchScaleBuf(dBuf, scale, totalElements);
            return;
        }

        uint blockSize = 256;
        uint gridX = (uint)((totalElements + 255) / 256);

        void** pArgs = stackalloc void*[3];
        pArgs[0] = &dBuf;
        pArgs[1] = &scale;
        pArgs[2] = &totalElements;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnScaleBuf,
            gridX, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(tune_scale_buf)");
    }

    public void LaunchLoraForward(LoraAdapter adapter, IntPtr dX, IntPtr dY, int seqLen)
    {
        if (!adapter.IsEnabled || adapter.IsZeroDelta) return;

        int inFeatures = adapter.InFeatures;
        int outFeatures = adapter.OutFeatures;
        int rank = adapter.Rank;
        float scaling = adapter.Scaling;

        lock (_scratchLock)
        {
            if (!_loraBuffers.TryGetValue(adapter, out var state))
            {
                BeginResidentStep([adapter]);
                state = _loraBuffers[adapter];
            }

            EnsureLoraTempCapacity(seqLen, rank);
            IntPtr dA = state.DA;
            IntPtr dB = state.DB;
            IntPtr dLr = _dLoraTemp;

            if (_metal != null)
            {
                MetalDispatchLoraForward(dX, dA, dB, dLr, dY, seqLen, inFeatures, outFeatures, rank, scaling);
                if (adapter.HasPissaResidual && state.DPissaA != IntPtr.Zero && state.DPissaB != IntPtr.Zero)
                {
                    MetalDispatchLoraForward(dX, state.DPissaA, state.DPissaB, dLr, dY, seqLen, inFeatures, outFeatures, rank, -scaling);
                }
                return;
            }

            _driver!.MakeCurrent();

            void** pProjArgs = stackalloc void*[6];
            pProjArgs[0] = &dX;
            pProjArgs[1] = &dA;
            pProjArgs[2] = &dLr;
            pProjArgs[3] = &seqLen;
            pProjArgs[4] = &inFeatures;
            pProjArgs[5] = &rank;

            _driver.Check(_driver.LaunchKernel(
                _fnLoraProjLr,
                (uint)rank, (uint)seqLen, 1,
                256, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pProjArgs,
                IntPtr.Zero), "LaunchKernel(tune_lora_proj_lr)");

            void** pAddArgs = stackalloc void*[7];
            pAddArgs[0] = &dY;
            pAddArgs[1] = &dLr;
            pAddArgs[2] = &dB;
            pAddArgs[3] = &seqLen;
            pAddArgs[4] = &outFeatures;
            pAddArgs[5] = &rank;
            pAddArgs[6] = &scaling;

            uint gridX = (uint)((outFeatures + 255) / 256);
            _driver.Check(_driver.LaunchKernel(
                _fnLoraAddB,
                gridX, (uint)seqLen, 1,
                256, 1, 1,
                0, IntPtr.Zero,
                (IntPtr)pAddArgs,
                IntPtr.Zero), "LaunchKernel(tune_lora_add_b)");

            if (adapter.HasPissaResidual && state.DPissaA != IntPtr.Zero && state.DPissaB != IntPtr.Zero)
            {
                IntPtr dPissaA = state.DPissaA;
                IntPtr dPissaB = state.DPissaB;
                float negScaling = -scaling;
                pProjArgs[1] = &dPissaA;
                _driver.Check(_driver.LaunchKernel(
                    _fnLoraProjLr,
                    (uint)rank, (uint)seqLen, 1,
                    256, 1, 1,
                    0, IntPtr.Zero,
                    (IntPtr)pProjArgs,
                    IntPtr.Zero), "LaunchKernel(tune_pissa_proj_lr)");

                pAddArgs[2] = &dPissaB;
                pAddArgs[6] = &negScaling;
                _driver.Check(_driver.LaunchKernel(
                    _fnLoraAddB,
                    gridX, (uint)seqLen, 1,
                    256, 1, 1,
                    0, IntPtr.Zero,
                    (IntPtr)pAddArgs,
                    IntPtr.Zero), "LaunchKernel(tune_pissa_add_b)");
            }
        }
    }

    public void LaunchRopeBatch(IntPtr dQ, IntPtr dK, int nHeadsQ, int nHeadsKv, int headDim, int seqLen, float freqBase, float freqScale = 1.0f)
    {
        if (_metal != null)
        {
            MetalDispatchRopeBatch(dQ, dK, nHeadsQ, nHeadsKv, headDim, seqLen, freqBase, freqScale);
            return;
        }

        int halfDim = headDim / 2;
        int totalHalf = (nHeadsQ + nHeadsKv) * halfDim;
        int totalAll = totalHalf * seqLen;
        uint blockSize = 256;
        uint gridSize = (uint)((totalAll + (int)blockSize - 1) / (int)blockSize);

        int startPos = 0;
        int batchSize = seqLen;

        void** pArgs = stackalloc void*[9];
        pArgs[0] = &dQ;
        pArgs[1] = &dK;
        pArgs[2] = &nHeadsQ;
        pArgs[3] = &nHeadsKv;
        pArgs[4] = &headDim;
        pArgs[5] = &startPos;
        pArgs[6] = &batchSize;
        pArgs[7] = &freqBase;
        pArgs[8] = &freqScale;

        _driver!.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnRopeBatch,
            gridSize, 1, 1,
            blockSize, 1, 1,
            0, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(rope_batch)");
    }

    public void LaunchAttnTrainFwd(
        IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dAttnOut, IntPtr dLseOut,
        int seqLen, int nHeadsQ, int nHeadsKv, int headDim, float scale)
    {
        if (headDim <= 0 || headDim > 1024)
            throw new ArgumentOutOfRangeException(nameof(headDim), $"GPU training attention requires 1 <= headDim <= 1024, got {headDim}.");

        if (_metal != null)
        {
            MetalDispatchAttnTrainFwd(dQ, dK, dV, dAttnOut, dLseOut, seqLen, nHeadsQ, nHeadsKv, headDim, scale);
            return;
        }

        int warp = Math.Max(32, _driver!.WarpSize);
        uint blockSize = (uint)(((headDim + warp - 1) / warp) * warp);
        uint gridX = (uint)nHeadsQ;
        uint gridY = (uint)seqLen;
        int bc = AttnTileBc(headDim);
        uint sharedMemBytes = (uint)(2 * bc * headDim * sizeof(float));

        void** pArgs = stackalloc void*[10];
        pArgs[0] = &dQ;
        pArgs[1] = &dK;
        pArgs[2] = &dV;
        pArgs[3] = &dAttnOut;
        pArgs[4] = &dLseOut;
        pArgs[5] = &seqLen;
        pArgs[6] = &nHeadsQ;
        pArgs[7] = &nHeadsKv;
        pArgs[8] = &headDim;
        pArgs[9] = &scale;

        _driver.MakeCurrent();
        _driver.Check(_driver.LaunchKernel(
            _fnAttnTrainFwd,
            gridX, gridY, 1,
            blockSize, 1, 1,
            sharedMemBytes, IntPtr.Zero,
            (IntPtr)pArgs,
            IntPtr.Zero), "LaunchKernel(tune_attn_causal_gqa_fwd)");
    }

    public void ForwardAttention(
        int layerIndex,
        Tensor<float> q,
        Tensor<float> k,
        Tensor<float> v,
        Tensor<float> attnOut,
        Tensor<float>? attnLse,
        int seqLen,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float ropeFreqBase)
    {
        int qDim = nHeadsQ * headDim;
        int kvDim = nHeadsKv * headDim;
        nuint qBytes = (nuint)((long)seqLen * qDim * sizeof(float));
        nuint kvBytes = (nuint)((long)seqLen * kvDim * sizeof(float));
        float scale = 1.0f / MathF.Sqrt(headDim);

        lock (_scratchLock)
        {
            EnsureAttnCapacity(seqLen, nHeadsQ, nHeadsKv, headDim);

            CopyHtoD(_dQBuf, (IntPtr)q.DataPointer, qBytes);
            CopyHtoD(_dKBuf, (IntPtr)k.DataPointer, kvBytes);
            CopyHtoD(_dVBuf, (IntPtr)v.DataPointer, kvBytes);

            IntPtr dLse = attnLse != null ? _dAttnLse : IntPtr.Zero;
            bool batched = TryBeginMetalBatch();
            try
            {
                LaunchRopeBatch(_dQBuf, _dKBuf, nHeadsQ, nHeadsKv, headDim, seqLen, ropeFreqBase, 1.0f);
                LaunchAttnTrainFwd(_dQBuf, _dKBuf, _dVBuf, _dAttnOut, dLse, seqLen, nHeadsQ, nHeadsKv, headDim, scale);
            }
            catch
            {
                EndMetalBatch(batched, faulted: true);
                throw;
            }
            EndMetalBatch(batched);

            if (attnLse != null)
            {
                CopyDtoH((IntPtr)q.DataPointer, _dQBuf, qBytes);
                CopyDtoH((IntPtr)k.DataPointer, _dKBuf, kvBytes);
            }

            CopyDtoH((IntPtr)attnOut.DataPointer, _dAttnOut, qBytes);
            if (attnLse != null)
            {
                nuint lseBytes = (nuint)((long)nHeadsQ * seqLen * sizeof(float));
                CopyDtoH((IntPtr)attnLse.DataPointer, _dAttnLse, lseBytes);
            }
        }
    }
}
