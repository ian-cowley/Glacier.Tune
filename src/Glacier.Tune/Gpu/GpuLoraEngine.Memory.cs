namespace Glacier.Tune.Gpu;

using System;
using System.Collections.Generic;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Inference.Gpu;
using Glacier.Tensor.Core;
using Glacier.Tune.Model;

public sealed unsafe partial class GpuLoraEngine
{
    private GpuDeviceType ResolveBufferDeviceType() =>
        _driver.IsHip
            ? (_driver.ArchString.StartsWith("gfx115", StringComparison.OrdinalIgnoreCase)
                ? GpuDeviceType.AmdIntegratedApu
                : GpuDeviceType.AmdDiscrete)
            : GpuDeviceType.NvidiaDiscrete;

    public DeviceResidentTensor<float> AllocateResident(params ReadOnlySpan<int> shape)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var s = new Shape8(shape);
        long elemCountLong = checked((long)s.ElementCount);
        int elemCount = checked((int)elemCountLong);
        nuint bytes = checked((nuint)(elemCountLong * sizeof(float)));

        _driver.MakeCurrent();
        IntPtr dPtr = _driver.AllocateDevice(bytes);
        var buf = new GpuBuffer<float>(
            dPtr,
            (ulong)dPtr,
            elemCount,
            ResolveBufferDeviceType(),
            freeAction: ptr =>
            {
                if (_disposed || _driver.Handle == IntPtr.Zero) return;
                _driver.MakeCurrent();
                _driver.FreeDevice(ptr);
            });
        return new DeviceResidentTensor<float>(buf, s, Shape8.ComputeContiguousStrides(in s), 0);
    }

    public DeviceResidentTensor<float> WrapNonOwningResident(IntPtr dPtr, params ReadOnlySpan<int> shape)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var s = new Shape8(shape);
        int elemCount = checked((int)s.ElementCount);
        _driver.MakeCurrent();
        var buf = new GpuBuffer<float>(
            dPtr,
            (ulong)dPtr,
            elemCount,
            ResolveBufferDeviceType(),
            freeAction: static _ => { });
        return new DeviceResidentTensor<float>(buf, s, Shape8.ComputeContiguousStrides(in s), 0);
    }

    public void ZeroResident(DeviceResidentTensor<float> tensor)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(tensor);
        _driver.MakeCurrent();
        nuint bytes = checked((nuint)((long)tensor.ElementCount * sizeof(float)));
        if (bytes > 0)
        {
            _driver.Check(_driver.MemsetD8(tensor.DevicePointer, 0, bytes), "MemsetD8(ZeroResident)");
        }
    }

    public void CopyHostToResident(float* pSrc, DeviceResidentTensor<float> dst)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(dst);
        nuint bytes = checked((nuint)((long)dst.ElementCount * sizeof(float)));
        if (bytes > 0)
        {
            _driver.MakeCurrent();
            _driver.CopyToDevice(dst.DevicePointer, (IntPtr)pSrc, bytes);
        }
    }

    public void CopyResidentToHost(DeviceResidentTensor<float> src, float* pDst)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(src);
        nuint bytes = checked((nuint)((long)src.ElementCount * sizeof(float)));
        if (bytes > 0)
        {
            _driver.MakeCurrent();
            _driver.CopyToHost((IntPtr)pDst, src.DevicePointer, bytes);
        }
    }

    public void BeginResidentStep(IEnumerable<LoraAdapter> adapters)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _driver.MakeCurrent();
        lock (_scratchLock)
        {
            foreach (var adapter in adapters)
            {
                if (!adapter.IsEnabled) continue;

                nuint aBytes = checked((nuint)((long)adapter.AdapterA.ElementCount * sizeof(float)));
                nuint bBytes = checked((nuint)((long)adapter.AdapterB.ElementCount * sizeof(float)));
                if (!_loraBuffers.TryGetValue(adapter, out var state))
                {
                    state = new LoraGpuBuffers
                    {
                        DA = _driver.AllocateDevice(aBytes),
                        DB = _driver.AllocateDevice(bBytes),
                        DGradA = _driver.AllocateDevice(aBytes),
                        DGradB = _driver.AllocateDevice(bBytes),
                        ABytes = aBytes,
                        BBytes = bBytes
                    };
                    _loraBuffers[adapter] = state;
                }

                _driver.CopyToDevice(state.DA, (IntPtr)adapter.AdapterA.DataPointer, aBytes);
                _driver.CopyToDevice(state.DB, (IntPtr)adapter.AdapterB.DataPointer, bBytes);
                _driver.Check(_driver.MemsetD8(state.DGradA, 0, aBytes), "MemsetD8(dGradA)");
                _driver.Check(_driver.MemsetD8(state.DGradB, 0, bBytes), "MemsetD8(dGradB)");
            }
        }
    }

    public void EndResidentStep(IEnumerable<LoraAdapter> adapters)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _driver.MakeCurrent();

        int maxElems = 0;
        foreach (var adapter in adapters)
        {
            if (!adapter.IsEnabled) continue;
            maxElems = Math.Max(maxElems, (int)Math.Max(adapter.AdapterA.ElementCount, adapter.AdapterB.ElementCount));
        }
        if (maxElems == 0) return;

        float[] scratch = System.Buffers.ArrayPool<float>.Shared.Rent(maxElems);
        try
        {
            fixed (float* pScratch = scratch)
            {
                lock (_scratchLock)
                {
                    foreach (var adapter in adapters)
                    {
                        if (!adapter.IsEnabled) continue;
                        if (!_loraBuffers.TryGetValue(adapter, out var state)) continue;

                        if (adapter.AdapterA.Grad != null)
                        {
                            _driver.CopyToHost((IntPtr)pScratch, state.DGradA, state.ABytes);
                            AddSpan(adapter.AdapterA.Grad.DataPointer, pScratch, (int)adapter.AdapterA.ElementCount);
                        }
                        if (adapter.AdapterB.Grad != null)
                        {
                            _driver.CopyToHost((IntPtr)pScratch, state.DGradB, state.BBytes);
                            AddSpan(adapter.AdapterB.Grad.DataPointer, pScratch, (int)adapter.AdapterB.ElementCount);
                        }
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scratch);
        }
    }

    private static void AddSpan(float* dst, float* src, int count)
    {
        for (int i = 0; i < count; i++)
        {
            dst[i] += src[i];
        }
    }

    private void EnsureLoraTempCapacity(int seqLen, int rank)
    {
        nuint needed = checked((nuint)((long)seqLen * rank * sizeof(float)));
        if (needed > _loraTempCap)
        {
            _driver.FreeDevice(_dLoraTemp);
            _loraTempCap = needed * 2;
            _dLoraTemp = _driver.AllocateDevice(_loraTempCap);
        }
    }

    private void EnsureCeCapacity(int validCount)
    {
        int cap = Math.Max(16, validCount);
        if (cap <= _ceTokenCap) return;

        _driver.FreeDevice(_dCeMax);
        _driver.FreeDevice(_dCeArgMax);
        _driver.FreeDevice(_dCeSumOther);
        _driver.FreeDevice(_dCeTargetLogits);
        _driver.FreeDevice(_dCeInvDenom);
        _driver.FreeDevice(_dCeLosses);
        _driver.FreeDevice(_dCeTargetIds);

        _ceTokenCap = cap * 2;
        nuint c = (nuint)_ceTokenCap;
        _dCeMax = _driver.AllocateDevice(c * sizeof(float));
        _dCeArgMax = _driver.AllocateDevice(c * sizeof(int));
        _dCeSumOther = _driver.AllocateDevice(c * sizeof(double));
        _dCeTargetLogits = _driver.AllocateDevice(c * sizeof(float));
        _dCeInvDenom = _driver.AllocateDevice(c * sizeof(double));
        _dCeLosses = _driver.AllocateDevice(c * sizeof(float));
        _dCeTargetIds = _driver.AllocateDevice(c * sizeof(int));
    }

    private void EnsureFfnCapacity(nuint normBytes, nuint ffnBytes)
    {
        if (normBytes > _ffnNormXCap)
        {
            _driver.FreeDevice(_dFfnNormX);
            _driver.FreeDevice(_dFfnDownOut);
            _ffnNormXCap = normBytes * 2;
            _ffnDownOutCap = _ffnNormXCap;
            _dFfnNormX = _driver.AllocateDevice(_ffnNormXCap);
            _dFfnDownOut = _driver.AllocateDevice(_ffnNormXCap);
        }
        if (ffnBytes > _ffnGateCap)
        {
            _driver.FreeDevice(_dFfnGate);
            _driver.FreeDevice(_dFfnUp);
            _driver.FreeDevice(_dFfnHidden);
            _ffnGateCap = ffnBytes * 2;
            _ffnUpCap = _ffnGateCap;
            _ffnHiddenCap = _ffnGateCap;
            _dFfnGate = _driver.AllocateDevice(_ffnGateCap);
            _dFfnUp = _driver.AllocateDevice(_ffnGateCap);
            _dFfnHidden = _driver.AllocateDevice(_ffnGateCap);
        }
    }

    private void EnsureQkvCapacity(nuint normBytes, nuint qBytes, nuint kvBytes)
    {
        if (normBytes > _ffnNormXCap)
        {
            _driver.FreeDevice(_dFfnNormX);
            _driver.FreeDevice(_dFfnDownOut);
            _ffnNormXCap = normBytes * 2;
            _ffnDownOutCap = _ffnNormXCap;
            _dFfnNormX = _driver.AllocateDevice(_ffnNormXCap);
            _dFfnDownOut = _driver.AllocateDevice(_ffnNormXCap);
        }
        if (qBytes > _qBufCap)
        {
            _driver.FreeDevice(_dQBuf);
            _qBufCap = qBytes * 2;
            _dQBuf = _driver.AllocateDevice(_qBufCap);
        }
        if (kvBytes > _kBufCap)
        {
            _driver.FreeDevice(_dKBuf);
            _driver.FreeDevice(_dVBuf);
            _kBufCap = kvBytes * 2;
            _vBufCap = _kBufCap;
            _dKBuf = _driver.AllocateDevice(_kBufCap);
            _dVBuf = _driver.AllocateDevice(_kBufCap);
        }
    }

    private void EnsureAttnCapacity(int seqLen, int nHeadsQ, int nHeadsKv, int headDim)
    {
        int qDim = nHeadsQ * headDim;
        int kvDim = nHeadsKv * headDim;
        nuint attnOutBytes = (nuint)((long)seqLen * qDim * sizeof(float));
        nuint lseBytes = (nuint)((long)nHeadsQ * seqLen * sizeof(float));
        nuint kvBytes = (nuint)((long)seqLen * kvDim * sizeof(float));

        if (attnOutBytes > _qBufCap)
        {
            _driver.FreeDevice(_dQBuf);
            _qBufCap = attnOutBytes * 2;
            _dQBuf = _driver.AllocateDevice(_qBufCap);
        }
        if (kvBytes > _kBufCap)
        {
            _driver.FreeDevice(_dKBuf);
            _driver.FreeDevice(_dVBuf);
            _kBufCap = kvBytes * 2;
            _vBufCap = _kBufCap;
            _dKBuf = _driver.AllocateDevice(_kBufCap);
            _dVBuf = _driver.AllocateDevice(_kBufCap);
        }

        if (attnOutBytes > _attnOutCap)
        {
            _driver.FreeDevice(_dAttnOut);
            _attnOutCap = attnOutBytes * 2;
            _dAttnOut = _driver.AllocateDevice(_attnOutCap);
        }
        if (lseBytes > _attnLseCap)
        {
            _driver.FreeDevice(_dAttnLse);
            _driver.FreeDevice(_dAttnD);
            _attnLseCap = lseBytes * 2;
            _attnDCap = _attnLseCap;
            _dAttnLse = _driver.AllocateDevice(_attnLseCap);
            _dAttnD = _driver.AllocateDevice(_attnDCap);
        }
        if (attnOutBytes > _dqCap)
        {
            _driver.FreeDevice(_dDq);
            _dqCap = attnOutBytes * 2;
            _dDq = _driver.AllocateDevice(_dqCap);
        }
        if (kvBytes > _dkCap)
        {
            _driver.FreeDevice(_dDk);
            _driver.FreeDevice(_dDv);
            _dkCap = kvBytes * 2;
            _dvCap = _dkCap;
            _dDk = _driver.AllocateDevice(_dkCap);
            _dDv = _driver.AllocateDevice(_dvCap);
        }
    }
}
