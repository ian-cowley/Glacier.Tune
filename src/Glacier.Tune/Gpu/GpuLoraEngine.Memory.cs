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

    private readonly object _lifecycleLock = new();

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
                lock (_lifecycleLock)
                {
                    if (_disposed || _driver.Handle == IntPtr.Zero) return;
                    _driver.MakeCurrent();
                    _driver.FreeDevice(ptr);
                }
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
                    IntPtr dA = IntPtr.Zero;
                    IntPtr dB = IntPtr.Zero;
                    IntPtr dGradA = IntPtr.Zero;
                    IntPtr dGradB = IntPtr.Zero;
                    try
                    {
                        dA = _driver.AllocateDevice(aBytes);
                        dB = _driver.AllocateDevice(bBytes);
                        dGradA = _driver.AllocateDevice(aBytes);
                        dGradB = _driver.AllocateDevice(bBytes);
                    }
                    catch
                    {
                        if (dGradB != IntPtr.Zero) _driver.FreeDevice(dGradB);
                        if (dGradA != IntPtr.Zero) _driver.FreeDevice(dGradA);
                        if (dB != IntPtr.Zero) _driver.FreeDevice(dB);
                        if (dA != IntPtr.Zero) _driver.FreeDevice(dA);
                        throw;
                    }

                    state = new LoraGpuBuffers
                    {
                        DA = dA,
                        DB = dB,
                        DGradA = dGradA,
                        DGradB = dGradB,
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

    private void FreeAndZero(ref IntPtr ptr, ref nuint cap)
    {
        IntPtr old = ptr;
        ptr = IntPtr.Zero;
        cap = 0;
        if (old != IntPtr.Zero)
        {
            _driver.FreeDevice(old);
        }
    }

    private void ReallocScratch(ref IntPtr ptr, ref nuint cap, nuint newCap)
    {
        FreeAndZero(ref ptr, ref cap);
        IntPtr next = _driver.AllocateDevice(newCap);
        ptr = next;
        cap = newCap;
    }

    private void EnsureLoraTempCapacity(int seqLen, int rank)
    {
        nuint needed = checked((nuint)((long)seqLen * rank * sizeof(float)));
        if (needed > _loraTempCap)
        {
            ReallocScratch(ref _dLoraTemp, ref _loraTempCap, checked(needed * 2));
        }
    }

    private void EnsureCeCapacity(int validCount)
    {
        int cap = Math.Max(16, validCount);
        if (cap <= _ceTokenCap) return;

        // Zero all pointers and capacity before allocating so OOM never causes double-free on Dispose.
        _ceTokenCap = 0;
        IntPtr oldMax = _dCeMax; _dCeMax = IntPtr.Zero;
        IntPtr oldArgMax = _dCeArgMax; _dCeArgMax = IntPtr.Zero;
        IntPtr oldSumOther = _dCeSumOther; _dCeSumOther = IntPtr.Zero;
        IntPtr oldTargetLogits = _dCeTargetLogits; _dCeTargetLogits = IntPtr.Zero;
        IntPtr oldInvDenom = _dCeInvDenom; _dCeInvDenom = IntPtr.Zero;
        IntPtr oldLosses = _dCeLosses; _dCeLosses = IntPtr.Zero;
        IntPtr oldTargetIds = _dCeTargetIds; _dCeTargetIds = IntPtr.Zero;

        _driver.FreeDevice(oldMax);
        _driver.FreeDevice(oldArgMax);
        _driver.FreeDevice(oldSumOther);
        _driver.FreeDevice(oldTargetLogits);
        _driver.FreeDevice(oldInvDenom);
        _driver.FreeDevice(oldLosses);
        _driver.FreeDevice(oldTargetIds);

        int newCap = checked(cap * 2);
        nuint c = (nuint)newCap;
        _dCeMax = _driver.AllocateDevice(checked(c * sizeof(float)));
        _dCeArgMax = _driver.AllocateDevice(checked(c * sizeof(int)));
        _dCeSumOther = _driver.AllocateDevice(checked(c * sizeof(double)));
        _dCeTargetLogits = _driver.AllocateDevice(checked(c * sizeof(float)));
        _dCeInvDenom = _driver.AllocateDevice(checked(c * sizeof(double)));
        _dCeLosses = _driver.AllocateDevice(checked(c * sizeof(float)));
        _dCeTargetIds = _driver.AllocateDevice(checked(c * sizeof(int)));
        _ceTokenCap = newCap;
    }

    private void EnsureFfnCapacity(nuint normBytes, nuint ffnBytes)
    {
        if (normBytes > _ffnNormXCap)
        {
            nuint newCap = checked(normBytes * 2);
            ReallocScratch(ref _dFfnNormX, ref _ffnNormXCap, newCap);
            ReallocScratch(ref _dFfnDownOut, ref _ffnDownOutCap, newCap);
        }
        if (ffnBytes > _ffnGateCap)
        {
            nuint newCap = checked(ffnBytes * 2);
            ReallocScratch(ref _dFfnGate, ref _ffnGateCap, newCap);
            ReallocScratch(ref _dFfnUp, ref _ffnUpCap, newCap);
            ReallocScratch(ref _dFfnHidden, ref _ffnHiddenCap, newCap);
        }
    }

    private void EnsureQkvCapacity(nuint normBytes, nuint qBytes, nuint kvBytes)
    {
        if (normBytes > _ffnNormXCap)
        {
            nuint newCap = checked(normBytes * 2);
            ReallocScratch(ref _dFfnNormX, ref _ffnNormXCap, newCap);
            ReallocScratch(ref _dFfnDownOut, ref _ffnDownOutCap, newCap);
        }
        if (qBytes > _qBufCap)
        {
            ReallocScratch(ref _dQBuf, ref _qBufCap, checked(qBytes * 2));
        }
        if (kvBytes > _kBufCap)
        {
            nuint newCap = checked(kvBytes * 2);
            ReallocScratch(ref _dKBuf, ref _kBufCap, newCap);
            ReallocScratch(ref _dVBuf, ref _vBufCap, newCap);
        }
    }

    private void EnsureAttnCapacity(int seqLen, int nHeadsQ, int nHeadsKv, int headDim)
    {
        int qDim = checked(nHeadsQ * headDim);
        int kvDim = checked(nHeadsKv * headDim);
        nuint attnOutBytes = checked((nuint)((long)seqLen * qDim * sizeof(float)));
        nuint lseBytes = checked((nuint)((long)nHeadsQ * seqLen * sizeof(float)));
        nuint kvBytes = checked((nuint)((long)seqLen * kvDim * sizeof(float)));

        if (attnOutBytes > _qBufCap)
        {
            ReallocScratch(ref _dQBuf, ref _qBufCap, checked(attnOutBytes * 2));
        }
        if (kvBytes > _kBufCap)
        {
            nuint newCap = checked(kvBytes * 2);
            ReallocScratch(ref _dKBuf, ref _kBufCap, newCap);
            ReallocScratch(ref _dVBuf, ref _vBufCap, newCap);
        }

        if (attnOutBytes > _attnOutCap)
        {
            ReallocScratch(ref _dAttnOut, ref _attnOutCap, checked(attnOutBytes * 2));
        }
        if (lseBytes > _attnLseCap)
        {
            nuint newCap = checked(lseBytes * 2);
            ReallocScratch(ref _dAttnLse, ref _attnLseCap, newCap);
            ReallocScratch(ref _dAttnD, ref _attnDCap, newCap);
        }
        if (attnOutBytes > _dqCap)
        {
            ReallocScratch(ref _dDq, ref _dqCap, checked(attnOutBytes * 2));
        }
        if (kvBytes > _dkCap)
        {
            nuint newCap = checked(kvBytes * 2);
            ReallocScratch(ref _dDk, ref _dkCap, newCap);
            ReallocScratch(ref _dDv, ref _dvCap, newCap);
        }
    }
}
