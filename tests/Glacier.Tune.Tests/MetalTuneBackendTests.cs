// <copyright file="MetalTuneBackendTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Tests;

using System;
using System.Runtime.InteropServices;
using Glacier.Inference.Gguf;
using Glacier.Tune.Gpu;
using Xunit;
using Xunit.Abstractions;

public sealed unsafe class MetalTuneBackendTests
{
    private readonly ITestOutputHelper _output;

    public MetalTuneBackendTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void NonAppleIsolation_AndEnumSurface_AreValid()
    {
        Assert.Equal(3, (int)GpuLoraBackend.Metal);
        Assert.Equal(19, MetalLoraKernels.KernelNames.Length);
        Assert.Contains("gemm_f32_batch", MetalLoraKernels.MslSource);
        Assert.Contains("ce_write_grad", MetalLoraKernels.MslSource);
        Assert.DoesNotContain("double ", MetalLoraKernels.MslSource);

        if (!OperatingSystem.IsMacOS())
        {
            Assert.False(MetalLoraKernels.IsAvailable);
            Assert.Throws<PlatformNotSupportedException>(() => new MetalLoraKernels());
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_All19Kernels_MatchCpuReferenceParity()
    {
        if (!MetalLoraKernels.IsAvailable)
        {
            _output.WriteLine("Skipping live Metal hardware parity test on non-macOS host.");
            return;
        }

        using var metal = new MetalLoraKernels();
        _output.WriteLine($"[METAL] Device={metal.DeviceName}, Family={metal.HighestSupportedFamily}, SimdWidth={metal.SimdWidth}, Kernels={metal.KernelCount}");
        Assert.Equal(19, metal.KernelCount);
        Assert.Equal(32, metal.SimdWidth);

        TestGemmF32Batch(metal);
        TestGemmQ4_0Batch(metal);
        TestGemmQ4KBwd(metal);
        TestGemmQ6KBwd(metal);
        TestGemmQ8_0Bwd(metal);
        TestGemmQ4_0Bwd(metal);
        TestGemmF32Bwd(metal);
        TestRmsNormBwd(metal);
        TestResAddOut(metal);
        TestScaleBuf(metal);
        TestLoraSuite(metal);
        TestCrossEntropySuite(metal);
    }

    private void TestGemmF32Batch(MetalLoraKernels metal)
    {
        var rng = new Random(101);
        int k = 64, m = 24, b = 11;
        float[] x = RandFloats(rng, b * k, -0.5f, 0.5f);
        float[] w = RandFloats(rng, m * k, -0.5f, 0.5f);
        float[] bias = RandFloats(rng, m, -0.2f, 0.2f);
        float[] resInit = RandFloats(rng, b * m, -0.1f, 0.1f);
        float[] cpuY = new float[b * m];
        float[] cpuRes = (float[])resInit.Clone();

        for (int t = 0; t < b; t++)
        {
            for (int r = 0; r < m; r++)
            {
                float acc = bias[r];
                for (int c = 0; c < k; c++) acc += x[t * k + c] * w[r * k + c];
                cpuY[t * m + r] = acc;
                cpuRes[t * m + r] += acc;
            }
        }

        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bW = metal.CreateSharedBuffer<float>(w);
        IntPtr bBias = metal.CreateSharedBuffer<float>(bias);
        IntPtr bRes = metal.CreateSharedBuffer<float>(resInit);
        IntPtr bY = metal.CreateSharedBuffer((nuint)(b * m * sizeof(float)));
        try
        {
            metal.DispatchGemmF32Batch(bY, bX, bW, k, m, b, bBias, bRes);
            float[] gpuY = metal.ReadSharedBuffer<float>(bY, b * m);
            float[] gpuRes = metal.ReadSharedBuffer<float>(bRes, b * m);
            VerifyParity("gemm_f32_batch", cpuY, gpuY, 1e-4f, 0.9995);
            VerifyParity("gemm_f32_batch.residual", cpuRes, gpuRes, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bW);
            metal.ReleaseBuffer(bBias);
            metal.ReleaseBuffer(bRes);
            metal.ReleaseBuffer(bY);
        }
    }

    private void TestGemmQ4_0Batch(MetalLoraKernels metal)
    {
        var rng = new Random(102);
        int k = 64, m = 20, b = 10;
        byte[] wBytes = MakeQ4_0Weights(rng, m, k);
        float[] wDeq = DequantQ4_0(wBytes, m, k);
        float[] x = RandFloats(rng, b * k, -0.5f, 0.5f);
        float[] bias = RandFloats(rng, m, -0.1f, 0.1f);
        float[] cpuY = new float[b * m];

        for (int t = 0; t < b; t++)
        {
            for (int r = 0; r < m; r++)
            {
                float acc = bias[r];
                for (int c = 0; c < k; c++) acc += x[t * k + c] * wDeq[r * k + c];
                cpuY[t * m + r] = acc;
            }
        }

        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bW = metal.CreateSharedBuffer<byte>(wBytes);
        IntPtr bBias = metal.CreateSharedBuffer<float>(bias);
        IntPtr bY = metal.CreateSharedBuffer((nuint)(b * m * sizeof(float)));
        try
        {
            metal.DispatchGemmQ4_0Batch(bY, bX, bW, k, m, b, bBias);
            float[] gpuY = metal.ReadSharedBuffer<float>(bY, b * m);
            VerifyParity("gemm_q4_0_batch", cpuY, gpuY, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bW);
            metal.ReleaseBuffer(bBias);
            metal.ReleaseBuffer(bY);
        }
    }

    private void TestGemmQ4KBwd(MetalLoraKernels metal)
    {
        var rng = new Random(103);
        int k = 256, m = 24, b = 11;
        byte[] wBytes = MakeQ4KWeights(rng, m, k);
        float[] wDeq = DequantQ4K(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q4_k_bwd", GgufType.Q4_K, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmQ6KBwd(MetalLoraKernels metal)
    {
        var rng = new Random(104);
        int k = 256, m = 24, b = 11;
        byte[] wBytes = MakeQ6KWeights(rng, m, k);
        float[] wDeq = DequantQ6K(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q6_k_bwd", GgufType.Q6_K, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmQ8_0Bwd(MetalLoraKernels metal)
    {
        var rng = new Random(105);
        int k = 160, m = 22, b = 10;
        byte[] wBytes = MakeQ8_0Weights(rng, m, k);
        float[] wDeq = DequantQ8_0(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q8_0_bwd", GgufType.Q8_0, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmQ4_0Bwd(MetalLoraKernels metal)
    {
        var rng = new Random(106);
        int k = 160, m = 22, b = 10;
        byte[] wBytes = MakeQ4_0Weights(rng, m, k);
        float[] wDeq = DequantQ4_0(wBytes, m, k);
        RunGemmBwdTest(metal, "gemm_q4_0_bwd", GgufType.Q4_0, wBytes, wDeq, k, m, b, rng);
    }

    private void TestGemmF32Bwd(MetalLoraKernels metal)
    {
        var rng = new Random(107);
        int k = 160, m = 22, b = 10;
        float[] wDeq = RandFloats(rng, m * k, -0.4f, 0.4f);
        byte[] wBytes = MemoryMarshal.AsBytes(wDeq.AsSpan()).ToArray();
        RunGemmBwdTest(metal, "gemm_f32_bwd", GgufType.F32, wBytes, wDeq, k, m, b, rng);
    }

    private void RunGemmBwdTest(
        MetalLoraKernels metal, string name, GgufType type,
        byte[] wBytes, float[] wDeq, int k, int m, int b, Random rng)
    {
        float[] dxInit = RandFloats(rng, b * k, -0.1f, 0.1f);
        float[] dY = RandFloats(rng, b * m, -0.5f, 0.5f);
        float[] cpuDX = (float[])dxInit.Clone();

        for (int t = 0; t < b; t++)
        {
            for (int r = 0; r < m; r++)
            {
                float dy = dY[t * m + r];
                for (int c = 0; c < k; c++)
                {
                    cpuDX[t * k + c] += dy * wDeq[r * k + c];
                }
            }
        }

        IntPtr bDX = metal.CreateSharedBuffer<float>(dxInit);
        IntPtr bDY = metal.CreateSharedBuffer<float>(dY);
        IntPtr bW = metal.CreateSharedBuffer<byte>(wBytes);
        try
        {
            metal.DispatchGemmBwd(type, bDX, bDY, bW, k, m, b);
            float[] gpuDX = metal.ReadSharedBuffer<float>(bDX, b * k);
            VerifyParity(name, cpuDX, gpuDX, 2e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bDX);
            metal.ReleaseBuffer(bDY);
            metal.ReleaseBuffer(bW);
        }
    }

    private void TestRmsNormBwd(MetalLoraKernels metal)
    {
        var rng = new Random(108);
        int seq = 7, dim = 300;
        float eps = 1e-5f;
        float[] x = RandFloats(rng, seq * dim, -1.0f, 1.0f);
        float[] dOut = RandFloats(rng, seq * dim, -1.0f, 1.0f);
        float[] w = RandFloats(rng, dim, 0.5f, 1.5f);
        float[] cpuDX = new float[seq * dim];

        for (int t = 0; t < seq; t++)
        {
            int off = t * dim;
            float sumSq = 0f, sumDot = 0f;
            for (int i = 0; i < dim; i++)
            {
                float xv = x[off + i];
                float dy = dOut[off + i] * w[i];
                sumSq += xv * xv;
                sumDot += dy * xv;
            }
            float invRms = 1.0f / MathF.Sqrt(sumSq / dim + eps);
            float scale2 = sumDot * invRms * invRms * invRms / dim;
            for (int i = 0; i < dim; i++)
            {
                cpuDX[off + i] = (dOut[off + i] * w[i]) * invRms - x[off + i] * scale2;
            }
        }

        IntPtr bDOut = metal.CreateSharedBuffer<float>(dOut);
        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bW = metal.CreateSharedBuffer<float>(w);
        IntPtr bDX = metal.CreateSharedBuffer((nuint)(seq * dim * sizeof(float)));
        try
        {
            metal.DispatchRmsNormBwd(bDOut, bX, bW, bDX, seq, dim, eps);
            float[] gpuDX = metal.ReadSharedBuffer<float>(bDX, seq * dim);
            VerifyParity("rmsnorm_bwd", cpuDX, gpuDX, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bDOut);
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bW);
            metal.ReleaseBuffer(bDX);
        }
    }

    private void TestResAddOut(MetalLoraKernels metal)
    {
        var rng = new Random(109);
        int n = 513;
        float[] a = RandFloats(rng, n, -10f, 10f);
        float[] b = RandFloats(rng, n, -10f, 10f);
        float[] cpu = new float[n];
        for (int i = 0; i < n; i++) cpu[i] = a[i] + b[i];

        IntPtr bA = metal.CreateSharedBuffer<float>(a);
        IntPtr bB = metal.CreateSharedBuffer<float>(b);
        IntPtr bDst = metal.CreateSharedBuffer((nuint)(n * sizeof(float)));
        try
        {
            metal.DispatchResAddOut(bDst, bA, bB, n);
            float[] gpu = metal.ReadSharedBuffer<float>(bDst, n);
            VerifyParity("res_add_out", cpu, gpu, 1e-6f, 0.99999);
        }
        finally
        {
            metal.ReleaseBuffer(bA);
            metal.ReleaseBuffer(bB);
            metal.ReleaseBuffer(bDst);
        }
    }

    private void TestScaleBuf(MetalLoraKernels metal)
    {
        var rng = new Random(110);
        int n = 513;
        float scale = -0.375f;
        float[] init = RandFloats(rng, n, -5f, 5f);
        float[] cpu = new float[n];
        for (int i = 0; i < n; i++) cpu[i] = init[i] * scale;

        IntPtr bBuf = metal.CreateSharedBuffer<float>(init);
        try
        {
            metal.DispatchScaleBuf(bBuf, scale, n);
            float[] gpu = metal.ReadSharedBuffer<float>(bBuf, n);
            VerifyParity("scale_buf", cpu, gpu, 1e-6f, 0.99999);
        }
        finally
        {
            metal.ReleaseBuffer(bBuf);
        }
    }

    private void TestLoraSuite(MetalLoraKernels metal)
    {
        var rng = new Random(111);
        int seq = 9, inF = 64, outF = 48, rank = 16;
        float scaling = 2.0f;

        float[] x = RandFloats(rng, seq * inF, -0.5f, 0.5f);
        float[] a = RandFloats(rng, inF * rank, -0.3f, 0.3f);
        float[] b = RandFloats(rng, rank * outF, -0.3f, 0.3f);
        float[] yInit = RandFloats(rng, seq * outF, -0.2f, 0.2f);
        float[] dY = RandFloats(rng, seq * outF, -0.5f, 0.5f);
        float[] gradBInit = RandFloats(rng, rank * outF, -0.1f, 0.1f);
        float[] gradAInit = RandFloats(rng, inF * rank, -0.1f, 0.1f);
        float[] dxInit = RandFloats(rng, seq * inF, -0.1f, 0.1f);

        float[] cpuLR = new float[seq * rank];
        for (int t = 0; t < seq; t++)
            for (int r = 0; r < rank; r++)
                for (int k = 0; k < inF; k++)
                    cpuLR[t * rank + r] += x[t * inF + k] * a[k * rank + r];

        float[] cpuY = (float[])yInit.Clone();
        for (int t = 0; t < seq; t++)
            for (int o = 0; o < outF; o++)
            {
                float acc = 0f;
                for (int r = 0; r < rank; r++) acc += cpuLR[t * rank + r] * b[r * outF + o];
                cpuY[t * outF + o] += scaling * acc;
            }

        float[] cpuGradB = (float[])gradBInit.Clone();
        for (int r = 0; r < rank; r++)
            for (int o = 0; o < outF; o++)
            {
                float acc = 0f;
                for (int t = 0; t < seq; t++) acc += dY[t * outF + o] * cpuLR[t * rank + r];
                cpuGradB[r * outF + o] += scaling * acc;
            }

        float[] cpuDLR = new float[seq * rank];
        for (int t = 0; t < seq; t++)
            for (int r = 0; r < rank; r++)
            {
                float acc = 0f;
                for (int o = 0; o < outF; o++) acc += dY[t * outF + o] * b[r * outF + o];
                cpuDLR[t * rank + r] = scaling * acc;
            }

        float[] cpuGradA = (float[])gradAInit.Clone();
        for (int k = 0; k < inF; k++)
            for (int r = 0; r < rank; r++)
            {
                float acc = 0f;
                for (int t = 0; t < seq; t++) acc += x[t * inF + k] * cpuDLR[t * rank + r];
                cpuGradA[k * rank + r] += acc;
            }

        float[] cpuDX = (float[])dxInit.Clone();
        for (int t = 0; t < seq; t++)
            for (int k = 0; k < inF; k++)
            {
                float acc = 0f;
                for (int r = 0; r < rank; r++) acc += cpuDLR[t * rank + r] * a[k * rank + r];
                cpuDX[t * inF + k] += acc;
            }

        IntPtr bX = metal.CreateSharedBuffer<float>(x);
        IntPtr bA = metal.CreateSharedBuffer<float>(a);
        IntPtr bB = metal.CreateSharedBuffer<float>(b);
        IntPtr bLR = metal.CreateSharedBuffer((nuint)(seq * rank * sizeof(float)));
        IntPtr bY = metal.CreateSharedBuffer<float>(yInit);
        IntPtr bDY = metal.CreateSharedBuffer<float>(dY);
        IntPtr bGradB = metal.CreateSharedBuffer<float>(gradBInit);
        IntPtr bDLR = metal.CreateSharedBuffer((nuint)(seq * rank * sizeof(float)));
        IntPtr bGradA = metal.CreateSharedBuffer<float>(gradAInit);
        IntPtr bDX = metal.CreateSharedBuffer<float>(dxInit);
        try
        {
            metal.DispatchLoraProjLr(bX, bA, bLR, seq, inF, rank);
            VerifyParity("lora_proj_lr", cpuLR, metal.ReadSharedBuffer<float>(bLR, seq * rank), 1e-4f, 0.9995);

            metal.DispatchLoraAddB(bY, bLR, bB, seq, outF, rank, scaling);
            VerifyParity("lora_add_b", cpuY, metal.ReadSharedBuffer<float>(bY, seq * outF), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDb(bLR, bDY, bGradB, seq, outF, rank, scaling);
            VerifyParity("lora_bwd_db", cpuGradB, metal.ReadSharedBuffer<float>(bGradB, rank * outF), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDlr(bDY, bB, bDLR, seq, outF, rank, scaling);
            VerifyParity("lora_bwd_dlr", cpuDLR, metal.ReadSharedBuffer<float>(bDLR, seq * rank), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDa(bX, bDLR, bGradA, seq, inF, rank);
            VerifyParity("lora_bwd_da", cpuGradA, metal.ReadSharedBuffer<float>(bGradA, inF * rank), 1e-4f, 0.9995);

            metal.DispatchLoraBwdDx(bDLR, bA, bDX, seq, inF, rank);
            VerifyParity("lora_bwd_dx", cpuDX, metal.ReadSharedBuffer<float>(bDX, seq * inF), 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bX);
            metal.ReleaseBuffer(bA);
            metal.ReleaseBuffer(bB);
            metal.ReleaseBuffer(bLR);
            metal.ReleaseBuffer(bY);
            metal.ReleaseBuffer(bDY);
            metal.ReleaseBuffer(bGradB);
            metal.ReleaseBuffer(bDLR);
            metal.ReleaseBuffer(bGradA);
            metal.ReleaseBuffer(bDX);
        }
    }

    private void TestCrossEntropySuite(MetalLoraKernels metal)
    {
        var rng = new Random(112);
        int valid = 5, vocab = 520, tile = 256;
        float gradScale = 1.0f / valid;
        float[] fullLogits = RandFloats(rng, valid * vocab, -4.0f, 4.0f);
        int[] targets = [3, 255, 256, 511, 519];
        // Test tie-breaking & extreme logit margin on row 0
        fullLogits[0 * vocab + 10] = 6.0f;
        fullLogits[0 * vocab + 300] = 6.0f;

        // FP64 CPU ground truth
        float[] cpuMax = new float[valid];
        int[] cpuArgMax = new int[valid];
        float[] cpuSumOther = new float[valid];
        float[] cpuTargetLogits = new float[valid];
        float[] cpuInvDenom = new float[valid];
        float[] cpuLoss = new float[valid];
        float[] cpuGrads = new float[valid * vocab];

        for (int i = 0; i < valid; i++)
        {
            double maxVal = double.NegativeInfinity;
            int maxIdx = -1;
            for (int v = 0; v < vocab; v++)
            {
                double lv = fullLogits[i * vocab + v];
                if (lv > maxVal)
                {
                    maxVal = lv;
                    maxIdx = v;
                }
            }
            double sumOther = 0.0;
            for (int v = 0; v < vocab; v++)
            {
                if (v != maxIdx) sumOther += Math.Exp((double)fullLogits[i * vocab + v] - maxVal);
            }
            double invDenom = 1.0 / (1.0 + sumOther);
            double lse = maxVal + Math.Log(1.0 + sumOther);

            cpuMax[i] = (float)maxVal;
            cpuArgMax[i] = maxIdx;
            cpuSumOther[i] = (float)sumOther;
            cpuTargetLogits[i] = fullLogits[i * vocab + targets[i]];
            cpuInvDenom[i] = (float)invDenom;
            cpuLoss[i] = (float)(lse - cpuTargetLogits[i]);

            for (int v = 0; v < vocab; v++)
            {
                double p = Math.Exp((double)fullLogits[i * vocab + v] - maxVal) * invDenom;
                double g = (v == targets[i] ? p - 1.0 : p) * gradScale;
                cpuGrads[i * vocab + v] = (float)g;
            }
        }

        IntPtr bTargets = metal.CreateSharedBuffer<int>(targets);
        IntPtr bMax = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bArgMax = metal.CreateSharedBuffer((nuint)(valid * sizeof(int)));
        IntPtr bSumOther = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bTargetLogits = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bInvDenom = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));
        IntPtr bLoss = metal.CreateSharedBuffer((nuint)(valid * sizeof(float)));

        try
        {
            for (int vStart = 0; vStart < vocab; vStart += tile)
            {
                int vCount = Math.Min(tile, vocab - vStart);
                float[] tileData = SliceVocabTile(fullLogits, valid, vocab, vStart, vCount);
                IntPtr bTile = metal.CreateSharedBuffer<float>(tileData);
                try
                {
                    metal.DispatchCeTileStats(bTile, bTargets, vStart, vCount, valid, bMax, bArgMax, bSumOther, bTargetLogits);
                }
                finally
                {
                    metal.ReleaseBuffer(bTile);
                }
            }

            float[] gpuMax = metal.ReadSharedBuffer<float>(bMax, valid);
            int[] gpuArgMax = metal.ReadSharedBuffer<int>(bArgMax, valid);
            float[] gpuSumOther = metal.ReadSharedBuffer<float>(bSumOther, valid);
            Assert.Equal(cpuArgMax, gpuArgMax);
            VerifyParity("ce_tile_stats", cpuSumOther, gpuSumOther, 1e-4f, 0.9995);

            metal.DispatchCeFinalizeLoss(bMax, bSumOther, bTargetLogits, bInvDenom, bLoss, valid);
            float[] gpuLoss = metal.ReadSharedBuffer<float>(bLoss, valid);
            VerifyParity("ce_finalize_loss", cpuLoss, gpuLoss, 1e-4f, 0.9995);

            float[] gpuAllGrads = new float[valid * vocab];
            for (int vStart = 0; vStart < vocab; vStart += tile)
            {
                int vCount = Math.Min(tile, vocab - vStart);
                float[] tileData = SliceVocabTile(fullLogits, valid, vocab, vStart, vCount);
                IntPtr bTile = metal.CreateSharedBuffer<float>(tileData);
                try
                {
                    metal.DispatchCeWriteGrad(bTile, bTargets, vStart, vCount, valid, bMax, bArgMax, bSumOther, bInvDenom, gradScale);
                    float[] gpuTile = metal.ReadSharedBuffer<float>(bTile, valid * vCount);
                    for (int i = 0; i < valid; i++)
                        Array.Copy(gpuTile, i * vCount, gpuAllGrads, i * vocab + vStart, vCount);
                }
                finally
                {
                    metal.ReleaseBuffer(bTile);
                }
            }
            VerifyParity("ce_write_grad", cpuGrads, gpuAllGrads, 1e-4f, 0.9995);
        }
        finally
        {
            metal.ReleaseBuffer(bTargets);
            metal.ReleaseBuffer(bMax);
            metal.ReleaseBuffer(bArgMax);
            metal.ReleaseBuffer(bSumOther);
            metal.ReleaseBuffer(bTargetLogits);
            metal.ReleaseBuffer(bInvDenom);
            metal.ReleaseBuffer(bLoss);
        }
    }

    private void VerifyParity(string kernelName, float[] expected, float[] actual, float maxAbsTol, double minCosSim)
    {
        Assert.Equal(expected.Length, actual.Length);
        double dot = 0.0, normE = 0.0, normA = 0.0;
        float maxAbsErr = 0f;
        int worstIdx = 0;

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{kernelName}[{i}] produced non-finite value {actual[i]}");
            float err = MathF.Abs(expected[i] - actual[i]);
            if (err > maxAbsErr)
            {
                maxAbsErr = err;
                worstIdx = i;
            }
            dot += (double)expected[i] * actual[i];
            normE += (double)expected[i] * expected[i];
            normA += (double)actual[i] * actual[i];
        }

        double denom = Math.Sqrt(normE) * Math.Sqrt(normA);
        double cosSim = denom > 0.0 ? dot / denom : (maxAbsErr <= maxAbsTol ? 1.0 : 0.0);
        _output.WriteLine($"[PARITY] {kernelName}: maxAbsErr={maxAbsErr:E3} (idx={worstIdx}), cosSim={cosSim:F8}");
        Assert.True(maxAbsErr <= maxAbsTol, $"{kernelName} maxAbsErr={maxAbsErr:E3} > {maxAbsTol:E3} at idx={worstIdx} (exp={expected[worstIdx]}, got={actual[worstIdx]})");
        Assert.True(cosSim >= minCosSim, $"{kernelName} cosSim={cosSim:F8} < {minCosSim:F6}");
    }

    private static float[] RandFloats(Random rng, int count, float min, float max)
    {
        var arr = new float[count];
        float span = max - min;
        for (int i = 0; i < count; i++) arr[i] = min + (float)rng.NextDouble() * span;
        return arr;
    }

    private static float[] SliceVocabTile(float[] full, int valid, int vocab, int vStart, int vCount)
    {
        var tile = new float[valid * vCount];
        for (int i = 0; i < valid; i++)
            Array.Copy(full, i * vocab + vStart, tile, i * vCount, vCount);
        return tile;
    }

    private static void WriteF16(byte[] dst, int offset, float val)
    {
        ushort bits = BitConverter.HalfToUInt16Bits((Half)val);
        dst[offset] = (byte)(bits & 0xFF);
        dst[offset + 1] = (byte)((bits >> 8) & 0xFF);
    }

    private static float ReadF16(byte[] src, int offset)
    {
        ushort bits = (ushort)(src[offset] | (src[offset + 1] << 8));
        return (float)BitConverter.UInt16BitsToHalf(bits);
    }

    private static byte[] MakeQ4_0Weights(Random rng, int m, int k)
    {
        int nb = k / 32;
        byte[] buf = new byte[m * nb * 18];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 18;
            WriteF16(buf, off, 0.02f + (float)rng.NextDouble() * 0.08f);
            for (int i = 0; i < 16; i++) buf[off + 2 + i] = (byte)rng.Next(256);
        }
        return buf;
    }

    private static float[] DequantQ4_0(byte[] wBytes, int m, int k)
    {
        int nb = k / 32;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int b = 0; b < nb; b++)
            {
                int off = (r * nb + b) * 18;
                float d = ReadF16(wBytes, off);
                for (int i = 0; i < 16; i++)
                {
                    byte q = wBytes[off + 2 + i];
                    outW[r * k + b * 32 + i] = d * ((q & 0x0F) - 8);
                    outW[r * k + b * 32 + i + 16] = d * ((q >> 4) - 8);
                }
            }
        }
        return outW;
    }

    private static byte[] MakeQ8_0Weights(Random rng, int m, int k)
    {
        int nb = k / 32;
        byte[] buf = new byte[m * nb * 34];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 34;
            WriteF16(buf, off, 0.005f + (float)rng.NextDouble() * 0.015f);
            for (int i = 0; i < 32; i++) buf[off + 2 + i] = (byte)(sbyte)rng.Next(-127, 128);
        }
        return buf;
    }

    private static float[] DequantQ8_0(byte[] wBytes, int m, int k)
    {
        int nb = k / 32;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int b = 0; b < nb; b++)
            {
                int off = (r * nb + b) * 34;
                float d = ReadF16(wBytes, off);
                for (int i = 0; i < 32; i++)
                    outW[r * k + b * 32 + i] = d * (sbyte)wBytes[off + 2 + i];
            }
        }
        return outW;
    }

    private static byte[] MakeQ4KWeights(Random rng, int m, int k)
    {
        int nb = k / 256;
        byte[] buf = new byte[m * nb * 144];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 144;
            WriteF16(buf, off, 0.002f + (float)rng.NextDouble() * 0.006f);
            WriteF16(buf, off + 2, 0.001f + (float)rng.NextDouble() * 0.004f);
            for (int i = 0; i < 12; i++) buf[off + 4 + i] = (byte)rng.Next(256);
            for (int i = 0; i < 128; i++) buf[off + 16 + i] = (byte)rng.Next(256);
        }
        return buf;
    }

    private static void GetScaleMinK4(int j, byte[] q, int scOff, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[scOff + j] & 63);
            m = (byte)(q[scOff + j + 4] & 63);
        }
        else
        {
            d = (byte)((q[scOff + j + 4] & 0x0F) | ((q[scOff + j - 4] >> 6) << 4));
            m = (byte)((q[scOff + j + 4] >> 4) | ((q[scOff + j] >> 6) << 4));
        }
    }

    private static float[] DequantQ4K(byte[] wBytes, int m, int k)
    {
        int nb = k / 256;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int sb = 0; sb < nb; sb++)
            {
                int off = (r * nb + sb) * 144;
                float d = ReadF16(wBytes, off);
                float dmin = ReadF16(wBytes, off + 2);
                int qOff = off + 16;
                int isIdx = 0;
                for (int j = 0; j < 256; j += 64)
                {
                    GetScaleMinK4(isIdx, wBytes, off + 4, out byte sc1, out byte m1);
                    GetScaleMinK4(isIdx + 1, wBytes, off + 4, out byte sc2, out byte m2);
                    float d1 = d * sc1, dm1 = dmin * m1;
                    float d2 = d * sc2, dm2 = dmin * m2;
                    for (int l = 0; l < 32; l++)
                    {
                        byte qb = wBytes[qOff + l];
                        outW[r * k + sb * 256 + j + l] = d1 * (qb & 0x0F) - dm1;
                        outW[r * k + sb * 256 + j + 32 + l] = d2 * (qb >> 4) - dm2;
                    }
                    qOff += 32;
                    isIdx += 2;
                }
            }
        }
        return outW;
    }

    private static byte[] MakeQ6KWeights(Random rng, int m, int k)
    {
        int nb = k / 256;
        byte[] buf = new byte[m * nb * 210];
        for (int blk = 0; blk < m * nb; blk++)
        {
            int off = blk * 210;
            for (int i = 0; i < 128; i++) buf[off + i] = (byte)rng.Next(256);
            for (int i = 0; i < 64; i++) buf[off + 128 + i] = (byte)rng.Next(256);
            for (int i = 0; i < 16; i++) buf[off + 192 + i] = (byte)(sbyte)rng.Next(-32, 33);
            WriteF16(buf, off + 208, 0.001f + (float)rng.NextDouble() * 0.004f);
        }
        return buf;
    }

    private static float[] DequantQ6K(byte[] wBytes, int m, int k)
    {
        int nb = k / 256;
        float[] outW = new float[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int sb = 0; sb < nb; sb++)
            {
                int off = (r * nb + sb) * 210;
                float d = ReadF16(wBytes, off + 208);
                int ql = off;
                int qh = off + 128;
                int sc = off + 192;
                for (int n = 0; n < 256; n += 128)
                {
                    for (int l = 0; l < 32; l++)
                    {
                        int isIdx = l / 16;
                        int q1 = (int)((wBytes[ql + l] & 0x0F) | (((wBytes[qh + l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((wBytes[ql + l + 32] & 0x0F) | (((wBytes[qh + l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((wBytes[ql + l] >> 4) | (((wBytes[qh + l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((wBytes[ql + l + 32] >> 4) | (((wBytes[qh + l] >> 6) & 3) << 4)) - 32;
                        int baseIdx = r * k + sb * 256 + n;
                        outW[baseIdx + l + 0] = d * (sbyte)wBytes[sc + isIdx + 0] * q1;
                        outW[baseIdx + l + 32] = d * (sbyte)wBytes[sc + isIdx + 2] * q2;
                        outW[baseIdx + l + 64] = d * (sbyte)wBytes[sc + isIdx + 4] * q3;
                        outW[baseIdx + l + 96] = d * (sbyte)wBytes[sc + isIdx + 6] * q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
        }
        return outW;
    }
}
