// <copyright file="PissaInitializer.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Model;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using Glacier.Inference.Gguf;
using Glacier.Inference.Quant;
using Glacier.Tune.Kernels;

/// <summary>
/// Pure-C# Principal Singular Values and Singular Vectors Adaptation (<c>PiSSA</c>, arXiv:2404.02948)
/// initializer using quantized-aware Halko-Martinsson-Tropp randomized SVD and FP64 cyclic Jacobi
/// eigendecomposition. Operates directly on unmanaged quantized GGUF weights (<c>F32</c>, <c>F16</c>,
/// <c>BF16</c>, <c>Q4_0</c>, <c>Q8_0</c>, <c>Q4_K</c>, <c>Q6_K</c>) without materializing full FP32 matrices.
/// </summary>
public static unsafe class PissaInitializer
{
    /// <summary>
    /// Computes the top-<paramref name="rank"/> singular factor matrices <c>A [inFeatures, rank]</c>
    /// and <c>B [rank, outFeatures]</c> of <c>W^T</c> (where GGUF stores <c>W [outFeatures, inFeatures]</c>)
    /// such that <c>scaling * (A * B) ≈ U_r * Sigma_r * V_r^T</c>.
    /// </summary>
    public static void ComputeTopRSvd(
        GgufType weightType,
        byte* weightData,
        int inFeatures,
        int outFeatures,
        int rank,
        float scaling,
        float* outA,
        float* outB,
        int seed = 42,
        int powerIterations = 2,
        int oversampling = 8)
    {
        if (weightData == null) throw new ArgumentNullException(nameof(weightData));
        if (outA == null) throw new ArgumentNullException(nameof(outA));
        if (outB == null) throw new ArgumentNullException(nameof(outB));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inFeatures);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outFeatures);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rank);
        if (scaling <= 0f || !float.IsFinite(scaling))
            throw new ArgumentOutOfRangeException(nameof(scaling), "LoRA scaling must be finite and positive for PiSSA initialization.");

        int minDim = Math.Min(inFeatures, outFeatures);
        int effRank = Math.Min(rank, minDim);
        int k = Math.Min(minDim, effRank + Math.Max(0, oversampling));
        int qIters = Math.Max(0, powerIterations);

        // Zero outputs first (in case rank > minDim or zero singular values)
        new Span<float>(outA, checked(inFeatures * rank)).Clear();
        new Span<float>(outB, checked(rank * outFeatures)).Clear();

        // Work buffers:
        // omega/qz: [k, inFeatures] (row-major batch of k input vectors, directly accepted by QuantKernels.MatMulBatch)
        // y/q:      [k, outFeatures] (row-major batch of k output vectors, directly accepted by LoraKernels.AccumulateBaseBackward)
        float[] omegaArr = ArrayPool<float>.Shared.Rent(checked(k * inFeatures));
        float[] yArr = ArrayPool<float>.Shared.Rent(checked(k * outFeatures));
        float[] bSmallArr = ArrayPool<float>.Shared.Rent(checked(k * inFeatures));

        try
        {
            FillDeterministicGaussian(omegaArr, k * inFeatures, seed);

            fixed (float* pOmega = omegaArr)
            fixed (float* pY = yArr)
            fixed (float* pBSmall = bSmallArr)
            {
                // 1. Initial sketch: Y[k, out] = Omega[k, in] * W^T  (= (W * Omega^T)^T)
                QuantKernels.MatMulBatch(weightType, weightData, pOmega, pY, inFeatures, outFeatures, k);
                OrthonormalizeRowsInPlace(pY, k, outFeatures);

                // 2. Subspace power iterations for sharp singular-value separation:
                //    Z[k, in] = Y[k, out] * W  -> QR(Z) -> Y[k, out] = Z[k, in] * W^T -> QR(Y)
                for (int it = 0; it < qIters; it++)
                {
                    new Span<float>(pOmega, k * inFeatures).Clear();
                    LoraKernels.AccumulateBaseBackward(weightType, weightData, pY, pOmega, k, inFeatures, outFeatures);
                    OrthonormalizeRowsInPlace(pOmega, k, inFeatures);

                    QuantKernels.MatMulBatch(weightType, weightData, pOmega, pY, inFeatures, outFeatures, k);
                    OrthonormalizeRowsInPlace(pY, k, outFeatures);
                }

                // 3. Project B_small[k, in] = Q[k, out] * W (rows of Q are orthonormal columns of Q_col)
                new Span<float>(pBSmall, k * inFeatures).Clear();
                LoraKernels.AccumulateBaseBackward(weightType, weightData, pY, pBSmall, k, inFeatures, outFeatures);

                // 4. Form tiny k x k symmetric Gram matrix G = B_small * B_small^T in FP64
                double[] gram = new double[k * k];
                for (int i = 0; i < k; i++)
                {
                    float* bi = pBSmall + (long)i * inFeatures;
                    for (int j = i; j < k; j++)
                    {
                        float* bj = pBSmall + (long)j * inFeatures;
                        double dot = 0.0;
                        for (int c = 0; c < inFeatures; c++)
                            dot += (double)bi[c] * bj[c];
                        gram[i * k + j] = dot;
                        gram[j * k + i] = dot;
                    }
                }

                // 5. Exact FP64 Jacobi symmetric eigendecomposition: G = V_hat * diag(lambda) * V_hat^T
                double[] eigVecs = new double[k * k]; // column-major eigenvectors: eigVecs[row * k + col]
                double[] eigVals = new double[k];
                JacobiEigenSymmetric(gram, k, eigVals, eigVecs);

                // Sort eigenvalues descending
                int[] order = new int[k];
                for (int i = 0; i < k; i++) order[i] = i;
                Array.Sort(order, (a, b) => eigVals[b].CompareTo(eigVals[a]));

                // 6. Reconstruct top-r singular factors:
                //    W^T ≈ U_r * Sigma_r * V_r^T
                //    where:
                //      V_r[:, rIdx] = Q^T * eigVecs[:, col]  (in R^outFeatures)
                //      U_r[:, rIdx] = (B_small^T * eigVecs[:, col]) / sigma  (in R^inFeatures)
                //    Set A[in, rIdx] = U_r[in, rIdx] * sqrt(sigma / scaling)
                //        B[rIdx, out] = sqrt(sigma / scaling) * V_r[out, rIdx]
                //    so scaling * (A * B) = U_r * Sigma_r * V_r^T!
                double invScaling = 1.0 / scaling;
                for (int rIdx = 0; rIdx < effRank; rIdx++)
                {
                    int col = order[rIdx];
                    double lambda = eigVals[col];
                    if (lambda <= 1e-18 || !double.IsFinite(lambda))
                        continue;

                    double sigma = Math.Sqrt(lambda);
                    double sqrtSigmaOverScale = Math.Sqrt(sigma * invScaling);
                    double uScale = sqrtSigmaOverScale / sigma; // = 1 / sqrt(sigma * scaling)

                    // B[rIdx, o] = sqrt(sigma / scaling) * sum_j eigVecs[j, col] * Q[j, o]
                    float* bRow = outB + (long)rIdx * outFeatures;
                    for (int o = 0; o < outFeatures; o++)
                    {
                        double acc = 0.0;
                        for (int j = 0; j < k; j++)
                        {
                            acc += eigVecs[j * k + col] * pY[(long)j * outFeatures + o];
                        }
                        bRow[o] = (float)(acc * sqrtSigmaOverScale);
                    }

                    // A[c, rIdx] = (1 / sqrt(sigma * scaling)) * sum_j eigVecs[j, col] * B_small[j, c]
                    for (int c = 0; c < inFeatures; c++)
                    {
                        double acc = 0.0;
                        for (int j = 0; j < k; j++)
                        {
                            acc += eigVecs[j * k + col] * pBSmall[(long)j * inFeatures + c];
                        }
                        outA[(long)c * rank + rIdx] = (float)(acc * uScale);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(omegaArr);
            ArrayPool<float>.Shared.Return(yArr);
            ArrayPool<float>.Shared.Return(bSmallArr);
        }
    }

    private static void FillDeterministicGaussian(float[] dst, int count, int seed)
    {
        var rng = new Random(seed);
        int i = 0;
        while (i < count)
        {
            double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
            double u2 = 1.0 - rng.NextDouble();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            dst[i++] = (float)(mag * Math.Cos(theta));
            if (i < count)
                dst[i++] = (float)(mag * Math.Sin(theta));
        }
    }

    /// <summary>
    /// Modified Gram-Schmidt with two-pass reorthogonalization (DGKS) over rows of <c>M [numRows, cols]</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void OrthonormalizeRowsInPlace(float* mat, int numRows, int cols)
    {
        for (int i = 0; i < numRows; i++)
        {
            float* ri = mat + (long)i * cols;

            // Two passes of Modified Gram-Schmidt guarantee near-machine-precision orthogonality
            for (int pass = 0; pass < 2; pass++)
            {
                for (int prev = 0; prev < i; prev++)
                {
                    float* rp = mat + (long)prev * cols;
                    double dot = 0.0;
                    for (int c = 0; c < cols; c++)
                        dot += (double)ri[c] * rp[c];

                    float fDot = (float)dot;
                    if (fDot != 0f)
                    {
                        for (int c = 0; c < cols; c++)
                            ri[c] -= fDot * rp[c];
                    }
                }
            }

            double normSq = 0.0;
            for (int c = 0; c < cols; c++)
                normSq += (double)ri[c] * ri[c];

            if (normSq > 1e-24)
            {
                float invNorm = (float)(1.0 / Math.Sqrt(normSq));
                for (int c = 0; c < cols; c++)
                    ri[c] *= invNorm;
            }
            else
            {
                for (int c = 0; c < cols; c++)
                    ri[c] = 0f;
            }
        }
    }

    /// <summary>
    /// Exact FP64 cyclic Jacobi eigendecomposition for small symmetric matrices <c>A [n, n]</c>.
    /// </summary>
    private static void JacobiEigenSymmetric(double[] a, int n, double[] eigVals, double[] eigVecs)
    {
        Array.Clear(eigVecs);
        for (int i = 0; i < n; i++)
            eigVecs[i * n + i] = 1.0;

        int maxSweeps = Math.Max(30, 8 * n);
        for (int sweep = 0; sweep < maxSweeps; sweep++)
        {
            double maxOffDiag = 0.0;
            for (int p = 0; p < n - 1; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    double apq = a[p * n + q];
                    double absApq = Math.Abs(apq);
                    if (absApq > maxOffDiag) maxOffDiag = absApq;
                    if (absApq <= 1e-15) continue;

                    double app = a[p * n + p];
                    double aqq = a[q * n + q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = tau >= 0.0
                        ? 1.0 / (tau + Math.Sqrt(1.0 + tau * tau))
                        : -1.0 / (-tau + Math.Sqrt(1.0 + tau * tau));
                    double c = 1.0 / Math.Sqrt(1.0 + t * t);
                    double s = t * c;

                    a[p * n + p] = app - t * apq;
                    a[q * n + q] = aqq + t * apq;
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;

                    for (int r = 0; r < n; r++)
                    {
                        if (r == p || r == q) continue;
                        double arp = a[r * n + p];
                        double arq = a[r * n + q];
                        double newRp = c * arp - s * arq;
                        double newRq = s * arp + c * arq;
                        a[r * n + p] = newRp;
                        a[p * n + r] = newRp;
                        a[r * n + q] = newRq;
                        a[q * n + r] = newRq;
                    }

                    for (int r = 0; r < n; r++)
                    {
                        double vrp = eigVecs[r * n + p];
                        double vrq = eigVecs[r * n + q];
                        eigVecs[r * n + p] = c * vrp - s * vrq;
                        eigVecs[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }

            if (maxOffDiag <= 1e-14)
                break;
        }

        for (int i = 0; i < n; i++)
            eigVals[i] = a[i * n + i];
    }
}
