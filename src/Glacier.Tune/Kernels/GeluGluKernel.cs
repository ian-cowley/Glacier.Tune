using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;

namespace Glacier.Tune.Kernels;

/// <summary>
/// Parallel forward and exact reverse-mode backward kernels for tanh-approximate GeGLU:
/// Hidden = GeLU_tanh(Gate) * Up, matching <c>Glacier.Inference.Quant.QuantKernels.GeluGLU</c>.
/// </summary>
public static unsafe class GeluGluKernel
{
    private const int ChunkSize = 32768;
    private const float TwoSqrt2OverPi = 1.5957691216f; // 2 * sqrt(2 / pi)
    private const float CubicCoeff = 0.044715f;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Forward(float* gate, float* up, float* hidden, int length)
    {
        if (length <= 0) return;

        if (length < ChunkSize)
        {
            ForwardRange(gate, up, hidden, 0, length);
            return;
        }

        int numChunks = (length + ChunkSize - 1) / ChunkSize;
        Parallel.For(0, numChunks, c =>
        {
            int start = c * ChunkSize;
            int end = Math.Min(length, start + ChunkSize);
            ForwardRange(gate, up, hidden, start, end);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Backward(
        float* dHidden, float* gate, float* up,
        float* dGate, float* dUp, int length)
    {
        if (length <= 0) return;

        if (length < ChunkSize)
        {
            BackwardRange(dHidden, gate, up, dGate, dUp, 0, length);
            return;
        }

        int numChunks = (length + ChunkSize - 1) / ChunkSize;
        Parallel.For(0, numChunks, c =>
        {
            int start = c * ChunkSize;
            int end = Math.Min(length, start + ChunkSize);
            BackwardRange(dHidden, gate, up, dGate, dUp, start, end);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ForwardRange(float* gate, float* up, float* hidden, int start, int end)
    {
        for (int i = start; i < end; i++)
        {
            float g = gate[i];
            float z = -TwoSqrt2OverPi * g * (1.0f + CubicCoeff * g * g);
            float gelu = z > 15.0f ? 0.0f : (z < -15.0f ? g : (g / (1.0f + MathF.Exp(z))));
            hidden[i] = gelu * up[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BackwardRange(
        float* dHidden, float* gate, float* up,
        float* dGate, float* dUp, int start, int end)
    {
        for (int i = start; i < end; i++)
        {
            float dh = dHidden[i];
            float g = gate[i];
            float u = up[i];
            float g2 = g * g;
            float z = -TwoSqrt2OverPi * g * (1.0f + CubicCoeff * g2);

            float sig;
            float dGelu;
            if (z > 15.0f)
            {
                sig = 0.0f;
                dGelu = 0.0f;
            }
            else if (z < -15.0f)
            {
                sig = 1.0f;
                dGelu = 1.0f;
            }
            else
            {
                sig = 1.0f / (1.0f + MathF.Exp(z));
                float dzDgNeg = TwoSqrt2OverPi * (1.0f + 3.0f * CubicCoeff * g2);
                dGelu = sig * (1.0f + g * (1.0f - sig) * dzDgNeg);
            }

            if (dUp != null)
            {
                dUp[i] = dh * (g * sig);
            }
            if (dGate != null)
            {
                dGate[i] = dh * u * dGelu;
            }
        }
    }
}
