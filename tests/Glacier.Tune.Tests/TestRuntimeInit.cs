using System;
using System.Runtime.CompilerServices;

namespace Glacier.Tune.Tests;

internal static class TestRuntimeInit
{
    [ModuleInitializer]
    internal static void Initialize()
    {
        // Ensure central finite-difference gradient checks at eps=1e-3f run with exact FP32
        // activation matmul rather than int8 VNNI activation step quantization.
        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("GLACIER_CPU_VNNI")))
        {
            Environment.SetEnvironmentVariable("GLACIER_CPU_VNNI", "0");
        }
    }
}
