using System;
using System.IO;
using System.Threading.Tasks;
using Glacier.Tune.Expansion;
using Xunit;

namespace Glacier.Tune.Tests;

public sealed class RemediationSafetyTests
{
    private static string WriteCheckpoint(uint magic, int version, int dimension, int rank, int maxExperts, int activeCount, byte status = 0, float temp = 1.0f, int extraBytes = 0)
    {
        string path = Path.Combine(Path.GetTempPath(), $"moe_test_{Guid.NewGuid():N}.bin");
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs);
        bw.Write(magic);
        bw.Write(version);
        bw.Write(dimension);
        bw.Write(rank);
        bw.Write(maxExperts);
        bw.Write(activeCount);
        for (int i = 0; i < activeCount; i++)
        {
            bw.Write(status);
            bw.Write(temp);
            int floatCount = dimension + (dimension * rank) * 2;
            for (int f = 0; f < floatCount; f++) bw.Write(0.0f);
        }
        if (extraBytes > 0) bw.Write(new byte[extraBytes]);
        return path;
    }

    [Fact]
    public void PreallocatedMoeExpansionBank_Load_RejectsOversizedAndCorruptHeaders()
    {
        // Oversized dimension (OOM DoS guard)
        string huge = WriteCheckpoint(0x454F4D47u, 1, 1_000_000, 16, 4, 0);
        try { Assert.Throws<InvalidDataException>(() => PreallocatedMoeExpansionBank.Load(huge)); }
        finally { File.Delete(huge); }

        // Oversized rank
        string hugeRank = WriteCheckpoint(0x454F4D47u, 1, 16, 100_000, 4, 0);
        try { Assert.Throws<InvalidDataException>(() => PreallocatedMoeExpansionBank.Load(hugeRank)); }
        finally { File.Delete(hugeRank); }

        // Trailing bytes (length mismatch)
        string badLen = WriteCheckpoint(0x454F4D47u, 1, 4, 2, 2, 1, extraBytes: 8);
        try { Assert.Throws<InvalidDataException>(() => PreallocatedMoeExpansionBank.Load(badLen)); }
        finally { File.Delete(badLen); }

        // Invalid enum status
        string badEnum = WriteCheckpoint(0x454F4D47u, 1, 4, 2, 2, 1, status: 99);
        try { Assert.Throws<InvalidDataException>(() => PreallocatedMoeExpansionBank.Load(badEnum)); }
        finally { File.Delete(badEnum); }

        // Non-finite router temperature
        string badTemp = WriteCheckpoint(0x454F4D47u, 1, 4, 2, 2, 1, status: 2, temp: float.NaN);
        try { Assert.Throws<InvalidDataException>(() => PreallocatedMoeExpansionBank.Load(badTemp)); }
        finally { File.Delete(badTemp); }

        // 24-byte header requesting a multi-hundred-GiB pre-allocation must be rejected before allocation.
        string hugeAlloc = WriteCheckpoint(0x454F4D47u, 1, 65_535, 4_096, 256, 0);
        try { Assert.Throws<InvalidDataException>(() => PreallocatedMoeExpansionBank.Load(hugeAlloc)); }
        finally { File.Delete(hugeAlloc); }

        // Non-finite weight values
        string badWeights = WriteCheckpointWithValue(4, 2, 2, 1, float.PositiveInfinity);
        try { Assert.Throws<InvalidDataException>(() => PreallocatedMoeExpansionBank.Load(badWeights)); }
        finally { File.Delete(badWeights); }
    }

    private static string WriteCheckpointWithValue(int dimension, int rank, int maxExperts, int activeCount, float value)
    {
        string path = Path.Combine(Path.GetTempPath(), $"moe_test_{Guid.NewGuid():N}.bin");
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs);
        bw.Write(0x454F4D47u);
        bw.Write(1);
        bw.Write(dimension);
        bw.Write(rank);
        bw.Write(maxExperts);
        bw.Write(activeCount);
        for (int i = 0; i < activeCount; i++)
        {
            bw.Write((byte)2);
            bw.Write(1.0f);
            int floatCount = dimension + (dimension * rank) * 2;
            for (int f = 0; f < floatCount; f++) bw.Write(value);
        }
        return path;
    }

    [Fact]
    public void PreallocatedMoeExpansionBank_ConcurrentDispose_IsSafe()
    {
        var bank = new PreallocatedMoeExpansionBank(dimension: 8, rank: 2, maxExperts: 2);
        Parallel.For(0, 16, _ => bank.Dispose());
        bank.Dispose();
    }
}
