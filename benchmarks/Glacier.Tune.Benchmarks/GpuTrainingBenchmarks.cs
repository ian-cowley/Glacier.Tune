namespace Glacier.Tune.Benchmarks;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using BenchmarkDotNet.Attributes;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Quant;
using Glacier.Tune.Config;
using Glacier.Tune.Gpu;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;

/// <summary>
/// Benchmarks full end-to-end LoRA training steps (Forward + Tiled Cross-Entropy + Reverse-Mode Backward + AdamW)
/// across CPU SIMD, NVIDIA CUDA, and AMD ROCm/HIP backends on real hardware.
/// </summary>
[MemoryDiagnoser]
public class GpuTrainingBenchmarks : IDisposable
{
    private string? _tempDir;
    private string? _ggufPath;
    private int[] _inputTokens = [];
    private int[] _targetTokens = [];

    private GgufLoraModel? _cudaModel;
    private StatefulAdamW? _cudaOpt;
    private GgufLoraModel? _hipModel;
    private StatefulAdamW? _hipOpt;

    [Params(128, 256)]
    public int SeqLen { get; set; } = 128;

    [GlobalSetup]
    public void Setup()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), "GlacierTuneGpuBench_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_tempDir);
        _ggufPath = Path.Combine(_tempDir, "bench_q4k.gguf");
        BuildSyntheticQ4KGguf(_ggufPath, layerCount: 4, hiddenDim: 512, ffnDim: 1024, nHeadsQ: 8, nHeadsKv: 4, vocabSize: 4096);

        _inputTokens = new int[SeqLen];
        _targetTokens = new int[SeqLen];
        for (int t = 0; t < SeqLen; t++)
        {
            _inputTokens[t] = 1 + (t * 17) % 4090;
            _targetTokens[t] = t == 0 ? -100 : 1 + ((t + 1) * 17) % 4090;
        }

        var cfg = new LoraConfig { Rank = 16, Alpha = 32f, Seed = 42 };
        if (NativeGpuDriver.IsCudaSupported)
        {
            _cudaModel = GgufLoraModel.Load(_ggufPath, cfg, device: "cuda");
            _cudaOpt = new StatefulAdamW(_cudaModel.TrainableParameters, lr: 1e-4f);
        }
        if (NativeGpuDriver.IsHipSupported)
        {
            _hipModel = GgufLoraModel.Load(_ggufPath, cfg, device: "hip");
            _hipOpt = new StatefulAdamW(_hipModel.TrainableParameters, lr: 1e-4f);
        }
    }

    [GlobalCleanup]
    public void Cleanup() => Dispose();

    [Benchmark]
    public float TrainStep_Cuda()
    {
        if (_cudaModel == null || _cudaOpt == null) return 0f;
        float loss = _cudaModel.ForwardLossAndBackward(_inputTokens, _targetTokens, checkpointActivations: false);
        _cudaOpt.Step();
        _cudaOpt.ZeroGrad();
        return loss;
    }

    [Benchmark]
    public float TrainStep_Hip()
    {
        if (_hipModel == null || _hipOpt == null) return 0f;
        float loss = _hipModel.ForwardLossAndBackward(_inputTokens, _targetTokens, checkpointActivations: false);
        _hipOpt.Step();
        _hipOpt.ZeroGrad();
        return loss;
    }

    public static void RunConsole()
    {
        Console.WriteLine("\n--- End-to-End LoRA Training Step Benchmarks (4L, D=512, FFN=1024, V=4096, Q4_K, R=16) ---");
        Console.WriteLine($"CUDA available: {NativeGpuDriver.IsCudaSupported} | HIP available: {NativeGpuDriver.IsHipSupported}");

        string tempDir = Path.Combine(Path.GetTempPath(), "GlacierTuneGpuConsole_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string ggufPath = Path.Combine(tempDir, "bench_q4k.gguf");
            BuildSyntheticQ4KGguf(ggufPath, layerCount: 4, hiddenDim: 512, ffnDim: 1024, nHeadsQ: 8, nHeadsKv: 4, vocabSize: 4096);

            foreach (int seqLen in new[] { 128, 256 })
            {
                int[] inputs = new int[seqLen];
                int[] targets = new int[seqLen];
                for (int t = 0; t < seqLen; t++)
                {
                    inputs[t] = 1 + (t * 17) % 4090;
                    targets[t] = t == 0 ? -100 : 1 + ((t + 1) * 17) % 4090;
                }

                RunBackendConsole("CPU", "cpu", ggufPath, inputs, targets, iters: 3);
                if (NativeGpuDriver.IsCudaSupported)
                {
                    RunBackendConsole("CUDA", "cuda", ggufPath, inputs, targets, iters: 10);
                }
                if (NativeGpuDriver.IsHipSupported)
                {
                    RunBackendConsole("HIP", "hip", ggufPath, inputs, targets, iters: 10);
                }
            }
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    private static void RunBackendConsole(string label, string device, string ggufPath, int[] inputs, int[] targets, int iters)
    {
        using var model = GgufLoraModel.Load(ggufPath, new LoraConfig { Rank = 16, Alpha = 32f, Seed = 42 }, device: device);
        using var opt = new StatefulAdamW(model.TrainableParameters, lr: 1e-4f);

        string hwInfo = model.IsGpuAccelerated && GpuLoraEngine.Current is { } eng
            ? $"{eng.DeviceName} ({eng.ArchString}, warp={eng.WarpSize})"
            : "CPU SIMD";

        float Step()
        {
            float loss = model.ForwardLossAndBackward(inputs, targets, checkpointActivations: false);
            opt.Step();
            opt.ZeroGrad();
            return loss;
        }

        // Warmup
        for (int w = 0; w < 2; w++) Step();

        float lastLoss = 0f;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            lastLoss = Step();
        }
        sw.Stop();

        double avgMs = sw.Elapsed.TotalMilliseconds / iters;
        double tokPerSec = avgMs > 0 ? inputs.Length / (avgMs / 1000.0) : 0.0;
        Console.WriteLine($"[{label,-4} T={inputs.Length,3}] {hwInfo} | Step: {avgMs,8:F2} ms | {tokPerSec,9:N0} tok/s | Loss={lastLoss:F4}");
    }

    public void Dispose()
    {
        _cudaOpt?.Dispose();
        _cudaModel?.Dispose();
        _hipOpt?.Dispose();
        _hipModel?.Dispose();
        if (_tempDir != null && Directory.Exists(_tempDir))
        {
            try { Directory.Delete(_tempDir, recursive: true); } catch { }
        }
        GC.SuppressFinalize(this);
    }

    private static unsafe void BuildSyntheticQ4KGguf(
        string path, int layerCount, int hiddenDim, int ffnDim, int nHeadsQ, int nHeadsKv, int vocabSize)
    {
        int headDim = hiddenDim / nHeadsQ;
        int kvDim = nHeadsKv * headDim;
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);

        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        ulong Q4KBytes(int inDim, int outDim) => ((ulong)inDim / 256UL) * 144UL * (ulong)outDim;

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, ulong ByteSize)>
        {
            ("token_embd.weight", [(ulong)hiddenDim, (ulong)vocabSize], GgufType.F32, (ulong)(hiddenDim * vocabSize * 4)),
            ("output.weight", [(ulong)hiddenDim, (ulong)vocabSize], GgufType.Q4_K, Q4KBytes(hiddenDim, vocabSize)),
            ("output_norm.weight", [(ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * 4))
        };

        for (int l = 0; l < layerCount; l++)
        {
            tensors.Add(($"blk.{l}.attn_norm.weight", [(ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * 4)));
            tensors.Add(($"blk.{l}.attn_q.weight", [(ulong)hiddenDim, (ulong)hiddenDim], GgufType.Q4_K, Q4KBytes(hiddenDim, hiddenDim)));
            tensors.Add(($"blk.{l}.attn_k.weight", [(ulong)hiddenDim, (ulong)kvDim], GgufType.Q4_K, Q4KBytes(hiddenDim, kvDim)));
            tensors.Add(($"blk.{l}.attn_v.weight", [(ulong)hiddenDim, (ulong)kvDim], GgufType.Q4_K, Q4KBytes(hiddenDim, kvDim)));
            tensors.Add(($"blk.{l}.attn_output.weight", [(ulong)hiddenDim, (ulong)hiddenDim], GgufType.Q4_K, Q4KBytes(hiddenDim, hiddenDim)));
            tensors.Add(($"blk.{l}.ffn_norm.weight", [(ulong)hiddenDim], GgufType.F32, (ulong)(hiddenDim * 4)));
            tensors.Add(($"blk.{l}.ffn_gate.weight", [(ulong)hiddenDim, (ulong)ffnDim], GgufType.Q4_K, Q4KBytes(hiddenDim, ffnDim)));
            tensors.Add(($"blk.{l}.ffn_up.weight", [(ulong)hiddenDim, (ulong)ffnDim], GgufType.Q4_K, Q4KBytes(hiddenDim, ffnDim)));
            tensors.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)hiddenDim], GgufType.Q4_K, Q4KBytes(ffnDim, hiddenDim)));
        }

        bw.Write((uint)0x46554747);
        bw.Write((uint)3);
        bw.Write((ulong)tensors.Count);

        var meta = new List<Action>
        {
            () => { WriteStr(bw, "general.architecture"); bw.Write((uint)8); WriteStr(bw, "qwen2"); },
            () => { WriteStr(bw, "qwen2.block_count"); bw.Write((uint)4); bw.Write((uint)layerCount); },
            () => { WriteStr(bw, "qwen2.context_length"); bw.Write((uint)4); bw.Write((uint)512); },
            () => { WriteStr(bw, "qwen2.embedding_length"); bw.Write((uint)4); bw.Write((uint)hiddenDim); },
            () => { WriteStr(bw, "qwen2.feed_forward_length"); bw.Write((uint)4); bw.Write((uint)ffnDim); },
            () => { WriteStr(bw, "qwen2.attention.head_count"); bw.Write((uint)4); bw.Write((uint)nHeadsQ); },
            () => { WriteStr(bw, "qwen2.attention.head_count_kv"); bw.Write((uint)4); bw.Write((uint)nHeadsKv); },
            () => { WriteStr(bw, "qwen2.attention.layer_norm_rms_epsilon"); bw.Write((uint)6); bw.Write(1e-5f); },
            () => { WriteStr(bw, "qwen2.rope.freq_base"); bw.Write((uint)6); bw.Write(10000.0f); },
            () => { WriteStr(bw, "tokenizer.ggml.bos_token_id"); bw.Write((uint)4); bw.Write((uint)1); },
            () => { WriteStr(bw, "tokenizer.ggml.eos_token_id"); bw.Write((uint)4); bw.Write((uint)2); },
            () =>
            {
                WriteStr(bw, "tokenizer.ggml.tokens");
                bw.Write((uint)9);
                bw.Write((uint)8);
                bw.Write((ulong)vocabSize);
                for (int i = 0; i < vocabSize; i++) WriteStr(bw, $"[tok_{i}]");
            }
        };

        bw.Write((ulong)meta.Count);
        foreach (var m in meta) m();

        ulong offset = 0;
        foreach (var (name, dims, type, byteSize) in tensors)
        {
            WriteStr(bw, name);
            bw.Write((uint)dims.Length);
            foreach (var d in dims) bw.Write(d);
            bw.Write((uint)type);
            bw.Write(offset);
            ulong rem = byteSize % 32;
            offset += rem == 0 ? byteSize : byteSize + (32 - rem);
        }

        long pos = fs.Position;
        long hRem = pos % 32;
        if (hRem != 0) bw.Write(new byte[(int)(32 - hRem)]);

        foreach (var (name, _, type, byteSize) in tensors)
        {
            byte[] buf = new byte[byteSize];
            if (type == GgufType.F32)
            {
                fixed (byte* pB = buf)
                {
                    float* pF = (float*)pB;
                    int cnt = (int)(byteSize / 4);
                    bool isNorm = name.EndsWith("norm.weight", StringComparison.Ordinal);
                    for (int i = 0; i < cnt; i++) pF[i] = isNorm ? 1.0f : MathF.Sin((i + 1) * 1.13f) * 0.05f;
                }
            }
            else if (type == GgufType.Q4_K)
            {
                fixed (byte* pB = buf)
                {
                    BlockQ4_K* pBlk = (BlockQ4_K*)pB;
                    int cnt = (int)(byteSize / (ulong)sizeof(BlockQ4_K));
                    for (int b = 0; b < cnt; b++)
                    {
                        pBlk[b].Delta = (Half)0.01f;
                        pBlk[b].DeltaMin = (Half)0.0f;
                        for (int s = 0; s < 12; s++) pBlk[b].Scales[s] = 1;
                        for (int q = 0; q < 128; q++) pBlk[b].Qs[q] = 0x21;
                    }
                }
            }
            bw.Write(buf);
            ulong rem = byteSize % 32;
            if (rem != 0) bw.Write(new byte[(int)(32 - rem)]);
        }
    }
}
