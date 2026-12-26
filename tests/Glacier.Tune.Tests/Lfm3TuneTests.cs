using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Inference.Tokenizer;
using Glacier.Tensor.Core;
using Glacier.Tune.Config;
using Glacier.Tune.Data;
using Glacier.Tune.Export;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Tune.Tests;

public unsafe class Lfm3TuneTests
{
    private readonly ITestOutputHelper _output;

    public Lfm3TuneTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private const uint GgufMagic = 0x46554747;
    private const uint GgufVersion = 3;

    private enum GgufValueType : uint
    {
        Uint32 = 4,
        Float32 = 6,
        Bool = 7,
        String = 8,
        Array = 9
    }

    internal sealed record Lfm3Spec
    {
        public int HiddenDim { get; init; } = 32;
        public int FfnDim { get; init; } = 64;
        public int HeadCount { get; init; } = 4;
        public int HeadCountKv { get; init; } = 2;
        public int HeadDim { get; init; } = 8;
        public int LCache { get; init; } = 5;
        public int SlidingWindow { get; init; } = 4;
        public float RopeFreqBase { get; init; } = 1_000_000f;
        public float RopeFreqBaseSwa { get; init; } = 10_000f;
        public float RmsNormEps { get; init; } = 1e-5f;
        public bool UseQ4_0 { get; init; } = false;
        public bool UseSandwichNorms { get; init; } = true;
        public int Seed { get; init; } = 2026;
    }

    /// <summary>
    /// Builds a 4-layer hybrid LFM3 GGUF:
    /// Layer 0: ShortConv (head_count_kv=0, swa=false)
    /// Layer 1: Global GQA + QK-Norm + attn_gate + rope_freqs (head_count_kv=2, swa=false)
    /// Layer 2: ShortConv (head_count_kv=0, swa=false)
    /// Layer 3: SWA GQA + QK-Norm + attn_gate + SWA rope_freq_base (head_count_kv=2, swa=true)
    /// </summary>
    internal static void WriteSyntheticLfm3Gguf(string path, Lfm3Spec spec)
    {
        var rng = new Random(spec.Seed);
        string[] vocab = SyntheticGgufBuilder.BuildGpt2ByteVocab("<|startoftext|>", "<think>", "</think>");
        int vocabSize = vocab.Length;
        int d = spec.HiddenDim;
        int ffn = spec.FfnDim;
        int nHeads = spec.HeadCount;
        int nHeadsKv = spec.HeadCountKv;
        int headDim = spec.HeadDim;
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;
        int blockCount = 4;
        uint[] headCountKvArr = [0u, (uint)nHeadsKv, 0u, (uint)nHeadsKv];
        bool[] swaPattern = [false, false, false, true];
        uint bosId = (uint)Array.IndexOf(vocab, "<|startoftext|>");
        uint eosId = (uint)Array.IndexOf(vocab, "<|im_end|>");

        var metadata = new List<(string Key, GgufValueType Type, object Value)>
        {
            ("general.architecture", GgufValueType.String, "lfm3"),
            ("general.alignment", GgufValueType.Uint32, 32u),
            ("lfm3.block_count", GgufValueType.Uint32, (uint)blockCount),
            ("lfm3.context_length", GgufValueType.Uint32, 256u),
            ("lfm3.embedding_length", GgufValueType.Uint32, (uint)d),
            ("lfm3.feed_forward_length", GgufValueType.Uint32, (uint)ffn),
            ("lfm3.attention.head_count", GgufValueType.Uint32, (uint)nHeads),
            ("lfm3.attention.head_count_kv", GgufValueType.Array, headCountKvArr),
            ("lfm3.attention.key_length", GgufValueType.Uint32, (uint)headDim),
            ("lfm3.attention.value_length", GgufValueType.Uint32, (uint)headDim),
            ("lfm3.attention.layer_norm_rms_epsilon", GgufValueType.Float32, spec.RmsNormEps),
            ("lfm3.attention.sliding_window", GgufValueType.Uint32, (uint)spec.SlidingWindow),
            ("lfm3.attention.sliding_window_pattern", GgufValueType.Array, swaPattern),
            ("lfm3.rope.dimension_count", GgufValueType.Uint32, (uint)headDim),
            ("lfm3.rope.freq_base", GgufValueType.Float32, spec.RopeFreqBase),
            ("lfm3.rope.freq_base_swa", GgufValueType.Float32, spec.RopeFreqBaseSwa),
            ("lfm3.shortconv.l_cache", GgufValueType.Uint32, (uint)spec.LCache),
            ("tokenizer.ggml.model", GgufValueType.String, "gpt2"),
            ("tokenizer.ggml.pre", GgufValueType.String, "lfm2"),
            ("tokenizer.ggml.bos_token_id", GgufValueType.Uint32, bosId),
            ("tokenizer.ggml.eos_token_id", GgufValueType.Uint32, eosId),
            ("tokenizer.ggml.add_bos_token", GgufValueType.Bool, false),
            ("tokenizer.chat_template", GgufValueType.String, "{{- bos_token -}}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"),
            ("tokenizer.ggml.tokens", GgufValueType.Array, vocab),
        };

        var tensors = new List<(string Name, ulong[] Dims, GgufType Type, byte[] Data)>();

        float[] RandFloats(int count, float scale)
        {
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return arr;
        }

        float[] RandNormWeights(int count)
        {
            var arr = new float[count];
            for (int i = 0; i < count; i++)
                arr[i] = 0.85f + (float)(rng.NextDouble() * 0.30);
            return arr;
        }

        byte[] PackF32(float[] data)
        {
            var bytes = new byte[data.Length * sizeof(float)];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            return bytes;
        }

        byte[] PackMatrix(float[] data, int inDim, int outDim, bool useQ4_0, out GgufType type)
        {
            if (!useQ4_0 || inDim % 32 != 0)
            {
                type = GgufType.F32;
                return PackF32(data);
            }

            type = GgufType.Q4_0;
            int rowBytes = (inDim / 32) * sizeof(BlockQ4_0);
            var bytes = new byte[outDim * rowBytes];
            fixed (float* pSrc = data)
            fixed (byte* pDst = bytes)
            {
                for (int r = 0; r < outDim; r++)
                {
                    GgufMerger.QuantizeRowQ4_0(pSrc + (long)r * inDim, (BlockQ4_0*)(pDst + (long)r * rowBytes), inDim);
                }
            }
            return bytes;
        }

        void AddF32(string name, float[] data, params ulong[] dims)
            => tensors.Add((name, dims, GgufType.F32, PackF32(data)));

        void AddMat(string name, int inDim, int outDim, float scale)
        {
            float[] raw = RandFloats(inDim * outDim, scale);
            byte[] packed = PackMatrix(raw, inDim, outDim, spec.UseQ4_0, out var gtype);
            tensors.Add((name, [(ulong)inDim, (ulong)outDim], gtype, packed));
        }

        // Shared embeddings (tied LM head: no output.weight tensor, just like LFM3-1.7B)
        AddF32("token_embd.weight", RandFloats(d * vocabSize, 0.25f), (ulong)d, (ulong)vocabSize);
        AddF32("output_norm.weight", RandNormWeights(d), (ulong)d);

        float[] ropeFreqs = new float[headDim / 2];
        for (int i = 0; i < ropeFreqs.Length; i++) ropeFreqs[i] = 1.0f + 0.1f * i;
        AddF32("rope_freqs.weight", ropeFreqs, (ulong)ropeFreqs.Length);

        for (int l = 0; l < blockCount; l++)
        {
            AddF32($"blk.{l}.attn_norm.weight", RandNormWeights(d), (ulong)d);
            AddF32($"blk.{l}.ffn_norm.weight", RandNormWeights(d), (ulong)d);
            if (spec.UseSandwichNorms)
            {
                AddF32($"blk.{l}.post_attention_norm.weight", RandNormWeights(d), (ulong)d);
                AddF32($"blk.{l}.post_ffw_norm.weight", RandNormWeights(d), (ulong)d);
            }

            if (headCountKvArr[l] == 0)
            {
                AddMat($"blk.{l}.shortconv.in_proj.weight", d, 3 * d, 0.20f);
                AddF32($"blk.{l}.shortconv.conv.weight", RandFloats(spec.LCache * d, 0.35f), (ulong)spec.LCache, (ulong)d);
                AddMat($"blk.{l}.shortconv.out_proj.weight", d, d, 0.20f);
            }
            else
            {
                AddMat($"blk.{l}.attn_q.weight", d, qDim, 0.20f);
                AddMat($"blk.{l}.attn_k.weight", d, kvDim, 0.20f);
                AddMat($"blk.{l}.attn_v.weight", d, kvDim, 0.20f);
                AddMat($"blk.{l}.attn_output.weight", qDim, d, 0.20f);
                AddF32($"blk.{l}.attn_q_norm.weight", RandNormWeights(headDim), (ulong)headDim);
                AddF32($"blk.{l}.attn_k_norm.weight", RandNormWeights(headDim), (ulong)headDim);
                AddMat($"blk.{l}.attn_gate.weight", d, nHeads, 0.25f);
            }

            AddMat($"blk.{l}.ffn_gate.weight", d, ffn, 0.18f);
            AddMat($"blk.{l}.ffn_up.weight", d, ffn, 0.18f);
            AddMat($"blk.{l}.ffn_down.weight", ffn, d, 0.18f);
        }

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        bw.Write(GgufMagic);
        bw.Write(GgufVersion);
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)metadata.Count);

        static void WriteStr(BinaryWriter w, string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        foreach (var (key, type, val) in metadata)
        {
            WriteStr(bw, key);
            bw.Write((uint)type);
            switch (type)
            {
                case GgufValueType.Uint32:
                    bw.Write((uint)val);
                    break;
                case GgufValueType.Float32:
                    bw.Write((float)val);
                    break;
                case GgufValueType.Bool:
                    bw.Write((byte)((bool)val ? 1 : 0));
                    break;
                case GgufValueType.String:
                    WriteStr(bw, (string)val);
                    break;
                case GgufValueType.Array when val is string[] strs:
                    bw.Write((uint)GgufValueType.String);
                    bw.Write((ulong)strs.Length);
                    foreach (string s in strs) WriteStr(bw, s);
                    break;
                case GgufValueType.Array when val is uint[] uarr:
                    bw.Write((uint)GgufValueType.Uint32);
                    bw.Write((ulong)uarr.Length);
                    foreach (uint u in uarr) bw.Write(u);
                    break;
                case GgufValueType.Array when val is bool[] barr:
                    bw.Write((uint)GgufValueType.Bool);
                    bw.Write((ulong)barr.Length);
                    foreach (bool b in barr) bw.Write((byte)(b ? 1 : 0));
                    break;
                default:
                    throw new NotSupportedException($"Unsupported metadata type {type}");
            }
        }

        const ulong align = 32;
        ulong offset = 0;
        var offsets = new ulong[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            ulong rem = offset % align;
            if (rem != 0) offset += align - rem;
            offsets[i] = offset;
            offset += (ulong)tensors[i].Data.Length;
        }

        for (int i = 0; i < tensors.Count; i++)
        {
            var t = tensors[i];
            WriteStr(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong dim in t.Dims) bw.Write(dim);
            bw.Write((uint)t.Type);
            bw.Write(offsets[i]);
        }
        bw.Flush();

        long remHdr = fs.Position % (long)align;
        if (remHdr != 0) fs.Write(new byte[align - (ulong)remHdr]);
        long dataStart = fs.Position;

        for (int i = 0; i < tensors.Count; i++)
        {
            long target = dataStart + (long)offsets[i];
            if (target > fs.Position) fs.Write(new byte[target - fs.Position]);
            fs.Write(tensors[i].Data);
        }
        fs.Flush();
    }

    [Fact]
    public void Lfm3_ShortConvAndGqaBlocks_ExactFiniteDifferenceGradients()
    {
        string path = Path.Combine(Path.GetTempPath(), $"lfm3_fd_{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticLfm3Gguf(path, new Lfm3Spec { UseQ4_0 = false, UseSandwichNorms = true, SlidingWindow = 4 });
            var cfg = new LoraConfig { Rank = 4, Alpha = 8f, Seed = 77 };
            using var model = GgufLoraModel.Load(path, cfg, device: "cpu");

            Assert.Equal(UniversalArchitecture.Lfm2, model.Weights.ArchitectureFamily);
            Assert.True(model.IsHybrid);
            Assert.Equal(2, model.ShortConvBlocks.Count);
            Assert.Equal(2, model.Blocks.Count);
            Assert.Equal(5, model.Weights.ShortConvLCache);
            Assert.NotNull(model.Blocks[0].AttnGateProj);
            Assert.NotNull(model.Blocks[1].AttnGateProj);

            // Seed non-zero B matrices so all LoRA A and B gradients are strictly non-trivial
            var rng = new Random(999);
            foreach (var p in model.TrainableParameters)
            {
                var span = p.AsSpan();
                for (int i = 0; i < span.Length; i++)
                {
                    if (span[i] == 0f)
                        span[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.15);
                }
            }

            // Use seqLen = 7 (> LCache=5 AND > SlidingWindow=4) so both conv lags and SWA truncation are exercised!
            int[] inputs = [5, 12, 25, 31, 40, 52, 61];
            int[] targets = [12, 25, 31, 40, 52, 61, 4];

            foreach (var p in model.TrainableParameters) p.Grad?.AsSpan().Clear();
            float baseLoss = model.ForwardLossAndBackward(inputs, targets);
            Assert.True(float.IsFinite(baseLoss));

            const float eps = 3e-3f;
            int checkedParams = 0;
            float maxRelErr = 0f;

            // Check representative weights across ALL 4 layers (ShortConv L0/L2 + Global GQA L1 + SWA GQA L3)
            var adaptersToCheck = new (string Name, LoraAdapter Adapter)[]
            {
                ("L0.shortconv.in_proj", model.ShortConvBlocks[0].InProj),
                ("L0.shortconv.out_proj", model.ShortConvBlocks[0].OutProj),
                ("L0.ffn_gate", model.ShortConvBlocks[0].GateProj),
                ("L0.ffn_up", model.ShortConvBlocks[0].UpProj),
                ("L0.ffn_down", model.ShortConvBlocks[0].DownProj),
                ("L1.attn_q", model.Blocks[0].QProj),
                ("L1.attn_k", model.Blocks[0].KProj),
                ("L1.attn_v", model.Blocks[0].VProj),
                ("L1.attn_gate", model.Blocks[0].AttnGateProj!),
                ("L1.attn_output", model.Blocks[0].OProj),
                ("L3.attn_q(SWA)", model.Blocks[1].QProj),
                ("L3.attn_k(SWA)", model.Blocks[1].KProj),
                ("L3.attn_gate(SWA)", model.Blocks[1].AttnGateProj!),
                ("L3.ffn_down(SWA)", model.Blocks[1].DownProj),
            };

            foreach (var (name, adapter) in adaptersToCheck)
            {
                foreach (var param in new[] { adapter.AdapterA, adapter.AdapterB })
                {
                    var pSpan = param.AsSpan();
                    var gSpan = param.Grad!.AsSpan();
                    int idx = 0;
                    float bestAbs = -1f;
                    for (int k = 0; k < gSpan.Length; k++)
                    {
                        float a = MathF.Abs(gSpan[k]);
                        if (a > bestAbs) { bestAbs = a; idx = k; }
                    }
                    float orig = pSpan[idx];
                    float analytic = gSpan[idx];

                    pSpan[idx] = orig + eps;
                    double lossPlus = EvalLossDouble(model, inputs, targets);
                    pSpan[idx] = orig - eps;
                    double lossMinus = EvalLossDouble(model, inputs, targets);
                    pSpan[idx] = orig;

                    float numeric = (float)((lossPlus - lossMinus) / (2.0 * eps));
                    float denom = MathF.Max(1e-3f, MathF.Max(MathF.Abs(analytic), MathF.Abs(numeric)));
                    float relErr = MathF.Abs(analytic - numeric) / denom;
                    if (relErr > maxRelErr) maxRelErr = relErr;
                    checkedParams++;

                    Assert.True(MathF.Abs(analytic) > 1e-4f, $"{name} gradient was unexpectedly zero ({analytic:E3}).");
                    Assert.True(relErr < 3e-3f,
                        $"{name} grad mismatch at idx={idx}: analytic={analytic:F6}, numeric={numeric:F6}, relErr={relErr:F6}");
                }
            }

            _output.WriteLine($"Checked {checkedParams} LFM3 parameters across ShortConv + Global GQA + SWA GQA + attn_gate + sandwich norms. Max rel err = {maxRelErr:E3}");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void Lfm3_SftThenDpo_And_GgufMergerQ4_0_RoundTrip()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), $"lfm3_e2e_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        string baseGguf = Path.Combine(tmpDir, "lfm3_base.gguf");
        string sftAdapterDir = Path.Combine(tmpDir, "sft_adapter");
        string dpoAdapterDir = Path.Combine(tmpDir, "dpo_adapter");
        string mergedGguf = Path.Combine(tmpDir, "lfm3_merged_q4_0.gguf");
        string mergedF32Gguf = Path.Combine(tmpDir, "lfm3_merged_f32.gguf");

        try
        {
            WriteSyntheticLfm3Gguf(baseGguf, new Lfm3Spec { UseQ4_0 = true, UseSandwichNorms = true });

            var loraCfg = new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 };
            using var model = GgufLoraModel.Load(baseGguf, loraCfg, device: "cpu");

            // 1. Verify ChatMlDataset prepends LFM3 <|startoftext|> BOS token with IgnoreIndex mask
            var conv = new ChatConversation
            {
                Messages =
                [
                    new ChatMessage { Role = "user", Content = "hi" },
                    new ChatMessage { Role = "assistant", Content = "ok" }
                ]
            };
            var ex = ChatMlDataset.FormatAndTokenize(conv, model.Tokenizer, maxSeqLength: 64);
            Assert.Equal(model.Tokenizer.BosTokenId, ex.InputIds[0]);

            // 2. Run 2 SFT steps + SaveAdapter
            string sftJsonl = Path.Combine(tmpDir, "sft.jsonl");
            File.WriteAllText(sftJsonl, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"ok\"}]}\n");
            var sftDataset = ChatMlDataset.FromFile(sftJsonl, model.Tokenizer, maxSeqLength: 64);
            Assert.Equal(1, sftDataset.Count);
            using (var sftTrainer = new LoraTrainer(model, new TrainingArguments
            {
                Epochs = 2,
                LearningRate = 5e-3f,
                OutputDir = sftAdapterDir
            }))
            {
                sftTrainer.Train(sftDataset);
            }
            model.SaveAdapter(sftAdapterDir);
            string sftBin = Path.Combine(sftAdapterDir, "adapter_model.bin");
            Assert.True(File.Exists(sftBin));

            // 3. Reload into fresh model and chain DPO training
            using var dpoModel = GgufLoraModel.Load(baseGguf, loraCfg, device: "cpu");
            dpoModel.LoadAdapter(sftBin);

            var pairs = new List<DpoPreferencePair>
            {
                new("hi", "ok!", "no")
            };
            var tokPairs = DpoDataset.Tokenize(pairs, dpoModel.Tokenizer, maxSeqLength: 64);
            Assert.Single(tokPairs);

            using (var dpoTrainer = new DpoTrainer(dpoModel, new DpoTrainingArguments
            {
                Epochs = 2,
                LearningRate = 2e-3f,
                Beta = 0.1,
                OutputDir = dpoAdapterDir
            }))
            {
                var steps = dpoTrainer.Train(tokPairs);
                Assert.Equal(2, steps.Count);
                Assert.All(steps, s => Assert.True(double.IsFinite(s.Loss)));
            }
            dpoModel.SaveAdapter(dpoAdapterDir);
            string dpoBin = Path.Combine(dpoAdapterDir, "adapter_model.bin");
            Assert.True(File.Exists(dpoBin));

            // Capture logits with DPO adapter attached
            int[] evalToks = [model.Tokenizer.BosTokenId, 5, 10, 15, 20, 25];
            using var adaptedLogits = dpoModel.ForwardLogits(evalToks);

            // 4. Merge into F32 (lossless) and Q4_0 (Auto) GGUFs
            var resF32 = GgufMerger.Merge(baseGguf, dpoBin, mergedF32Gguf, new GgufMerger.MergeOptions
            {
                TargetQuantization = TargetQuantization.F32
            });
            var resQ4 = GgufMerger.Merge(baseGguf, dpoBin, mergedGguf, new GgufMerger.MergeOptions
            {
                TargetQuantization = TargetQuantization.Auto
            });

            // 2 ShortConv layers * 5 adapters (10) + 2 GQA layers * 8 adapters (16) = 26 adapted projections
            Assert.Equal(26, resF32.AdaptedTensorCount);
            Assert.Equal(26, resQ4.AdaptedTensorCount);

            // 5. Verify metadata preservation and merged forward logit parity!
            using var mergedF32Model = GgufLoraModel.Load(mergedF32Gguf, new LoraConfig { Rank = 0 }, device: "cpu");
            Assert.Equal("lfm3", mergedF32Model.Gguf.Architecture);
            Assert.Equal(5, mergedF32Model.Gguf.ShortConvLCache);
            Assert.Equal(4, mergedF32Model.Gguf.SlidingWindow);
            Assert.NotNull(mergedF32Model.Gguf.SlidingWindowPattern);
            Assert.NotNull(mergedF32Model.Gguf.HeadCountKvPattern);
            Assert.Equal(new[] { false, false, false, true }, mergedF32Model.Gguf.SlidingWindowPattern!);
            Assert.Equal(new[] { 0, 2, 0, 2 }, mergedF32Model.Gguf.HeadCountKvPattern!);

            using var mergedF32Logits = mergedF32Model.ForwardLogits(evalToks);
            float cosF32 = CosineSim(adaptedLogits.AsSpan(), mergedF32Logits.AsSpan());
            Assert.True(cosF32 > 0.9999f, $"Lossless F32 merged LFM3 logits cosine {cosF32} < 0.9999");

            using var mergedQ4Model = GgufLoraModel.Load(mergedGguf, new LoraConfig { Rank = 0 }, device: "cpu");
            using var mergedQ4Logits = mergedQ4Model.ForwardLogits(evalToks);
            float cosQ4 = CosineSim(adaptedLogits.AsSpan(), mergedQ4Logits.AsSpan());
            Assert.True(cosQ4 > 0.98f, $"Q4_0 merged LFM3 logits cosine {cosQ4} < 0.98");

            _output.WriteLine($"LFM3 SFT->DPO->Merge verified: AdaptedTensors={resQ4.AdaptedTensorCount}, F32 cos={cosF32:F6}, Q4_0 cos={cosQ4:F6}");
        }
        finally
        {
            if (Directory.Exists(tmpDir))
            {
                try { Directory.Delete(tmpDir, recursive: true); } catch { }
            }
        }
    }

    [Fact]
    public void Lfm3_Real1_7B_TokenizerAndForwardLogitParity_VsLlamaDoryOracle()
    {
        string modelPath = @"C:\Users\spuri\.gemini\antigravity\brain\132b2035-4a20-4d4b-bac4-b52db0a62672\scratch\LFM3-1.7B-QAD-Q4_0.gguf";
        if (!File.Exists(modelPath))
        {
            _output.WriteLine($"Skipping real LFM3-1.7B hardware parity test (model not present at {modelPath}).");
            return;
        }

        // Load with rank=0 (pure base weights) on CPU first
        using var cpuModel = GgufLoraModel.Load(modelPath, new LoraConfig { Rank = 0 }, device: "cpu");
        Assert.Equal("lfm3", cpuModel.Gguf.Architecture);
        Assert.Equal(24, cpuModel.LayerCount);
        Assert.Equal(13, cpuModel.ShortConvBlocks.Count);
        Assert.Equal(11, cpuModel.Blocks.Count);
        Assert.Equal(7, cpuModel.Weights.ShortConvLCache);

        // 1. Tokenizer parity check against llama_dory /tokenize
        string s0 = "Hello world! 2 + 2 = 4.";
        int[] expected0 = [35808, 1530, 9, 229, 26, 1510, 229, 26, 550, 229, 28, 22];
        int[] actual0 = cpuModel.Tokenizer.Encode(s0);
        _output.WriteLine($"TOK_0 actual ({actual0.Length}): [{string.Join(", ", actual0)}]");

        string s1 = "<|startoftext|><|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>17 * 20 = 340, 17 * 3 = 51, total 391.</think>391<|im_end|>\n";
        int[] expected1 = [124894, 124899, 5922, 207, 2992, 355, 229, 916, 767, 229, 1467, 39, 124900, 207, 124899, 63514, 207, 124901, 916, 767, 229, 397, 550, 229, 20662, 20, 229, 916, 767, 229, 27, 550, 229, 6643, 20, 2925, 229, 30284, 22, 124902, 30284, 124900, 207];
        int[] actual1 = cpuModel.Tokenizer.Encode(s1);
        Assert.Equal(expected1, actual1);

        string s2 = "<|startoftext|><|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nSolve x^2 - 5x + 6 = 0.<|im_end|>\n<|im_start|>assistant\n";
        int[] expected2 = [124894, 124899, 23630, 207, 3582, 437, 267, 11037, 16200, 22, 124900, 207, 124899, 5922, 207, 63504, 2552, 70, 26, 640, 229, 29, 96, 1510, 229, 30, 550, 229, 24, 22, 124900, 207, 124899, 63514, 207];
        int[] actual2 = cpuModel.Tokenizer.Encode(s2);
        _output.WriteLine($"TOK_2 actual ({actual2.Length}): [{string.Join(", ", actual2)}]");

        Assert.Equal(expected0, actual0);
        Assert.Equal(expected2, actual2);

        // 2. Short prompt forward logit & top-10 logprob parity vs llama_dory oracle
        using var logitsShort = cpuModel.ForwardLastTokenLogits(expected2);
        var logProbsShort = LogSoftmax(logitsShort.AsSpan());
        int argMaxShort = ArgMax(logProbsShort);
        _output.WriteLine($"Short prompt CPU top-1={argMaxShort} (lp={logProbsShort[argMaxShort]:F6}), oracle=124901 (-0.005007)");
        _output.WriteLine($"  lp[2596]={logProbsShort[2596]:F4} (oracle -6.2777), lp[2083]={logProbsShort[2083]:F4} (oracle -6.2960), lp[597]={logProbsShort[597]:F4} (oracle -6.7719)");
        Assert.Equal(124901, argMaxShort);
        Assert.InRange(MathF.Abs(logProbsShort[124901] - (-0.005007f)), 0f, 0.01f);
        Assert.InRange(MathF.Abs(logProbsShort[2596] - (-6.27768f)), 0f, 0.15f);
        Assert.InRange(MathF.Abs(logProbsShort[2083] - (-6.29595f)), 0f, 0.15f);

        // 3. Long prompt (326 tokens > SWA window 256!) forward parity vs llama_dory oracle
        string longText = "<|startoftext|><|im_start|>user\n" + string.Concat(Enumerable.Repeat("alpha beta gamma delta epsilon zeta eta theta ", 35)) + "Summary:<|im_end|>\n<|im_start|>assistant\n";
        int[] longToks = cpuModel.Tokenizer.Encode(longText);
        Assert.Equal(326, longToks.Length);

        using var logitsLong = cpuModel.ForwardLastTokenLogits(longToks);
        var logProbsLong = LogSoftmax(logitsLong.AsSpan());
        int argMaxLong = ArgMax(logProbsLong);
        _output.WriteLine($"Long SWA prompt (326 toks) CPU top-1={argMaxLong} (lp={logProbsLong[argMaxLong]:F6}), oracle=124901 (-0.002323)");
        _output.WriteLine($"  lp[597]={logProbsLong[597]:F4} (oracle -6.6895), lp[1798]={logProbsLong[1798]:F4} (oracle -6.9060)");
        Assert.Equal(124901, argMaxLong);
        Assert.InRange(MathF.Abs(logProbsLong[124901] - (-0.002323f)), 0f, 0.01f);
        Assert.InRange(MathF.Abs(logProbsLong[597] - (-6.689503f)), 0f, 0.20f);

        // 4. Auto/GPU parity check (verifies CUDA GpuLoraEngine accelerates LFM3-1.7B Q4_0 with exact parity!)
        if (NativeGpuDriver.IsCudaSupported || NativeGpuDriver.IsHipSupported)
        {
            using var gpuModel = GgufLoraModel.Load(modelPath, new LoraConfig { Rank = 4, Alpha = 8f }, device: "auto");
            Assert.True(gpuModel.IsGpuAccelerated, "Expected LFM3-1.7B-QAD-Q4_0 to accelerate on available CUDA/HIP GPU.");
            using var gpuLogits = gpuModel.ForwardLastTokenLogits(expected2);
            float cosCpuGpu = CosineSim(logitsShort.AsSpan(), gpuLogits.AsSpan());
            _output.WriteLine($"Real LFM3-1.7B CPU vs {gpuModel.Target} GPU logits cosine = {cosCpuGpu:F6}");
            Assert.True(cosCpuGpu > 0.9999f, $"CPU vs GPU cosine {cosCpuGpu} < 0.9999");

            // Also run 1 backward pass on BOTH CPU and GPU with identical seed to verify exact gradient parity!
            int[] targets = new int[expected2.Length];
            Array.Fill(targets, ChatMlDataset.IgnoreIndex);
            targets[^1] = 124901;
            float gpuLoss = gpuModel.ForwardLossAndBackward(expected2, targets, checkpointActivations: true);
            Assert.True(float.IsFinite(gpuLoss) && gpuLoss > 0f && gpuLoss < 1f, $"Unexpected LFM3 GPU loss={gpuLoss}");

            using var cpuGradModel = GgufLoraModel.Load(modelPath, new LoraConfig { Rank = 4, Alpha = 8f }, device: "cpu");
            float cpuLoss = cpuGradModel.ForwardLossAndBackward(expected2, targets, checkpointActivations: true);
            Assert.InRange(MathF.Abs(gpuLoss - cpuLoss), 0f, 1e-4f);

            // Check gradient cosine on layer 0 (ShortConv) and layer 2 (GQA) adapter B matrices
            float cosGradSc = CosineSim(
                cpuGradModel.ShortConvBlocks[0].InProj.AdapterB.Grad!.AsSpan(),
                gpuModel.ShortConvBlocks[0].InProj.AdapterB.Grad!.AsSpan());
            float cosGradGqa = CosineSim(
                cpuGradModel.Blocks[0].QProj.AdapterB.Grad!.AsSpan(),
                gpuModel.Blocks[0].QProj.AdapterB.Grad!.AsSpan());
            float cosGradGate = CosineSim(
                cpuGradModel.Blocks[0].AttnGateProj!.AdapterB.Grad!.AsSpan(),
                gpuModel.Blocks[0].AttnGateProj!.AdapterB.Grad!.AsSpan());
            _output.WriteLine($"Real LFM3-1.7B {gpuModel.Target} GPU vs CPU Backward: loss={gpuLoss:F6} vs {cpuLoss:F6}, grad cos SC={cosGradSc:F6}, GQA.Q={cosGradGqa:F6}, GQA.AttnGate={cosGradGate:F6}");
            Assert.True(cosGradSc > 0.9999f, $"ShortConv grad cos {cosGradSc} < 0.9999");
            Assert.True(cosGradGqa > 0.9999f, $"GQA Q grad cos {cosGradGqa} < 0.9999");
            Assert.True(cosGradGate > 0.9999f, $"GQA AttnGate grad cos {cosGradGate} < 0.9999");
        }
    }

    private static double EvalLossDouble(GgufLoraModel model, int[] inputs, int[] targets)
    {
        using var logits = model.ForwardLogits(inputs);
        var span = logits.AsSpan();
        int vocab = model.VocabSize;
        double sumLoss = 0.0;
        int valid = 0;
        for (int t = 0; t < inputs.Length; t++)
        {
            int tgt = targets[t];
            if (tgt < 0) continue;
            int off = t * vocab;
            double maxVal = double.NegativeInfinity;
            for (int v = 0; v < vocab; v++)
            {
                double x = span[off + v];
                if (x > maxVal) maxVal = x;
            }
            double sumExp = 0.0;
            for (int v = 0; v < vocab; v++)
                sumExp += Math.Exp(span[off + v] - maxVal);
            double logProb = (span[off + tgt] - maxVal) - Math.Log(sumExp);
            sumLoss -= logProb;
            valid++;
        }
        return valid > 0 ? sumLoss / valid : 0.0;
    }

    private static float[] LogSoftmax(ReadOnlySpan<float> logits)
    {
        float maxVal = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
            if (logits[i] > maxVal) maxVal = logits[i];

        double sumExp = 0.0;
        for (int i = 0; i < logits.Length; i++)
            sumExp += Math.Exp(logits[i] - maxVal);

        float logZ = maxVal + (float)Math.Log(sumExp);
        var res = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
            res[i] = logits[i] - logZ;
        return res;
    }

    private static int ArgMax(float[] arr)
    {
        int best = 0;
        for (int i = 1; i < arr.Length; i++)
            if (arr[i] > arr[best]) best = i;
        return best;
    }

    private static float CosineSim(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }
        return (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12));
    }
}
