using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;
using Glacier.Tensor.Core;
using Glacier.Tune.Config;
using Glacier.Tune.Data;
using Glacier.Tune.Export;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Tune.Tests;

public unsafe class Gemma4DenseTuneTests
{
    private readonly ITestOutputHelper _output;

    public Gemma4DenseTuneTests(ITestOutputHelper output)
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

    internal sealed record Gemma4DenseSpec
    {
        public int HiddenDim { get; init; } = 32;
        public int FfnDim { get; init; } = 64;
        public int HeadCount { get; init; } = 4;
        public int HeadCountKvSwa { get; init; } = 2;
        public int HeadCountKvGlobal { get; init; } = 1;
        public int HeadDimSwa { get; init; } = 8;
        public int HeadDimGlobal { get; init; } = 16;
        public int SlidingWindow { get; init; } = 4;
        public int PleDim { get; init; } = 16;
        public float FinalLogitSoftcapping { get; init; } = 30.0f;
        public float AttnLogitSoftcapping { get; init; } = 0.0f;
        public float RopeFreqBase { get; init; } = 1_000_000f;
        public float RopeFreqBaseSwa { get; init; } = 10_000f;
        public float RmsNormEps { get; init; } = 1e-6f;
        public bool UseQ4_0 { get; init; } = false;
        public int Seed { get; init; } = 4040;
    }

    /// <summary>
    /// Builds a 4-layer Gemma 4 Dense GGUF exercising ALL E4B + 12B/31B features simultaneously:
    /// - Layer 0: SWA (headDim=8, headsKv=2, K+V separate, PLE, sandwich norms, layer_output_scale)
    /// - Layer 1: Global (headDim=16, headsKv=1, rope_freqs, intra-layer K=V [no attn_v], PLE, sandwich norms)
    /// - Layer 2: SWA Shared-KV (no K/V -> shares from Layer 0, PLE, sandwich norms)
    /// - Layer 3: Global Shared-KV (no K/V -> shares from Layer 1, PLE, sandwich norms)
    /// </summary>
    internal static void WriteSyntheticGemma4DenseGguf(string path, Gemma4DenseSpec spec)
    {
        var rng = new Random(spec.Seed);
        string[] vocab = SyntheticGgufBuilder.BuildGpt2ByteVocab("<bos>", "<eos>", "<|turn>", "<turn|>");
        int vocabSize = vocab.Length;
        int d = spec.HiddenDim;
        int ffn = spec.FfnDim;
        int nHeads = spec.HeadCount;
        int blockCount = 4;
        bool[] swaPattern = [true, false, true, false];
        uint[] headsKvPattern = [(uint)spec.HeadCountKvSwa, (uint)spec.HeadCountKvGlobal, (uint)spec.HeadCountKvSwa, (uint)spec.HeadCountKvGlobal];
        uint bosId = (uint)Array.IndexOf(vocab, "<bos>");
        uint eosId = (uint)Array.IndexOf(vocab, "<eos>");

        var metadata = new List<(string Key, GgufValueType Type, object Value)>
        {
            ("general.architecture", GgufValueType.String, "gemma4"),
            ("general.alignment", GgufValueType.Uint32, 32u),
            ("gemma4.block_count", GgufValueType.Uint32, (uint)blockCount),
            ("gemma4.context_length", GgufValueType.Uint32, 256u),
            ("gemma4.embedding_length", GgufValueType.Uint32, (uint)d),
            ("gemma4.feed_forward_length", GgufValueType.Uint32, (uint)ffn),
            ("gemma4.attention.head_count", GgufValueType.Uint32, (uint)nHeads),
            ("gemma4.attention.head_count_kv", GgufValueType.Array, headsKvPattern),
            ("gemma4.attention.key_length", GgufValueType.Uint32, (uint)spec.HeadDimGlobal),
            ("gemma4.attention.value_length", GgufValueType.Uint32, (uint)spec.HeadDimGlobal),
            ("gemma4.attention.key_length_swa", GgufValueType.Uint32, (uint)spec.HeadDimSwa),
            ("gemma4.attention.value_length_swa", GgufValueType.Uint32, (uint)spec.HeadDimSwa),
            ("gemma4.attention.layer_norm_rms_epsilon", GgufValueType.Float32, spec.RmsNormEps),
            ("gemma4.attention.sliding_window", GgufValueType.Uint32, (uint)spec.SlidingWindow),
            ("gemma4.attention.sliding_window_pattern", GgufValueType.Array, swaPattern),
            ("gemma4.attention.shared_kv_layers", GgufValueType.Uint32, 2u),
            ("gemma4.final_logit_softcapping", GgufValueType.Float32, spec.FinalLogitSoftcapping),
            ("gemma4.rope.freq_base", GgufValueType.Float32, spec.RopeFreqBase),
            ("gemma4.rope.freq_base_swa", GgufValueType.Float32, spec.RopeFreqBaseSwa),
            ("gemma4.rope.dimension_count", GgufValueType.Uint32, (uint)spec.HeadDimGlobal),
            ("gemma4.rope.dimension_count_swa", GgufValueType.Uint32, (uint)spec.HeadDimSwa),
            ("gemma4.embedding_length_per_layer_input", GgufValueType.Uint32, (uint)spec.PleDim),
            ("tokenizer.ggml.model", GgufValueType.String, "gemma4"),
            ("tokenizer.ggml.bos_token_id", GgufValueType.Uint32, bosId),
            ("tokenizer.ggml.eos_token_id", GgufValueType.Uint32, eosId),
            ("tokenizer.ggml.add_bos_token", GgufValueType.Bool, true),
            ("tokenizer.ggml.tokens", GgufValueType.Array, vocab),
        };
        if (spec.AttnLogitSoftcapping > 0f)
        {
            metadata.Add(("gemma4.attention.logit_softcapping", GgufValueType.Float32, spec.AttnLogitSoftcapping));
        }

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

        // Tied embeddings + output norm + global rope_freqs
        AddF32("token_embd.weight", RandFloats(d * vocabSize, 0.20f), (ulong)d, (ulong)vocabSize);
        AddF32("output_norm.weight", RandNormWeights(d), (ulong)d);
        float[] ropeFreqs = new float[spec.HeadDimGlobal / 2];
        for (int i = 0; i < ropeFreqs.Length; i++) ropeFreqs[i] = 1.0f + 0.15f * i;
        AddF32("rope_freqs.weight", ropeFreqs, (ulong)ropeFreqs.Length);

        if (spec.PleDim > 0)
        {
            int totalPle = blockCount * spec.PleDim;
            AddF32("per_layer_model_proj.weight", RandFloats(d * totalPle, 0.15f), (ulong)d, (ulong)totalPle);
            AddF32("per_layer_proj_norm.weight", RandNormWeights(spec.PleDim), (ulong)spec.PleDim);
            AddF32("per_layer_token_embd.weight", RandFloats(totalPle * vocabSize, 0.15f), (ulong)totalPle, (ulong)vocabSize);
        }

        for (int l = 0; l < blockCount; l++)
        {
            bool isSwa = swaPattern[l];
            int headDim = isSwa ? spec.HeadDimSwa : spec.HeadDimGlobal;
            int headsKv = isSwa ? spec.HeadCountKvSwa : spec.HeadCountKvGlobal;
            int qDim = nHeads * headDim;
            int kvDim = headsKv * headDim;

            AddF32($"blk.{l}.attn_norm.weight", RandNormWeights(d), (ulong)d);
            AddF32($"blk.{l}.post_attention_norm.weight", RandNormWeights(d), (ulong)d);
            AddF32($"blk.{l}.ffn_norm.weight", RandNormWeights(d), (ulong)d);
            AddF32($"blk.{l}.post_ffw_norm.weight", RandNormWeights(d), (ulong)d);
            AddF32($"blk.{l}.layer_output_scale.weight", [0.85f + 0.05f * l], 1UL);

            AddMat($"blk.{l}.attn_q.weight", d, qDim, 0.18f);
            AddF32($"blk.{l}.attn_q_norm.weight", RandNormWeights(headDim), (ulong)headDim);
            AddMat($"blk.{l}.attn_output.weight", qDim, d, 0.18f);

            if (l < 2)
            {
                // Layer 0 (SWA): separate K & V; Layer 1 (Global): intra-layer K=V (no attn_v.weight)
                AddMat($"blk.{l}.attn_k.weight", d, kvDim, 0.18f);
                AddF32($"blk.{l}.attn_k_norm.weight", RandNormWeights(headDim), (ulong)headDim);
                if (l == 0)
                {
                    AddMat($"blk.{l}.attn_v.weight", d, kvDim, 0.18f);
                }
            }
            // Layers 2 and 3 omit attn_k & attn_v -> cross-layer shared KV from layers 0 and 1!

            AddMat($"blk.{l}.ffn_gate.weight", d, ffn, 0.16f);
            AddMat($"blk.{l}.ffn_up.weight", d, ffn, 0.16f);
            AddMat($"blk.{l}.ffn_down.weight", ffn, d, 0.16f);

            if (spec.PleDim > 0)
            {
                AddMat($"blk.{l}.inp_gate.weight", d, spec.PleDim, 0.18f);
                AddMat($"blk.{l}.proj.weight", spec.PleDim, d, 0.18f);
                AddF32($"blk.{l}.post_norm.weight", RandNormWeights(d), (ulong)d);
            }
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
                case GgufValueType.Uint32: bw.Write((uint)val); break;
                case GgufValueType.Float32: bw.Write((float)val); break;
                case GgufValueType.Bool: bw.Write((byte)((bool)val ? 1 : 0)); break;
                case GgufValueType.String: WriteStr(bw, (string)val); break;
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
                default: throw new NotSupportedException($"Unsupported metadata type {type}");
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
    public void Gemma4Dense_ForwardParityVsGemma4Model_AndExactFiniteDifferenceGradients()
    {
        string path = Path.Combine(Path.GetTempPath(), $"gemma4_fd_{Guid.NewGuid():N}.gguf");
        try
        {
            WriteSyntheticGemma4DenseGguf(path, new Gemma4DenseSpec
            {
                UseQ4_0 = false,
                SlidingWindow = 4,
                FinalLogitSoftcapping = 30.0f,
                AttnLogitSoftcapping = 50.0f
            });

            int[] inputs = [5, 12, 25, 31, 40, 52, 61];
            int[] targets = [12, 25, 31, 40, 52, 61, 4];

            // 1. Exact forward parity against Glacier.Inference.Model.Gemma4Model
            float[] refLogits;
            using (var gguf = new GgufFile(path))
            using (var weights = new ModelWeights(gguf))
            using (var refModel = new Gemma4Model(weights, maxSeqLen: 64))
            {
                refLogits = new float[weights.VocabSize];
                refModel.ForwardBatch(inputs, 0, refLogits, null!, computeLogits: true);
            }

            var cfg = new LoraConfig
            {
                Rank = 4,
                Alpha = 8f,
                Seed = 77,
                TargetModules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "ple_inp_gate", "ple_proj"]
            };
            using var tuneModel = GgufLoraModel.Load(path, cfg, device: "cpu");

            Assert.Equal(UniversalArchitecture.Gemma4, tuneModel.Weights.ArchitectureFamily);
            Assert.Equal(4, tuneModel.Gemma4Blocks.Count);
            Assert.True(tuneModel.Gemma4Blocks[0].IsSharedKvProvider);
            Assert.True(tuneModel.Gemma4Blocks[1].IsSharedKvProvider);
            Assert.True(tuneModel.Gemma4Blocks[1].IsIntraLayerKvEqual);
            Assert.True(tuneModel.Gemma4Blocks[2].IsSharedKv);
            Assert.True(tuneModel.Gemma4Blocks[3].IsSharedKv);

            using (var tuneLogits = tuneModel.ForwardLastTokenLogits(inputs))
            {
                float cos = CosineSim(refLogits, tuneLogits.AsSpan());
                float maxAbs = MaxAbsDiff(refLogits, tuneLogits.AsSpan());
                _output.WriteLine($"Synthetic Gemma4Dense vs Gemma4Model forward parity: cos={cos:F7}, maxAbs={maxAbs:E3}");
                Assert.True(cos > 0.99999f, $"Forward parity cos={cos} < 0.99999");
                Assert.True(maxAbs < 1e-3f, $"Forward parity maxAbs={maxAbs} >= 1e-3");
            }

            // 2. Seed non-zero B matrices & verify exact finite-difference gradients (both checkpoint=false AND checkpoint=true!)
            var rng = new Random(123);
            foreach (var p in tuneModel.TrainableParameters)
            {
                var span = p.AsSpan();
                for (int i = 0; i < span.Length; i++)
                {
                    if (span[i] == 0f)
                        span[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.12);
                }
            }

            foreach (bool ckpt in new[] { false, true })
            {
                foreach (var p in tuneModel.TrainableParameters) p.Grad?.AsSpan().Clear();
                float loss = tuneModel.ForwardLossAndBackward(inputs, targets, checkpointActivations: ckpt);
                Assert.True(float.IsFinite(loss));

                const float eps = 3e-3f;
                float maxRelErr = 0f;
                int checkedCount = 0;

                var adapters = new (string Name, LoraAdapter Adapter)[]
                {
                    ("L0.q(SWA+KVProv)", tuneModel.Gemma4Blocks[0].QProj),
                    ("L0.k(SWA+KVProv)", tuneModel.Gemma4Blocks[0].KProj!),
                    ("L0.v(SWA+KVProv)", tuneModel.Gemma4Blocks[0].VProj!),
                    ("L0.ple_inp_gate", tuneModel.Gemma4Blocks[0].PleInpGateProj!),
                    ("L0.ple_proj", tuneModel.Gemma4Blocks[0].PleProj!),
                    ("L1.q(Global+K=V)", tuneModel.Gemma4Blocks[1].QProj),
                    ("L1.k(Global+K=V+KVProv)", tuneModel.Gemma4Blocks[1].KProj!),
                    ("L1.ffn_gate(GeGLU)", tuneModel.Gemma4Blocks[1].GateProj),
                    ("L1.ffn_up(GeGLU)", tuneModel.Gemma4Blocks[1].UpProj),
                    ("L1.ffn_down(GeGLU)", tuneModel.Gemma4Blocks[1].DownProj),
                    ("L2.q(SWA+SharedKV)", tuneModel.Gemma4Blocks[2].QProj),
                    ("L2.o(SWA+SharedKV)", tuneModel.Gemma4Blocks[2].OProj),
                    ("L3.q(Global+SharedKV)", tuneModel.Gemma4Blocks[3].QProj),
                    ("L3.ffn_down(Softcap)", tuneModel.Gemma4Blocks[3].DownProj),
                };

                foreach (var (name, adapter) in adapters)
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
                        double lossPlus = EvalLossDouble(tuneModel, inputs, targets);
                        pSpan[idx] = orig - eps;
                        double lossMinus = EvalLossDouble(tuneModel, inputs, targets);
                        pSpan[idx] = orig;

                        float numeric = (float)((lossPlus - lossMinus) / (2.0 * eps));
                        float denom = MathF.Max(1e-3f, MathF.Max(MathF.Abs(analytic), MathF.Abs(numeric)));
                        float relErr = MathF.Abs(analytic - numeric) / denom;
                        if (relErr > maxRelErr) maxRelErr = relErr;
                        checkedCount++;

                        Assert.True(MathF.Abs(analytic) > 1e-4f, $"[ckpt={ckpt}] {name} grad unexpectedly zero ({analytic:E3})");
                        Assert.True(relErr < 3e-3f,
                            $"[ckpt={ckpt}] {name} grad mismatch at idx={idx}: analytic={analytic:F6}, numeric={numeric:F6}, relErr={relErr:F6}");
                    }
                }

                _output.WriteLine($"[ckpt={ckpt}] Checked {checkedCount} Gemma 4 Dense params (SWA+Global+K=V+SharedKV+PLE+GeGLU+Softcap): maxRelErr={maxRelErr:E3}");
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void Gemma4Dense_SftDpoAndGgufMergerQ4_0_RoundTrip()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), $"gemma4_e2e_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        string baseGguf = Path.Combine(tmpDir, "gemma4_base.gguf");
        string sftDir = Path.Combine(tmpDir, "sft");
        string dpoDir = Path.Combine(tmpDir, "dpo");
        string mergedF32 = Path.Combine(tmpDir, "gemma4_merged_f32.gguf");
        string mergedQ4 = Path.Combine(tmpDir, "gemma4_merged_q4_0.gguf");

        try
        {
            WriteSyntheticGemma4DenseGguf(baseGguf, new Gemma4DenseSpec { UseQ4_0 = true });
            var cfg = new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 };
            using var model = GgufLoraModel.Load(baseGguf, cfg, device: "cpu");

            // Verify native Gemma 4 <|turn> formatting in ChatMlDataset
            Assert.True(model.Tokenizer.HasGemma4Turns);
            string sftJsonl = Path.Combine(tmpDir, "sft.jsonl");
            File.WriteAllText(sftJsonl, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"ok\"}]}\n");
            var ds = ChatMlDataset.FromFile(sftJsonl, model.Tokenizer, maxSeqLength: 64);
            Assert.Equal(1, ds.Count);
            Assert.Equal(model.Tokenizer.BosTokenId, ds.Examples[0].InputIds[0]);

            // SFT 2 steps -> SaveAdapter
            using (var trainer = new LoraTrainer(model, new TrainingArguments { Epochs = 2, LearningRate = 5e-3f, OutputDir = sftDir }))
            {
                trainer.Train(ds);
            }
            model.SaveAdapter(sftDir);
            string sftBin = Path.Combine(sftDir, "adapter_model.bin");

            // Chain DPO from SFT adapter -> SaveAdapter
            using var dpoModel = GgufLoraModel.Load(baseGguf, cfg, device: "cpu");
            dpoModel.LoadAdapter(sftBin);
            var pairs = DpoDataset.Tokenize([new DpoPreferencePair("hi", "ok!", "no")], dpoModel.Tokenizer, maxSeqLength: 64);
            using (var dpo = new DpoTrainer(dpoModel, new DpoTrainingArguments { Epochs = 2, LearningRate = 2e-3f, Beta = 0.1, OutputDir = dpoDir }))
            {
                var steps = dpo.Train(pairs);
                Assert.Equal(2, steps.Count);
                Assert.All(steps, s => Assert.True(double.IsFinite(s.Loss)));
            }
            dpoModel.SaveAdapter(dpoDir);
            string dpoBin = Path.Combine(dpoDir, "adapter_model.bin");

            int[] evalToks = [model.Tokenizer.BosTokenId, 5, 10, 15, 20, 25];
            using var adaptedLogits = dpoModel.ForwardLogits(evalToks);

            // Merge to F32 & Q4_0
            var resF32 = GgufMerger.Merge(baseGguf, dpoBin, mergedF32, new GgufMerger.MergeOptions { TargetQuantization = TargetQuantization.F32 });
            var resQ4 = GgufMerger.Merge(baseGguf, dpoBin, mergedQ4, new GgufMerger.MergeOptions { TargetQuantization = TargetQuantization.Auto });

            // L0: q,k,v,o,gate,up,down (7) + L1: q,k,o,gate,up,down (6) + L2: q,o,gate,up,down (5) + L3: q,o,gate,up,down (5) = 23
            Assert.Equal(23, resF32.AdaptedTensorCount);
            Assert.Equal(23, resQ4.AdaptedTensorCount);

            using var mF32 = GgufLoraModel.Load(mergedF32, new LoraConfig { Rank = 0 }, device: "cpu");
            Assert.Equal("gemma4", mF32.Gguf.Architecture);
            Assert.Equal(30.0f, mF32.Gguf.FinalLogitSoftcapping);
            Assert.Equal(4, mF32.Gguf.SlidingWindow);
            Assert.Equal(16, mF32.Weights.EmbeddingLengthPerLayerInput);
            Assert.Equal(2, mF32.Weights.SharedKvLayers);

            using var logitsF32 = mF32.ForwardLogits(evalToks);
            float cosF32 = CosineSim(adaptedLogits.AsSpan(), logitsF32.AsSpan());
            Assert.True(cosF32 > 0.9999f, $"Merged F32 cosine {cosF32} < 0.9999");

            using var mQ4 = GgufLoraModel.Load(mergedQ4, new LoraConfig { Rank = 0 }, device: "cpu");
            using var logitsQ4 = mQ4.ForwardLogits(evalToks);
            float cosQ4 = CosineSim(adaptedLogits.AsSpan(), logitsQ4.AsSpan());
            Assert.True(cosQ4 > 0.98f, $"Merged Q4_0 cosine {cosQ4} < 0.98");

            _output.WriteLine($"Gemma4Dense SFT->DPO->Merge verified: Adapted={resQ4.AdaptedTensorCount}, F32 cos={cosF32:F6}, Q4_0 cos={cosQ4:F6}");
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
    public void Gemma4_RealE4B_Q4_0_QAT_ForwardAndCudaBackwardParity()
    {
        string modelPath = @"D:\GlacierModels\gemma4_e4b_qat\gemma-4-E4B_q4_0-it.gguf";
        if (!File.Exists(modelPath))
        {
            _output.WriteLine($"Skipping real Gemma 4 E4B Q4_0 QAT hardware parity test (model not found at {modelPath}).");
            return;
        }

        // 1. Reference logits from Glacier.Inference.Model.Gemma4Model
        int[] promptTokens;
        float[] refLogits;
        using (var gguf = new GgufFile(modelPath))
        using (var weights = new ModelWeights(gguf))
        {
            var tok = new Glacier.Inference.Tokenizer.BpeTokenizer(gguf);
            Assert.True(tok.HasGemma4Turns);
            string formatted = "<bos><|turn>user\nWhat is 2 + 2? Reply with just the number.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
            promptTokens = tok.Encode(formatted);
            _output.WriteLine($"Real Gemma 4 E4B prompt ({promptTokens.Length} toks): [{string.Join(", ", promptTokens.Take(16))}...]");

            using var refModel = new Gemma4Model(weights, maxSeqLen: 128);
            refLogits = new float[weights.VocabSize];
            refModel.ForwardBatch(promptTokens, 0, refLogits, null!, computeLogits: true);
        }

        int refTop1 = ArgMax(refLogits);
        _output.WriteLine($"Gemma4Model reference top-1={refTop1} (logit={refLogits[refTop1]:F4})");

        // 2. Pure-C# CPU GgufLoraModel parity vs Gemma4Model
        using var cpuModel = GgufLoraModel.Load(modelPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 }, device: "cpu");
        Assert.Equal(42, cpuModel.Gemma4Blocks.Count);
        Assert.True(cpuModel.Weights.HasDirectPle);
        Assert.Equal(256, cpuModel.Weights.EmbeddingLengthPerLayerInput);
        Assert.Equal(18, cpuModel.Weights.SharedKvLayers);

        using var cpuLogits = cpuModel.ForwardLastTokenLogits(promptTokens);
        int cpuTop1 = ArgMax(cpuLogits.AsSpan());
        float cosRefCpu = CosineSim(refLogits, cpuLogits.AsSpan());
        _output.WriteLine($"Real Gemma 4 E4B Tune CPU vs Gemma4Model: top-1={cpuTop1} (ref={refTop1}), cos={cosRefCpu:F7}");
        Assert.Equal(refTop1, cpuTop1);
        Assert.True(cosRefCpu > 0.9999f, $"Real E4B CPU vs Gemma4Model cos={cosRefCpu} < 0.9999");

        // 3. CUDA/HIP GpuLoraEngine forward + checkpointed backward parity on real 5.15 GB Gemma 4 E4B Q4_0 QAT
        if (NativeGpuDriver.IsCudaSupported || NativeGpuDriver.IsHipSupported)
        {
            using var gpuModel = GgufLoraModel.Load(modelPath, new LoraConfig { Rank = 4, Alpha = 8f, Seed = 42 }, device: "auto");
            Assert.True(gpuModel.IsGpuAccelerated, "Expected Gemma 4 E4B Q4_0 QAT to accelerate on available CUDA/HIP GPU.");

            using var gpuLogits = gpuModel.ForwardLastTokenLogits(promptTokens);
            float cosCpuGpu = CosineSim(cpuLogits.AsSpan(), gpuLogits.AsSpan());
            int gpuTop1 = ArgMax(gpuLogits.AsSpan());
            _output.WriteLine($"Real Gemma 4 E4B CPU vs {gpuModel.Target} GPU: top-1={gpuTop1}, cos={cosCpuGpu:F7}");
            Assert.Equal(refTop1, gpuTop1);
            Assert.True(cosCpuGpu > 0.9999f, $"Real E4B CPU vs GPU cos={cosCpuGpu} < 0.9999");

            int[] targets = new int[promptTokens.Length];
            Array.Fill(targets, ChatMlDataset.IgnoreIndex);
            targets[^1] = refTop1;

            float cpuLoss = cpuModel.ForwardLossAndBackward(promptTokens, targets, checkpointActivations: true);
            float gpuLoss = gpuModel.ForwardLossAndBackward(promptTokens, targets, checkpointActivations: true);
            Assert.True(float.IsFinite(gpuLoss) && gpuLoss >= 0f);
            Assert.InRange(MathF.Abs(cpuLoss - gpuLoss), 0f, 1e-3f);

            float cosL0Q = CosineSim(cpuModel.Gemma4Blocks[0].QProj.AdapterB.Grad!.AsSpan(), gpuModel.Gemma4Blocks[0].QProj.AdapterB.Grad!.AsSpan());
            float cosL5Q = CosineSim(cpuModel.Gemma4Blocks[5].QProj.AdapterB.Grad!.AsSpan(), gpuModel.Gemma4Blocks[5].QProj.AdapterB.Grad!.AsSpan());
            float cosL22K = CosineSim(cpuModel.Gemma4Blocks[22].KProj!.AdapterB.Grad!.AsSpan(), gpuModel.Gemma4Blocks[22].KProj!.AdapterB.Grad!.AsSpan());
            float cosL24Q = CosineSim(cpuModel.Gemma4Blocks[24].QProj.AdapterB.Grad!.AsSpan(), gpuModel.Gemma4Blocks[24].QProj.AdapterB.Grad!.AsSpan());
            _output.WriteLine($"Real Gemma 4 E4B GPU vs CPU Backward: loss={gpuLoss:F6} vs {cpuLoss:F6}, grad cos L0.Q={cosL0Q:F6}, L5.Q(Global)={cosL5Q:F6}, L22.K(SharedKVProv)={cosL22K:F6}, L24.Q(SharedKVCons)={cosL24Q:F6}");

            Assert.True(cosL0Q > 0.9999f, $"L0.Q grad cos {cosL0Q} < 0.9999");
            Assert.True(cosL5Q > 0.9999f, $"L5.Q grad cos {cosL5Q} < 0.9999");
            Assert.True(cosL22K > 0.9999f, $"L22.K grad cos {cosL22K} < 0.9999");
            Assert.True(cosL24Q > 0.9999f, $"L24.Q grad cos {cosL24Q} < 0.9999");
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
            sumLoss -= (span[off + tgt] - maxVal) - Math.Log(sumExp);
            valid++;
        }
        return valid > 0 ? sumLoss / valid : 0.0;
    }

    private static int ArgMax(ReadOnlySpan<float> arr)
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

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > m) m = d;
        }
        return m;
    }
}
