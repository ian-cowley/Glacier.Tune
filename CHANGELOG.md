# Changelog

## v1.15.0 (2026-12-26)

- **Pure-C# Verifier-Guided RLVR (`PR #43`):** Added `RlvrTrainer` supporting Dr. GRPO length-unbiased mean-only advantage, DAPO asymmetric clip-higher (`0.20`/`0.28`) + zero-variance group filtering, optional GSPO sequence geometric-mean ratio clipping, and Schulman `k3` KL penalty.
- **Verifier-Gated On-Policy GKD & Rollout Sampling:** Added `ForwardGkdLogitDistillationAndBackward` (Reverse-KL / Generalized beta-JSD), tiled per-token log-prob & weighted-NLL policy-gradient kernels in `FusedCrossEntropyLoss`, autoregressive rollout sampling (`GgufLoraModel.GenerateCompletion`), and Native-AOT `RlvrBuiltinVerifier` covering all 8 corpus verifier domains (C# Roslyn, Python runtime, HTML/CSS/JS DOM, HLSL DXC, FinalAnswer, ToolCall, UnifiedDiff, Regex).

## v1.14.0 (2026-12-26)

- **LoRA+ Asymmetric Learning Rates (`PR #41`):** Added `lr_B = lambda * lr_A` across `StatefulAdamW`, `TrainingArguments`, `DpoTrainingArguments`, `LoraTrainer`, and `DpoTrainer`.
- **Quantized-Aware PiSSA Principal SVD Init:** Added `PissaInitializer` (`LoraInitMethod.Pissa`) with frozen zero-perturbation residual across CPU/CUDA/HIP/Metal 4, `SaveAdapter`/`LoadAdapter`, and exact `GgufMerger` fusion across Llama/Qwen/LFM3/Gemma 4/GDN.
- **GKD Reverse-KL & Generalized Beta-JSD:** Added exact analytical logit distillation (`DistillationDivergence`, `ComputeGkdLogitDivergenceAndCe`).

## v1.13.0 (2026-12-26)

- **Native Apple Silicon Metal 4 GPU Training (`PR #39`):** Wired zero-copy UMA Metal 4 training into `GpuLoraEngine` (`GpuLoraBackend.Metal`, `GpuTarget.Metal`, `GpuTarget.Auto` on macOS) with all 31 MSL 3.1/4 training kernels (`F32`/`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` forward & backward GEMM, batched command-buffer encoding, RMSNorm, SwiGLU, NeoX RoPE, `<= 16.5 KiB` TG-mem FlashAttention-2, resident LoRA, and tiled CE) accelerating Llama/Qwen dense, LFM3, and Gemma 4 Dense SFT + DPO natively on Apple Silicon.

## v1.12.0 (2026-12-25)

- **Native Pure-C# Gemma 4 Dense (`E4B`/`12B`/`31B`) Training (`PR #37`):** Added `GeluGluKernel`, `Gemma4DenseBlock`, heterogeneous SWA/Global heads, intra-layer `K=V` and cross-layer Shared-KV backward, Direct PLE, sandwich post-norms, layer output scale, GPU-tiled softcapped LM-head CE, CUDA/HIP `GpuLoraEngine` offload, `GgufMerger` support, and native Gemma 4 turn formatting in `ChatMlDataset`.

## v1.11.0 (2026-12-25)

- **Native Pure-C# LFM3 / LFM2 Training (`PR #35`):** Added `Lfm3ShortConvBlock`, SWA attention, per-head `attn_gate`, sandwich post-norms, dotted projection adapter loading/merging (`GgufMerger`), and CUDA/HIP `GpuLoraEngine` support; aligned `Glacier.Inference 1.16.3`.
- **Metal 4 Kernel Optimization & Hardening (`PR #29`, `PR #31`, `PR #33`):** Vectorized `gemm_f32_batch` with `float4` dot and cached `Q4_K` sub-block scales in threadgroup memory, hardened Metal encoder `EndEncoding` / `Q8_0`/`Q4_0` backward bounds / `rmsnorm_bwd` dim checks, and added Apple M6 Metal 4 v1.10.0 training kernel benchmark docs.

## v1.10.0 (2026-12-21)

- **Apple Silicon Metal 4 LoRA & Backward Kernels:** Added `MetalLoraKernels.cs` and wired Metal 4 dispatch into `GpuLoraEngine.cs` (`gemm_f32_batch`, `gemm_q4_k_bwd`, `gemm_q8_0_bwd`, `rmsnorm_bwd`, `lora_proj_lr`, `ce_tile_stats`), with `MetalTuneBackendTests.cs`.
- **Hardening Since `v1.9.1`:** Fixed GPU backward kernels (`tune_bwd.cu` / `tune_bwd.hsaco`), VRAM reallocation, NaN handling in `TuneSimdMath.cs`, and MoE checkpoint loading (`PreallocatedMoeExpansionBank.cs`, `Inkling2HeadLoraTrainer.cs`); added `RemediationSafetyTests.cs`.
- **NuGet Dependency Bumps:** `Glacier.Gpu` `2.0.0 -> 2.1.0`, `Glacier.Inference` `1.15.0 -> 1.16.0`, `Glacier.Tensor` `2.0.0 -> 2.1.0`.
- **Verified Apple M6 Benchmarks** (`MTLGPUFamilyApple11`, `macOS 27.3.0`, `.NET 10.0.16`, Release, `DOTNET_GCHeapHardLimit=0x200000000`):
  - `gemm_f32_batch` (`B=8,K=1024,M=1024`): `91.50 GFLOPS` (median `0.1834 ms`).
  - `gemm_q4_k_bwd` (`B=8,K=1024,M=1024`): `43.86 GFLOPS` (median `0.3826 ms`).
  - `gemm_q8_0_bwd` (`B=8,K=1024,M=1024`): `58.25 GFLOPS` (median `0.2880 ms`).
  - `rmsnorm_bwd` (`B=8,D=2048`): `1.634 GB/s` (median `0.1253 ms`).
  - `lora_proj_lr` (`B=8,D=2048,R=16`): `4.373 GFLOPS` (median `0.1199 ms`).
  - `ce_tile_stats` (`B=8,V=2048`): `0.589 GB/s` (median `0.1113 ms`).

## v1.9.1 (2026-12-15)

- **Dependency Alignment:** Aligned `Glacier.Gpu` and `Glacier.Tensor` package dependencies to `2.0.0`.

## v1.9.0 (2026-12-13)

- **Dual-Backend NVIDIA CUDA & AMD ROCm/HIP Training (`GpuLoraEngine` + `NativeGpuDriver`):** Refactored `GpuLoraEngine`, `GpuLoraEngine.Forward.cs`, `GpuLoraEngine.Backward.cs`, `GpuLoraEngine.Memory.cs`, `GgufLoraModel`, `LoraAdapter`, and `LoraTrainer` to dispatch through `Glacier.Inference.Gpu.NativeGpuDriver`, supporting both NVIDIA CUDA (`nvcuda.dll` / `libcuda.so.1`) and AMD ROCm/HIP (`amdhip64.dll` / `libamdhip64.so`) with explicit `GpuLoraBackend` (`Auto`, `Cuda`, `Hip`) and `"hip"` / `"rocm"` / `"amd"` / `"cuda"` device selectors.
- **Wave32 / Wave64 Portable Backward Kernels (`hip_compat.cuh` + `tune_bwd.hsaco`):** Ported `tune_bwd.cu` using `hip_compat.cuh` with compile-time wavefront width (`GLACIER_WARP_SIZE`) and 32-lane subwarp reductions (`glacier_subwarp32_reduce_sum`). Added `build_tune_kernels_hip.sh` (`-mcode-object-version=4`) targeting Wave32 (`gfx1150`, `gfx1100`, `gfx1200`) and Wave64 (`gfx90a`, `gfx942`), plus embedded `tune_bwd.hsaco`.
- **Cross-Vendor Hardware Parity & Benchmarks:** Added AMD HIP vs CPU and AMD HIP vs RTX 4060 CUDA parity tests across `F32`, `Q4_0`, `Q8_0`, and `Q4_K`, plus `GpuTrainingBenchmarks` comparing CPU SIMD, RTX 4060 CUDA, and Radeon 890M HIP.

## v1.8.1 (2026-12-09)

- Aligned `Glacier.Inference` package dependency to `1.13.1`.

## v1.8.0 (2026-12-09)

- **Label-Free MDL Bits-Per-Byte Continual-Learning Gate (`BpbConsolidationGate`):** Added Native AOT-safe `BpbConsolidationGate`, `BpbGateOptions`, `BpbTokenSample`, and `BpbConsolidationGateReport` powered by `Glacier.Inference 1.13.0` (`TokenSurprisalScorer`) to accept consolidated/tuned checkpoints only when held-out domain bits-per-byte improves without general anchor regression.

## v1.7.4 (2026-12-07)

- Aligned `Glacier.Tensor` package dependency to `1.3.0`.

## v1.7.3 (2026-12-07)

- Aligned `Glacier.Inference` package dependency to `1.12.0`.

## v1.7.2

- Aligned `Glacier.Tensor` (`1.2.0`) package dependency.

## v1.7.1

- Aligned `Glacier.Gpu` (`1.3.0`), `Glacier.Inference` (`1.11.0`), and `Glacier.Tensor` (`1.1.4`) package dependencies.

## v1.7.0

- **Direct Preference Optimization (`DpoTrainer` / `DpoLoss` / `DpoDataset`):** Added DPO and conservative cDPO preference training in `Glacier.Tune.Trainer` with JSONL loading, `'DPRF'` reference log-probability caching, `AdamW` gradient clipping, and Native AOT `DpoJsonContext`.

## v1.1.0

- **Sleep Consolidation & MoE Parameter Expansion:** Added `PreallocatedMoeExpansionBank`, SIMD `DreamQualityFilter` (AVX2/AVX-512 cosine similarity + Levenshtein), `DistillationLoss`, and `SleepConsolidationTrainer` for offline Generalized Knowledge Distillation and volatile buffer pruning.
- **Ecosystem Dependencies:** Updated `Glacier.Inference` and `Glacier.Tensor` references.

## v1.0.7

- **Frozen Base-Weight Backpropagation (`tune_bwd.cubin` & `LoraKernels.AccumulateBaseBackward`):** Added transposed quantized and FP32 backward GEMM kernels (`Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`, `F32`) propagating input gradients across all 7 projections per block.
- **Arbitrary-`head_dim` CUDA Causal GQA Attention:** Added warp-aligned attention training forward and backward kernels supporting head dimensions `32`–`1024`.
- **Tiled Online Fused Cross-Entropy:** Upgraded `FusedCrossEntropyLoss` to 64-bit online Log-Sum-Exp accumulation over bounded tiles without logit truncation bias.
- **Prompt Header Masking, Gradient Accumulation & `TargetModules`:** Masked `<|im_start|>assistant\n` role headers in `ChatMlDataset`, added microbatch gradient averaging and `SaveSteps` checkpoints in `LoraTrainer`, and added deterministic per-projection seeds.
- **Native AOT & GGUF Merger Hardening:** Enabled `<IsAotCompatible>true</IsAotCompatible>`, added `TargetQuantization.F32`, `GgufLoraModel.ForwardLogits`, and overwrite guards in `GgufMerger`.

## v1.0.6

- **Pluggable Diagnostics (`GlacierDiagnostics`):** Replaced direct console output with `IGlacierLogger` (`ConsoleGlacierLogger`, `DelegateGlacierLogger`, `NullGlacierLogger`).
- **`GpuLoraEngine` Split & Benchmark Suite:** Split `GpuLoraEngine` into partial files and added `Glacier.Tune.Benchmarks`.

## v1.0.5

- **`AutogradScratchWorkspace` & 2D Tiled Softmax:** Added pre-allocated scratch buffers and O(1) extra-memory online softmax across forward passes.
