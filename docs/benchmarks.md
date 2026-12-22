# Glacier.Tune Benchmarks

All numbers below come from physical hardware runs using `Glacier.Tune.Benchmarks` or recorded GPU telemetry.

## Test Environments

- **Windows 11 Laptop:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, AVX-512), NVIDIA GeForce RTX 4060 Laptop GPU (`8 GB GDDR6`, `sm_89`), AMD Radeon 890M (`gfx1150`), `.NET 10.0.16` (`.NET SDK 11.0.101`, Release x64).
- **Linux EVO-X1 (Fedora 45):** AMD Ryzen AI 9 HX 370, AMD Radeon 890M (`gfx1150`, `64 GiB UMA`), ROCm `7.2.53211`, `.NET SDK 10.0.115` (Release x64).
- **Apple Silicon M6 Mac Mini (`macOS 27.3.0`):** Apple M6 (12 cores: 2 Super + 4 Performance + 6 Efficiency, `AdvSimd.Arm64`), 12-core Apple M6 GPU (`MTLGPUFamilyApple11`, `SupportsMetal4=True`), `32 GiB` Unified Memory (`MTLResourceStorageModeShared`), `.NET 10.0.16` (Release Arm64).

## Reproduce Locally

```bash
# Run fast console microbenchmarks and dual-GPU training step benchmarks
dotnet run --project benchmarks/Glacier.Tune.Benchmarks/Glacier.Tune.Benchmarks.csproj -c Release

# Run the BenchmarkDotNet suite
dotnet run --project benchmarks/Glacier.Tune.Benchmarks/Glacier.Tune.Benchmarks.csproj -c Release -- --bdn
```

---

## 1. End-to-End LoRA Training Step Benchmarks (`GpuTrainingBenchmarks`)

Measured over 10 steady-state steps (`ForwardLossAndBackward` + `StatefulAdamW.Step` + `ZeroGrad`) on a 4-layer `Q4_K` Qwen2 model (`D=512, FFN=1024, Hq=8, Hkv=4, V=4096, Rank=16`). All backends converged on the same `Loss=8.3178`.

| Hardware & Backend | Target / Warp | `T=128` Step (ms) | `T=128` Tok/s | `T=256` Step (ms) | `T=256` Tok/s |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Windows CPU SIMD** (`Ryzen AI 9 HX 370`) | `AVX-512` | `66.53 ms` | `1,924` | `89.39 ms` | `2,864` |
| **Windows RTX 4060 CUDA** (`nvcuda.dll`) | `sm_89`, `warp=32` | **27.83 ms** | **4,599** | **50.18 ms** | **5,102** |
| **Windows Radeon 890M HIP** (`amdhip64.dll`) | `gfx1150`, `warp=32` | `42.89 ms` | `2,984` | `80.93 ms` | `3,163` |
| **Fedora 45 CPU SIMD** (`EVO-X1`) | `AVX-512` | `85.48 ms` | `1,497` | `80.06 ms` | `3,198` |
| **Fedora 45 Radeon 890M HIP** (`libamdhip64.so.7`) | `gfx1150`, `warp=32` | **32.47 ms** | **3,943** | **72.43 ms** | **3,534** |

---

## 2. Numerical Parity Verification (Radeon 890M HIP vs CPU & RTX 4060 CUDA)

Measured via `GradientAndGpuParityTests` on Windows 11 (`RTX 4060 CUDA` vs `Radeon 890M HIP` vs CPU reference):

| Comparison & Scope | Loss Diff | Max Rel Err | Min Cosine Sim |
| :--- | ---: | ---: | ---: |
| **HIP vs CUDA** (`F32`, `64/128/64`, fwd+bwd grads) | `2.384E-07` | `2.527E-04` | `1.000000` |
| **HIP vs CUDA** (`Q8_0`, `64/128/64`, checkpointed grads) | `4.768E-07` | `2.794E-04` | `1.000000` |
| **HIP vs CUDA** (`Q4_0`, `64/128/4608`, multi-tile CE grads) | `0.000E+00` | `6.031E-05` | `1.000000` |
| **HIP vs CUDA** (`Q4_K`, `256/512/64`, checkpointed grads) | `0.000E+00` | `4.045E-06` | `1.000000` |
| **HIP vs CPU** (`RMSNorm` Fwd / Bwd) | — | `3.092E-08` / `5.121E-08` | `1.000000` |
| **HIP vs CPU** (`CrossEntropy` multi-tile `V=4608`) | `0.000E+00` | `5.797E-07` | `1.000000` |
| **HIP vs CPU** (`LoRA` Fwd / dX / gradA / gradB) | — | `2.147E-07` max | `1.000000` |
| **HIP vs CUDA** (`Q4_0` GEMM Fwd / Bwd) | — | `0.000E+00` / `0.000E+00` | `1.000000` |

---

## 3. Executed CPU Kernel Microbenchmarks (Release, `.NET 10.0.16`, Windows 11)

### LoRA Delta & Backward (`LoraKernels`, `InFeatures=3584, OutFeatures=3584`)

| Sequence Length | Rank | Forward (`ApplyLoraDelta`) | Backward (`Backward`) |
| :---: | :---: | ---: | ---: |
| `128` | `8` | `2.326 ms` | `7.377 ms` |
| `128` | `16` | `2.104 ms` | `6.888 ms` |
| `512` | `8` | `1.310 ms` | `7.802 ms` |
| `512` | `16` | `1.561 ms` | `5.450 ms` |

### Vocabulary Cross-Entropy, RoPE, SwiGLU, DPO & Dream Filter

| Kernel | Parameters | Forward / Call | Backward |
| :--- | :--- | ---: | ---: |
| `FusedCrossEntropyLoss` | `T=128, D=3584, V=1024` (`F32`) | **12.702 ms** | *(included)* |
| `FusedCrossEntropyLoss` | `T=128, D=3584, V=4096` (`F32`) | **92.672 ms** | *(included)* |
| `FusedCrossEntropyLoss` | `T=128, D=3584, V=32000` (`F32`) | **733.720 ms** | *(included)* |
| `RoPEKernel` | `T=128, Hq=28, Hkv=4, D=128` | **90.6 us** | **95.0 us** |
| `RoPEKernel` | `T=512, Hq=28, Hkv=4, D=128` | **429.8 us** | **414.6 us** |
| `SwiGluKernel` | `T=128, Dffn=18944` (`2.42M` elem) | **0.472 ms** | **1.020 ms** |
| `SwiGluKernel` | `T=512, Dffn=18944` (`9.70M` elem) | **2.694 ms** | **5.057 ms** |
| `DpoLoss.Compute` | `1,000,000` iterations | **30.16 ns / call** | — |
| `DreamQualityFilter.CosineSimilarity` | `D=1024`, `200,000` iterations | **64.51 ns / call** | — |
| `DreamQualityFilter.ComputeScore` | `D=1024` + 64-char Levenshtein (`20,000` iters) | **0.274 us / call** | — |

---

## 4. Apple Silicon M6 Metal 4 Training Kernels (`MetalLoraKernels`, `v1.10.0`)

Measured on Apple M6 Mac Mini (`MTLGPUFamilyApple11`, `32 GiB` Unified Memory, `macOS 27.3.0`, `.NET 10.0.16` Release Arm64) over zero-copy `MTLResourceStorageModeShared` buffers:

| Kernel | Shape | Warmup / Iters | Median | Mean | p95 | Primary | Secondary |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `gemm_f32_batch` | `B=8, K=1024, M=1024` | 5 / 30 | `0.1391 ms` | `0.1446 ms` | `0.2314 ms` | **`120.66 GFLOPS`** | `139.05 us` |
| `gemm_q4_k_bwd` | `B=8, K=1024, M=1024` | 5 / 30 | `0.2792 ms` | `0.3024 ms` | `0.4864 ms` | **`60.09 GFLOPS`** | `279.20 us` |
| `gemm_q8_0_bwd` | `B=8, K=1024, M=1024` | 5 / 30 | `0.2838 ms` | `0.2847 ms` | `0.3228 ms` | **`59.13 GFLOPS`** | `283.75 us` |
| `rmsnorm_bwd` | `B=8, D=2048` | 5 / 40 | `0.1101 ms` | `0.1222 ms` | `0.1592 ms` | **`1.859 GB/s`** | `110.15 us` |
| `lora_proj_lr` | `B=8, D=2048, R=16` | 5 / 40 | `0.1002 ms` | `0.1053 ms` | `0.1279 ms` | **`5.235 GFLOPS`** | `100.15 us` |
| `ce_tile_stats` | `B=8, V=2048` | 5 / 40 | `0.1080 ms` | `0.1144 ms` | `0.1517 ms` | **`0.607 GB/s`** | `107.95 us` |

---

## 5. Historical Physical 7B LoRA Run (Pre-v1.0.7 Telemetry)

Recorded on physical NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) + AMD Ryzen AI 9 HX 370 using `Glacier.Tune.Demo` with `Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf` (`4.36 GB` GGUF, `40,370,176` trainable LoRA parameters at `r=16, alpha=32`, max seq length `512`) over a 10-step run before v1.0.7 added full frozen base-weight transpose-GEMM backpropagation (`dX += dY * W_base`):

| Metric | Measured Value |
| :--- | :--- |
| Cold GGUF memory-map load | `< 350 ms` |
| VRAM base weight upload | `4.42 s` (`4,421 ms` for `4.36 GB`) |
| 10-step run duration | `70.4 s` total (`6,960.9 ms` avg step, `46.0 tok/s`) |
| Step-1 loss (across 8 kernel stages) | `21.8704` |
| Standalone GGUF adapter merge | `6.82 s` |

*Note: Only 10-step hardware telemetry was recorded; full multi-hundred-step convergence epochs were not executed.*
