![Glacier.Tune Banner](assets/banner.jpg)

# Glacier.Tune

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Tune.svg)](https://www.nuget.org/packages/Glacier.Tune/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Tune` (`v1.10.0`) is a LoRA fine-tuning, Direct Preference Optimization (DPO), and GGUF model-merging library written in pure C# for `.NET 10+`.

It memory-maps quantized GGUF base models (`Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`, `F32`) directly onto CPU SIMD, NVIDIA CUDA VRAM, AMD ROCm/HIP memory, or Apple Silicon Metal 4 (`Apple11` Unified Memory) without Python or PyTorch, trains low-rank adapters for standard transformer and hybrid Gated DeltaNet models with checkpointed reverse-mode backpropagation, and merges trained `.bin` adapters straight back into standalone GGUF checkpoints.

![Glacier.Tune Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Tune
```

```csharp
using Glacier.Tune.Config;
using Glacier.Tune.Data;
using Glacier.Tune.Export;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;

using var model = GgufLoraModel.Load(
    "models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
    new LoraConfig
    {
        Rank = 16,
        Alpha = 32f,
        TargetModules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    },
    device: "auto");

var dataset = ChatMlDataset.FromFile("train.jsonl", model.Tokenizer, maxSeqLength: 512);
using var trainer = new LoraTrainer(model, new TrainingArguments
{
    Device = "auto",
    LearningRate = 2e-4f,
    Epochs = 1,
    GradientAccumulationSteps = 8,
    CheckpointActivations = true,
    OutputDir = "./fine_tuned_lora"
});
trainer.Train(dataset);

GgufMerger.Merge("models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf", "./fine_tuned_lora/adapter_model.bin", "./tuned-q8_0.gguf",
    new GgufMerger.MergeOptions { TargetQuantization = TargetQuantization.Q8_0 });
```

## Highlights

Measured on Windows 11 (Ryzen AI 9 HX 370, RTX 4060 Laptop `sm_89`, Radeon 890M `gfx1150`), Fedora 45 ROCm 7.2 (EVO-X1 Radeon 890M `gfx1150`), and macOS 27.3 (Apple M6 Metal 4 `Apple11`, `32 GiB` UMA):

| Workload / Capability | Scope / Backend | Measured Result | Key Types |
| :--- | :--- | ---: | :--- |
| **`GpuTrainingBenchmarks` (`4L, D=512, Q4_K, R=16`)** | Windows RTX 4060 CUDA (`sm_89`, `T=128`) | **27.83 ms / step** (`4,599 tok/s`) | `GgufLoraModel`, `LoraTrainer` |
| **`GpuTrainingBenchmarks` (`4L, D=512, Q4_K, R=16`)** | Fedora 45 / Win11 Radeon 890M HIP (`gfx1150`) | **32.47 ms** (`3,943 tok/s`) / **42.89 ms** | `LoraTrainer`, `GdnBlock` |
| **`GpuTrainingBenchmarks` (`4L, D=512, Q4_K, R=16`)** | Windows CPU SIMD (`AVX-512`/`AVX2`) | **66.53 ms / step** (`1,924 tok/s`) | `LoraKernels`, `RoPEKernel`, `SwiGluKernel` |
| **Apple M6 Metal 4 Batch & Quantized Bwd** | `gemm_f32_batch` / `gemm_q4_k_bwd` / `gemm_q8_0_bwd` (`B=8, 1024x1024`) | **120.66** / **60.09** / **59.13 GFLOPS** | `MetalLoraKernels`, `GpuLoraEngine` |
| **Apple M6 Metal 4 LoRA, RMSNorm & CE** | `lora_proj_lr` (`R=16`) / `rmsnorm_bwd` / `ce_tile_stats` (`B=8, 2048`) | **5.235 GFLOPS** / **1.859 GB/s** / **0.607 GB/s** | `MetalLoraKernels` (`Apple11` UMA) |
| **DPO Alignment & Evaluation** | `DpoLoss.Compute` / `DreamQualityFilter` | **30.16 ns** / **0.274 us** per call | `DpoTrainer`, `DpoDataset`, `PostTuneEvaluator` |
| **Sleep Consolidation & GGUF Merge** | Pre-allocated MoE bank + `GgufMerger` | Exports `Q4_K`/`Q6_K`/`Q8_0`/`F16`/`BF16`/`F32` | `SleepConsolidationTrainer`, `GgufMerger` |

Embeds multi-arch `tune_bwd.cubin` (`sm_75`–`sm_90`), `tune_bwd.hsaco` (Wave32 `gfx1150`/`gfx1100`/`gfx1200`, Wave64 `gfx90a`/`gfx942`), and 19 runtime-compiled Apple Metal 4 MSL training kernels (`MetalLoraKernels` over zero-copy `MTLResourceStorageModeShared`). See [docs/benchmarks.md](docs/benchmarks.md) for `T=128`/`T=256` sweeps, Apple M6 Metal 4 latencies, and 7B telemetry.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — install `Glacier.Tune`, run LoRA SFT, and merge into GGUF
- [User Manual](docs/manual.md) — dataset formatting, checkpoint resume, DPO alignment, sleep consolidation, and evaluation
- [Architecture](docs/architecture.md) — GGUF mmap loading, activation checkpointing, scratch workspaces, and backward kernels
- [Benchmarks](docs/benchmarks.md) — microbenchmark sweeps, cross-vendor parity, and 7B training metrics
- [Demo Sample](samples/Glacier.Tune.Demo/Program.cs) & [Changelog](CHANGELOG.md) — `--merge` / `--eval` CLI runner and release notes

## Part of the Glacier Ecosystem

`Glacier.Tune` fits directly into the local training and inference workflow across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Integration |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference)** | Shares `NativeGpuDriver` CUDA/HIP bindings and executes merged GGUF outputs |
| **[Glacier.Gpu](https://github.com/ian-cowley/Glacier.Gpu)** | Supplies `MetalDriver.NativeRuntime` (`IMetalRuntime`) backing `MetalLoraKernels` on Apple Silicon |
| **[Glacier.Quant](https://github.com/ian-cowley/Glacier.Quant)** | Supplies quantization formats, Hadamard rotations, and GGUF/Safetensors writers |
| **[Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor)** | General-purpose strided tensors, autograd tape, and neural layers |
| **[Glacier.Data](https://github.com/ian-cowley/Glacier.Data)** | Native AOT data pipelines, Keras-style training loops, and telemetry bridges |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
