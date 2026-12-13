# Getting Started with Glacier.Tune

This guide walks through installing `Glacier.Tune`, loading a quantized GGUF base model with LoRA adapters, running a fine-tuning pass, and merging the trained adapter back into a standalone GGUF checkpoint.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) or newer
- A local `.gguf` base model and a ChatML-formatted `.jsonl` dataset (`messages` array per line)
- Optional NVIDIA CUDA or AMD ROCm/HIP driver (`device: "auto"` selects CUDA, then HIP, then CPU SIMD)

## Step 1: Add the Package

```bash
dotnet new console -n TuneQuickStart
cd TuneQuickStart
dotnet add package Glacier.Tune
```

## Step 2: Fine-Tune & Merge a LoRA Adapter

Replace `Program.cs` with the following snippet:

```csharp
using Glacier.Tune.Config;
using Glacier.Tune.Data;
using Glacier.Tune.Export;
using Glacier.Tune.Model;
using Glacier.Tune.Trainer;

// 1. Memory-map a quantized base GGUF with LoRA adapters
using var model = GgufLoraModel.Load(
    "models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
    new LoraConfig
    {
        Rank = 16,
        Alpha = 32f,
        TargetModules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    },
    device: "auto");

// 2. Load ChatML training pairs with prompt token masking (-100)
var dataset = ChatMlDataset.FromFile("train.jsonl", model.Tokenizer, maxSeqLength: 512);

// 3. Train with activation checkpointing and gradient accumulation
var args = new TrainingArguments
{
    Device = "auto",
    LearningRate = 2e-4f,
    Epochs = 1,
    GradientAccumulationSteps = 8,
    CheckpointActivations = true,
    OutputDir = "./fine_tuned_lora"
};

using var trainer = new LoraTrainer(model, args);
trainer.Train(dataset);

// 4. Fuse the trained adapter directly into a standalone GGUF file
GgufMerger.Merge(
    "models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
    "./fine_tuned_lora/adapter_model.bin",
    "./qwen2.5-coder-7b-tuned-q8_0.gguf",
    new GgufMerger.MergeOptions { TargetQuantization = TargetQuantization.Q8_0 });
```

## Step 3: Run the Sample Merger & Test Suite

From a clone of `Glacier.Tune`, run the bundled demo CLI or verify the Release test suite:

```bash
dotnet run -c Release --project samples/Glacier.Tune.Demo -- --merge base.gguf adapter_model.bin merged.gguf
dotnet test Glacier.Tune.slnx -c Release
```

## Next Steps

- Read the [User Manual](../manual.md) for checkpoint resume, `DpoTrainer` alignment, `SleepConsolidationTrainer`, and `PostTuneEvaluator`.
- Review [Architecture](../architecture.md) for memory-mapped base weights, activation checkpointing, and CUDA/HIP backward kernels.
- Check [Benchmarks](../benchmarks.md) for Windows CUDA, Windows/Fedora HIP, and CPU SIMD training step speeds.
