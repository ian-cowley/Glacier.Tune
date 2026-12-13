// Glacier.Tune Dual-Backend NVIDIA CUDA / AMD ROCm HIP Compatibility Header
// Maps CUDA warp-level intrinsics and FP16 headers cleanly to AMD HIP (Wave32 & Wave64)
// without altering NVIDIA CUDA compilation or runtime behavior.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

// Wavefront width resolved at compile-time per offload target:
// 32 on RDNA (gfx1100, gfx1150, gfx1200) and 64 on CDNA (gfx90a, gfx942).
#if defined(__AMDGCN_WAVEFRONT_SIZE__)
#define GLACIER_WARP_SIZE __AMDGCN_WAVEFRONT_SIZE__
#elif defined(__gfx9__) || defined(__gfx90a__) || defined(__gfx942__)
#define GLACIER_WARP_SIZE 64
#else
#define GLACIER_WARP_SIZE ((int)warpSize)
#endif

#ifndef __GLACIER_TUNE_HIP_SHFL_COMPAT__
#define __GLACIER_TUNE_HIP_SHFL_COMPAT__
#define __shfl_down_sync(mask, val, delta) __shfl_down((val), (delta))
#define __shfl_xor_sync(mask, val, laneMask) __shfl_xor((val), (laneMask))
#define __shfl_sync(mask, val, srcLane) __shfl((val), (srcLane))
#endif

__device__ __forceinline__ float glacier_subwarp32_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down(val, offset, 32);
    }
    return val;
}

#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define GLACIER_WARP_SIZE 32

__device__ __forceinline__ float glacier_subwarp32_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset, 32);
    }
    return val;
}
#endif
