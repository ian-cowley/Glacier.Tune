// <copyright file="MetalLoraKernels.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Gpu;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Gpu.Drivers;
using Glacier.Inference.Gguf;

/// <summary>
/// Bare-metal Apple Silicon Metal 3/4 runtime-compiled MSL compute kernels for Glacier.Tune.
/// Uses <see cref="MetalDriver.NativeRuntime"/> (<see cref="IMetalRuntime"/>) from <c>Glacier.Gpu</c>
/// with zero-copy <c>MTLResourceStorageModeShared</c> buffers and byte-safe <c>uchar</c> decoding
/// for unaligned packed GGML quantization blocks (<c>Q4_0</c>, <c>Q8_0</c>, <c>Q4_K</c>, <c>Q6_K</c>).
/// </summary>
public sealed unsafe class MetalLoraKernels : IDisposable
{
    /// <summary>
    /// Exact names of all 19 MSL training/LoRA/backward/cross-entropy kernels ported from <c>tune_bwd.cu</c>.
    /// </summary>
    public static readonly string[] KernelNames =
    [
        "gemm_f32_batch",
        "gemm_q4_0_batch",
        "gemm_q4_k_bwd",
        "gemm_q6_k_bwd",
        "gemm_q8_0_bwd",
        "gemm_q4_0_bwd",
        "gemm_f32_bwd",
        "rmsnorm_bwd",
        "res_add_out",
        "scale_buf",
        "lora_proj_lr",
        "lora_add_b",
        "lora_bwd_db",
        "lora_bwd_dlr",
        "lora_bwd_da",
        "lora_bwd_dx",
        "ce_tile_stats",
        "ce_finalize_loss",
        "ce_write_grad"
    ];

    /// <summary>
    /// Complete MSL 3.1/4 shader library containing all 19 Glacier.Tune training kernels.
    /// Uses zero <c>double</c> types, byte-safe little-endian <c>uchar</c> loads for packed GGML blocks,
    /// 32-lane <c>simd_sum</c>/<c>simd_shuffle_down</c> reductions, and &lt; 1 KiB threadgroup memory per kernel.
    /// </summary>
    public const string MslSource = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        using namespace metal;

        constant int QK_K = 256;
        constant int QK8_0 = 32;
        constant int QK4_0 = 32;

        constant ulong BLOCK_Q4_0_BYTES = 18ul;
        constant ulong BLOCK_Q8_0_BYTES = 34ul;
        constant ulong BLOCK_Q4_K_BYTES = 144ul;
        constant ulong BLOCK_Q6_K_BYTES = 210ul;

        struct GemmBatchParams {
            int k_cols;
            int m_rows;
            int batch_size;
            int has_y;
            int has_bias;
            int has_residual;
        };

        struct GemmBwdParams {
            int k_cols;
            int m_rows;
            int batch_size;
        };

        struct RmsNormBwdParams {
            int seq_len;
            int dim;
            float eps;
        };

        struct ElemParams {
            int total_elements;
        };

        struct ScaleParams {
            float scale;
            int total_elements;
        };

        struct LoraParams {
            int seq_len;
            int feat;
            int rank;
            float scaling;
        };

        struct CeTileParams {
            int v_start;
            int v_count;
            int valid_count;
            float grad_scale;
        };

        struct CeFinalizeParams {
            int valid_count;
        };

        // Byte-safe little-endian FP16 decode for unaligned packed GGML structs.
        inline float read_f16_le(device const uchar* p) {
            ushort bits = (ushort)p[0] | ((ushort)p[1] << 8);
            return (float)as_type<half>(bits);
        }

        inline void get_scale_min_k4(int j, device const uchar* q, thread uchar* d, thread uchar* m) {
            if (j < 4) {
                *d = q[j] & 63;
                *m = q[j + 4] & 63;
            } else {
                *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
                *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
            }
        }

        inline float tg_reduce_sum(float val, threadgroup float* s_sg_sum, uint tid, uint tg_dim) {
            val = simd_sum(val);
            uint sg_id = tid >> 5;
            uint lane_id = tid & 31;
            uint num_sg = (tg_dim + 31) >> 5;
            if (lane_id == 0) {
                s_sg_sum[sg_id] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float total = 0.0f;
            for (uint w = 0; w < num_sg; w++) {
                total += s_sg_sum[w];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return total;
        }

        // Neumaier compensated float accumulation for high-precision cross-entropy sums without double.
        inline void neumaier_add(thread float& sum, thread float& comp, float x) {
            float t = sum + x;
            if (fabs(sum) >= fabs(x)) {
                comp += (sum - t) + x;
            } else {
                comp += (x - t) + sum;
            }
            sum = t;
        }

        inline float log1p_f32(float x) {
            if (fabs(x) < 1e-3f) {
                return x * (1.0f - x * (0.5f - x * (0.33333334f - x * 0.25f)));
            }
            return log(1.0f + x);
        }

        // =========================================================================
        // 1. Batched Forward GEMM for F32: Y[batch_size, m_rows] = X[batch_size, k_cols] * W^T
        // =========================================================================
        kernel void gemm_f32_batch(
            device float* Y [[buffer(0)]],
            device const float* X [[buffer(1)]],
            device const float* W [[buffer(2)]],
            device const float* bias [[buffer(3)]],
            device float* residual [[buffer(4)]],
            constant GemmBatchParams& p [[buffer(5)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]]
        ) {
            int subwarp_id = (int)(lid.x >> 5);
            int lane_id = (int)(lid.x & 31);
            int row = (int)gid.x * 4 + subwarp_id;
            int t_base = (int)gid.y * 8;

            if (row >= p.m_rows || t_base >= p.batch_size) return;

            device const float* row_w = W + (ulong)row * (ulong)p.k_cols;
            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            if ((p.k_cols & 3) == 0) {
                int k4 = p.k_cols >> 2;
                device const float4* w4 = (device const float4*)row_w;

                for (int c4 = lane_id; c4 < k4; c4 += 32) {
                    float4 w = w4[c4];
                    for (int i = 0; i < 8; i++) {
                        int t = t_base + i;
                        if (t < p.batch_size) {
                            device const float4* x4 = (device const float4*)(X + (ulong)t * (ulong)p.k_cols);
                            acc[i] += dot(w, x4[c4]);
                        }
                    }
                }
            } else {
                for (int c = lane_id; c < p.k_cols; c += 32) {
                    float w = row_w[c];
                    for (int i = 0; i < 8; i++) {
                        int t = t_base + i;
                        if (t < p.batch_size) {
                            acc[i] = fma(w, X[(ulong)t * (ulong)p.k_cols + (ulong)c], acc[i]);
                        }
                    }
                }
            }

            for (int i = 0; i < 8; i++) {
                int t = t_base + i;
                if (t < p.batch_size) {
                    float sum = simd_sum(acc[i]);
                    if (lane_id == 0) {
                        if (p.has_bias != 0) sum += bias[row];
                        ulong out_idx = (ulong)t * (ulong)p.m_rows + (ulong)row;
                        if (p.has_residual != 0) residual[out_idx] += sum;
                        if (p.has_y != 0) Y[out_idx] = sum;
                    }
                }
            }
        }

        // =========================================================================
        // 2. Batched Forward GEMM for Q4_0: Y[batch_size, m_rows] = X[batch_size, k_cols] * W^T
        // =========================================================================
        kernel void gemm_q4_0_batch(
            device float* Y [[buffer(0)]],
            device const float* X [[buffer(1)]],
            device const uchar* W [[buffer(2)]],
            device const float* bias [[buffer(3)]],
            device float* residual [[buffer(4)]],
            constant GemmBatchParams& p [[buffer(5)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]]
        ) {
            int subwarp_id = (int)(lid.x >> 5);
            int lane_id = (int)(lid.x & 31);
            int row = (int)gid.x * 4 + subwarp_id;
            int t_base = (int)gid.y * 8;

            if (row >= p.m_rows || t_base >= p.batch_size) return;

            int nb = p.k_cols / QK4_0;
            ulong row_base = (ulong)row * (ulong)nb;
            int qs_idx = lane_id & 15;
            int shift = (lane_id >> 4) << 2;

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int b = 0; b < nb; b++) {
                ulong blk_off = (row_base + (ulong)b) * BLOCK_Q4_0_BYTES;
                float d = read_f16_le(W + blk_off);
                int q = ((int)(W[blk_off + 2ul + (ulong)qs_idx] >> shift) & 0x0F) - 8;
                float w = d * (float)q;
                int col = b * QK4_0 + lane_id;

                for (int i = 0; i < 8; i++) {
                    int t = t_base + i;
                    if (t < p.batch_size) {
                        acc[i] = fma(w, X[(ulong)t * (ulong)p.k_cols + (ulong)col], acc[i]);
                    }
                }
            }

            for (int i = 0; i < 8; i++) {
                int t = t_base + i;
                if (t < p.batch_size) {
                    float sum = simd_sum(acc[i]);
                    if (lane_id == 0) {
                        if (p.has_bias != 0) sum += bias[row];
                        ulong out_idx = (ulong)t * (ulong)p.m_rows + (ulong)row;
                        if (p.has_residual != 0) residual[out_idx] += sum;
                        if (p.has_y != 0) Y[out_idx] = sum;
                    }
                }
            }
        }

        // =========================================================================
        // 3. Batched Backward Transpose-GEMM for Q4_K: dX += dY * W
        // =========================================================================
        kernel void gemm_q4_k_bwd(
            device float* dX [[buffer(0)]],
            device const float* dY [[buffer(1)]],
            device const uchar* W [[buffer(2)]],
            constant GemmBwdParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]]
        ) {
            int sb = (int)gid.x;
            int c_local = (int)lid.x; // 0..255
            int col = sb * QK_K + c_local;
            int t_base = (int)gid.y * 8;

            if (t_base >= p.batch_size || p.k_cols <= 0) return;

            int nb = p.k_cols / QK_K;
            bool col_valid = (col < p.k_cols && sb < nb);
            int ib = c_local >> 5;
            int qs_idx = ((ib >> 1) << 5) + (c_local & 31);
            int shift = (ib & 1) << 2;

            threadgroup float s_dy[8][16];
            threadgroup float2 s_dm[16][8];

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int r_base = 0; r_base < p.m_rows; r_base += 16) {
                int r_count = min(16, p.m_rows - r_base);

                if (c_local < 128) {
                    int ti = c_local >> 4;
                    int ri = c_local & 15;
                    int t = t_base + ti;
                    int r = r_base + ri;
                    s_dy[ti][ri] = (t < p.batch_size && r < p.m_rows)
                        ? dY[(ulong)t * (ulong)p.m_rows + (ulong)r]
                        : 0.0f;
                } else if (sb < nb) {
                    // Threads 128..255 decode 16*8 sub-block (d_sub, m_sub) pairs once per super-block row!
                    int idx = c_local - 128;
                    int ri = idx >> 3;
                    int sub = idx & 7;
                    if (ri < r_count) {
                        ulong blk_off = ((ulong)(r_base + ri) * (ulong)nb + (ulong)sb) * BLOCK_Q4_K_BYTES;
                        uchar sc, m;
                        get_scale_min_k4(sub, W + blk_off + 4ul, &sc, &m);
                        s_dm[ri][sub] = float2(
                            read_f16_le(W + blk_off) * (float)sc,
                            read_f16_le(W + blk_off + 2ul) * (float)m);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (col_valid) {
                    for (int ri = 0; ri < r_count; ri++) {
                        ulong blk_off = ((ulong)(r_base + ri) * (ulong)nb + (ulong)sb) * BLOCK_Q4_K_BYTES;
                        float2 dm = s_dm[ri][ib];
                        uchar qnib = (W[blk_off + 16ul + (ulong)qs_idx] >> shift) & 0x0F;
                        float w = fma(dm.x, (float)qnib, -dm.y);

                        for (int ti = 0; ti < 8; ti++) {
                            acc[ti] = fma(s_dy[ti][ri], w, acc[ti]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (col_valid) {
                for (int ti = 0; ti < 8; ti++) {
                    int t = t_base + ti;
                    if (t < p.batch_size) {
                        dX[(ulong)t * (ulong)p.k_cols + (ulong)col] += acc[ti];
                    }
                }
            }
        }

        // =========================================================================
        // 4. Batched Backward Transpose-GEMM for Q6_K: dX += dY * W
        // =========================================================================
        kernel void gemm_q6_k_bwd(
            device float* dX [[buffer(0)]],
            device const float* dY [[buffer(1)]],
            device const uchar* W [[buffer(2)]],
            constant GemmBwdParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]]
        ) {
            int sb = (int)gid.x;
            int c_local = (int)lid.x; // 0..255
            int col = sb * QK_K + c_local;
            int t_base = (int)gid.y * 8;

            if (t_base >= p.batch_size || p.k_cols <= 0) return;

            int nb = p.k_cols / QK_K;
            bool col_valid = (col < p.k_cols && sb < nb);
            int step = c_local >> 7;
            int rem = c_local & 127;
            int quad = rem >> 5;
            int lane = rem & 31;
            int is_idx = lane >> 4;

            int qh_idx = step * 32 + lane;
            int ql_idx = step * 64 + (quad & 1) * 32 + lane;
            int ql_shift = (quad >= 2) ? 4 : 0;
            int qh_shift = quad * 2;
            int sc_idx = step * 8 + is_idx + quad * 2;

            threadgroup float s_dy[8][16];

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int r_base = 0; r_base < p.m_rows; r_base += 16) {
                int r_count = min(16, p.m_rows - r_base);

                if (c_local < 128) {
                    int ti = c_local >> 4;
                    int ri = c_local & 15;
                    int t = t_base + ti;
                    int r = r_base + ri;
                    s_dy[ti][ri] = (t < p.batch_size && r < p.m_rows)
                        ? dY[(ulong)t * (ulong)p.m_rows + (ulong)r]
                        : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (col_valid) {
                    for (int ri = 0; ri < r_count; ri++) {
                        ulong blk_off = ((ulong)(r_base + ri) * (ulong)nb + (ulong)sb) * BLOCK_Q6_K_BYTES;
                        uchar ql_nib = (W[blk_off + (ulong)ql_idx] >> ql_shift) & 0x0F;
                        uchar qh_bits = (W[blk_off + 128ul + (ulong)qh_idx] >> qh_shift) & 0x03;
                        int q = (int)(ql_nib | (qh_bits << 4)) - 32;
                        float sc = (float)(char)W[blk_off + 192ul + (ulong)sc_idx];
                        float w = read_f16_le(W + blk_off + 208ul) * sc * (float)q;

                        for (int ti = 0; ti < 8; ti++) {
                            acc[ti] = fma(s_dy[ti][ri], w, acc[ti]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (col_valid) {
                for (int ti = 0; ti < 8; ti++) {
                    int t = t_base + ti;
                    if (t < p.batch_size) {
                        dX[(ulong)t * (ulong)p.k_cols + (ulong)col] += acc[ti];
                    }
                }
            }
        }

        // =========================================================================
        // 5. Batched Backward Transpose-GEMM for Q8_0: dX += dY * W
        // =========================================================================
        kernel void gemm_q8_0_bwd(
            device float* dX [[buffer(0)]],
            device const float* dY [[buffer(1)]],
            device const uchar* W [[buffer(2)]],
            constant GemmBwdParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]]
        ) {
            int tid = (int)lid.x; // 0..127
            int col = (int)gid.x * 128 + tid;
            int t_base = (int)gid.y * 8;

            if (t_base >= p.batch_size || p.k_cols <= 0) return;

            int nb = p.k_cols / QK8_0;
            int b = col >> 5;
            int elem = col & 31;
            bool col_valid = (col < p.k_cols && b < nb);

            threadgroup float s_dy[8][16];

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int r_base = 0; r_base < p.m_rows; r_base += 16) {
                int r_count = min(16, p.m_rows - r_base);

                int ti_load = tid >> 4;
                int ri_load = tid & 15;
                int t_load = t_base + ti_load;
                int r_load = r_base + ri_load;
                s_dy[ti_load][ri_load] = (t_load < p.batch_size && r_load < p.m_rows)
                    ? dY[(ulong)t_load * (ulong)p.m_rows + (ulong)r_load]
                    : 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (col_valid) {
                    for (int ri = 0; ri < r_count; ri++) {
                        ulong blk_off = ((ulong)(r_base + ri) * (ulong)nb + (ulong)b) * BLOCK_Q8_0_BYTES;
                        float w = read_f16_le(W + blk_off) * (float)(char)W[blk_off + 2ul + (ulong)elem];
                        for (int ti = 0; ti < 8; ti++) {
                            acc[ti] = fma(s_dy[ti][ri], w, acc[ti]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (col_valid) {
                for (int ti = 0; ti < 8; ti++) {
                    int t = t_base + ti;
                    if (t < p.batch_size) {
                        dX[(ulong)t * (ulong)p.k_cols + (ulong)col] += acc[ti];
                    }
                }
            }
        }

        // =========================================================================
        // 6. Batched Backward Transpose-GEMM for Q4_0: dX += dY * W
        // =========================================================================
        kernel void gemm_q4_0_bwd(
            device float* dX [[buffer(0)]],
            device const float* dY [[buffer(1)]],
            device const uchar* W [[buffer(2)]],
            constant GemmBwdParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]]
        ) {
            int tid = (int)lid.x; // 0..127
            int col = (int)gid.x * 128 + tid;
            int t_base = (int)gid.y * 8;

            if (t_base >= p.batch_size || p.k_cols <= 0) return;

            int nb = p.k_cols / QK4_0;
            int b = col >> 5;
            int elem = col & 31;
            int qs_idx = elem & 15;
            int shift = (elem >> 4) << 2;
            bool col_valid = (col < p.k_cols && b < nb);

            threadgroup float s_dy[8][16];

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int r_base = 0; r_base < p.m_rows; r_base += 16) {
                int r_count = min(16, p.m_rows - r_base);

                int ti_load = tid >> 4;
                int ri_load = tid & 15;
                int t_load = t_base + ti_load;
                int r_load = r_base + ri_load;
                s_dy[ti_load][ri_load] = (t_load < p.batch_size && r_load < p.m_rows)
                    ? dY[(ulong)t_load * (ulong)p.m_rows + (ulong)r_load]
                    : 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (col_valid) {
                    for (int ri = 0; ri < r_count; ri++) {
                        ulong blk_off = ((ulong)(r_base + ri) * (ulong)nb + (ulong)b) * BLOCK_Q4_0_BYTES;
                        int q = ((int)(W[blk_off + 2ul + (ulong)qs_idx] >> shift) & 0x0F) - 8;
                        float w = read_f16_le(W + blk_off) * (float)q;
                        for (int ti = 0; ti < 8; ti++) {
                            acc[ti] = fma(s_dy[ti][ri], w, acc[ti]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (col_valid) {
                for (int ti = 0; ti < 8; ti++) {
                    int t = t_base + ti;
                    if (t < p.batch_size) {
                        dX[(ulong)t * (ulong)p.k_cols + (ulong)col] += acc[ti];
                    }
                }
            }
        }

        // =========================================================================
        // 7. Batched Backward Transpose-GEMM for F32: dX += dY * W
        // =========================================================================
        kernel void gemm_f32_bwd(
            device float* dX [[buffer(0)]],
            device const float* dY [[buffer(1)]],
            device const float* W [[buffer(2)]],
            constant GemmBwdParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]]
        ) {
            int tid = (int)lid.x; // 0..127
            int col = (int)gid.x * 128 + tid;
            int t_base = (int)gid.y * 8;

            if (t_base >= p.batch_size) return;

            threadgroup float s_dy[8][16];

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int r_base = 0; r_base < p.m_rows; r_base += 16) {
                int r_count = min(16, p.m_rows - r_base);

                int ti_load = tid >> 4;
                int ri_load = tid & 15;
                int t_load = t_base + ti_load;
                int r_load = r_base + ri_load;
                s_dy[ti_load][ri_load] = (t_load < p.batch_size && r_load < p.m_rows)
                    ? dY[(ulong)t_load * (ulong)p.m_rows + (ulong)r_load]
                    : 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (col < p.k_cols) {
                    for (int ri = 0; ri < r_count; ri++) {
                        float w = W[(ulong)(r_base + ri) * (ulong)p.k_cols + (ulong)col];
                        for (int ti = 0; ti < 8; ti++) {
                            acc[ti] = fma(s_dy[ti][ri], w, acc[ti]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (col < p.k_cols) {
                for (int ti = 0; ti < 8; ti++) {
                    int t = t_base + ti;
                    if (t < p.batch_size) {
                        dX[(ulong)t * (ulong)p.k_cols + (ulong)col] += acc[ti];
                    }
                }
            }
        }

        // =========================================================================
        // 8. Resident RMSNorm Backward
        // =========================================================================
        kernel void rmsnorm_bwd(
            device const float* d_out [[buffer(0)]],
            device const float* x [[buffer(1)]],
            device const float* w [[buffer(2)]],
            device float* d_x [[buffer(3)]],
            constant RmsNormBwdParams& p [[buffer(4)]],
            uint gid [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tg_dim [[threads_per_threadgroup]]
        ) {
            int t = (int)gid;
            if (t >= p.seq_len || p.dim <= 0) return;

            threadgroup float s_sg_sum[32];

            ulong row_off = (ulong)t * (ulong)p.dim;
            float local_sq = 0.0f;
            float local_dot = 0.0f;
            for (int i = (int)tid; i < p.dim; i += (int)tg_dim) {
                float xv = x[row_off + (ulong)i];
                float dy = d_out[row_off + (ulong)i] * w[i];
                local_sq = fma(xv, xv, local_sq);
                local_dot = fma(dy, xv, local_dot);
            }

            float sum_sq = tg_reduce_sum(local_sq, s_sg_sum, tid, tg_dim);
            float sum_dot = tg_reduce_sum(local_dot, s_sg_sum, tid, tg_dim);

            float inv_rms = rsqrt(sum_sq / (float)p.dim + p.eps);
            float scale2 = sum_dot * (inv_rms * inv_rms * inv_rms) / (float)p.dim;

            for (int i = (int)tid; i < p.dim; i += (int)tg_dim) {
                float dy = d_out[row_off + (ulong)i] * w[i];
                d_x[row_off + (ulong)i] = dy * inv_rms - x[row_off + (ulong)i] * scale2;
            }
        }

        // =========================================================================
        // 9. Vector Residual Add Out: dst[i] = a[i] + b[i]
        // =========================================================================
        kernel void res_add_out(
            device float* dst [[buffer(0)]],
            device const float* a [[buffer(1)]],
            device const float* b [[buffer(2)]],
            constant ElemParams& p [[buffer(3)]],
            uint idx [[thread_position_in_grid]]
        ) {
            if ((int)idx < p.total_elements) {
                dst[idx] = a[idx] + b[idx];
            }
        }

        // =========================================================================
        // 10. Vector Scale In-Place: buf[i] *= scale
        // =========================================================================
        kernel void scale_buf(
            device float* buf [[buffer(0)]],
            constant ScaleParams& p [[buffer(1)]],
            uint idx [[thread_position_in_grid]]
        ) {
            if ((int)idx < p.total_elements) {
                buf[idx] *= p.scale;
            }
        }

        // =========================================================================
        // 11. LoRA Forward Low-Rank Projection: low_rank = X * A
        // =========================================================================
        kernel void lora_proj_lr(
            device const float* X [[buffer(0)]],
            device const float* A [[buffer(1)]],
            device float* low_rank [[buffer(2)]],
            constant LoraParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]],
            uint2 tg_dim [[threads_per_threadgroup]]
        ) {
            int r = (int)gid.x;
            int t = (int)gid.y;
            if (r >= p.rank || t >= p.seq_len) return;

            threadgroup float s_sg_sum[32];

            device const float* x_row = X + (ulong)t * (ulong)p.feat;
            float local_sum = 0.0f;
            for (int k = (int)lid.x; k < p.feat; k += (int)tg_dim.x) {
                local_sum = fma(x_row[k], A[(ulong)k * (ulong)p.rank + (ulong)r], local_sum);
            }
            float total = tg_reduce_sum(local_sum, s_sg_sum, lid.x, tg_dim.x);
            if (lid.x == 0) {
                low_rank[(ulong)t * (ulong)p.rank + (ulong)r] = total;
            }
        }

        // =========================================================================
        // 12. LoRA Forward Add B: Y += scaling * low_rank * B
        // =========================================================================
        kernel void lora_add_b(
            device float* Y [[buffer(0)]],
            device const float* low_rank [[buffer(1)]],
            device const float* B [[buffer(2)]],
            constant LoraParams& p [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            int row = (int)gid.x;
            int t = (int)gid.y;
            if (row >= p.feat || t >= p.seq_len) return;

            device const float* lr_row = low_rank + (ulong)t * (ulong)p.rank;
            float acc = 0.0f;
            for (int r = 0; r < p.rank; r++) {
                acc = fma(lr_row[r], B[(ulong)r * (ulong)p.feat + (ulong)row], acc);
            }
            Y[(ulong)t * (ulong)p.feat + (ulong)row] += p.scaling * acc;
        }

        // =========================================================================
        // 13. LoRA Backward dB: gradB += scaling * low_rank^T * dY
        // =========================================================================
        kernel void lora_bwd_db(
            device const float* low_rank [[buffer(0)]],
            device const float* dY [[buffer(1)]],
            device float* gradB [[buffer(2)]],
            constant LoraParams& p [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            int row = (int)gid.x;
            int r = (int)gid.y;
            if (row >= p.feat || r >= p.rank) return;

            float acc = 0.0f;
            for (int t = 0; t < p.seq_len; t++) {
                acc = fma(dY[(ulong)t * (ulong)p.feat + (ulong)row], low_rank[(ulong)t * (ulong)p.rank + (ulong)r], acc);
            }
            gradB[(ulong)r * (ulong)p.feat + (ulong)row] += p.scaling * acc;
        }

        // =========================================================================
        // 14. LoRA Backward dLR: dLR = scaling * dY * B^T
        // =========================================================================
        kernel void lora_bwd_dlr(
            device const float* dY [[buffer(0)]],
            device const float* B [[buffer(1)]],
            device float* dLR [[buffer(2)]],
            constant LoraParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]],
            uint2 tg_dim [[threads_per_threadgroup]]
        ) {
            int r = (int)gid.x;
            int t = (int)gid.y;
            if (r >= p.rank || t >= p.seq_len) return;

            threadgroup float s_sg_sum[32];

            device const float* dy_row = dY + (ulong)t * (ulong)p.feat;
            device const float* b_row = B + (ulong)r * (ulong)p.feat;
            float local_sum = 0.0f;
            for (int row = (int)lid.x; row < p.feat; row += (int)tg_dim.x) {
                local_sum = fma(dy_row[row], b_row[row], local_sum);
            }
            float total = tg_reduce_sum(local_sum, s_sg_sum, lid.x, tg_dim.x);
            if (lid.x == 0) {
                dLR[(ulong)t * (ulong)p.rank + (ulong)r] = p.scaling * total;
            }
        }

        // =========================================================================
        // 15. LoRA Backward dA: gradA += X^T * dLR
        // =========================================================================
        kernel void lora_bwd_da(
            device const float* X [[buffer(0)]],
            device const float* dLR [[buffer(1)]],
            device float* gradA [[buffer(2)]],
            constant LoraParams& p [[buffer(3)]],
            uint idx [[thread_position_in_grid]]
        ) {
            ulong total = (ulong)p.feat * (ulong)p.rank;
            if ((ulong)idx >= total) return;

            int k = (int)((ulong)idx / (ulong)p.rank);
            int r = (int)((ulong)idx - (ulong)k * (ulong)p.rank);

            float acc = 0.0f;
            for (int t = 0; t < p.seq_len; t++) {
                acc = fma(X[(ulong)t * (ulong)p.feat + (ulong)k], dLR[(ulong)t * (ulong)p.rank + (ulong)r], acc);
            }
            gradA[idx] += acc;
        }

        // =========================================================================
        // 16. LoRA Backward dX: dX += dLR * A^T
        // =========================================================================
        kernel void lora_bwd_dx(
            device const float* dLR [[buffer(0)]],
            device const float* A [[buffer(1)]],
            device float* dX [[buffer(2)]],
            constant LoraParams& p [[buffer(3)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            int k = (int)gid.x;
            int t = (int)gid.y;
            if (k >= p.feat || t >= p.seq_len) return;

            device const float* dlr_row = dLR + (ulong)t * (ulong)p.rank;
            device const float* a_row = A + (ulong)k * (ulong)p.rank;
            float acc = 0.0f;
            for (int r = 0; r < p.rank; r++) {
                acc = fma(dlr_row[r], a_row[r], acc);
            }
            dX[(ulong)t * (ulong)p.feat + (ulong)k] += acc;
        }

        // =========================================================================
        // 17. Tiled Softmax Cross-Entropy Stats (Barron log1p split-sum, FP32 + Neumaier)
        // =========================================================================
        kernel void ce_tile_stats(
            device const float* tile_logits [[buffer(0)]],
            device const int* target_ids [[buffer(1)]],
            device float* running_max [[buffer(2)]],
            device int* running_argmax [[buffer(3)]],
            device float* running_sum_other [[buffer(4)]],
            device float* target_logits [[buffer(5)]],
            constant CeTileParams& p [[buffer(6)]],
            uint gid [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tg_dim [[threads_per_threadgroup]]
        ) {
            int i = (int)gid;
            if (i >= p.valid_count) return;

            uint sg_id = tid >> 5;
            uint lane_id = tid & 31;
            uint num_sg = (tg_dim + 31) >> 5;

            threadgroup float s_sg_max[32];
            threadgroup int s_sg_idx[32];
            threadgroup float s_sg_sum[32];
            threadgroup float s_tile_max;
            threadgroup int s_tile_argmax;

            device const float* row = tile_logits + (ulong)i * (ulong)p.v_count;
            float local_max = -1e38f;
            int local_idx = -1;
            for (int j = (int)tid; j < p.v_count; j += (int)tg_dim) {
                float val = row[j];
                int g = p.v_start + j;
                if (val > local_max || (val == local_max && (local_idx < 0 || g < local_idx))) {
                    local_max = val;
                    local_idx = g;
                }
            }

            for (ushort offset = 16; offset > 0; offset >>= 1) {
                float o_val = simd_shuffle_down(local_max, offset);
                int o_idx = simd_shuffle_down(local_idx, offset);
                if (o_val > local_max || (o_val == local_max && o_idx >= 0 && (local_idx < 0 || o_idx < local_idx))) {
                    local_max = o_val;
                    local_idx = o_idx;
                }
            }

            if (lane_id == 0) {
                s_sg_max[sg_id] = local_max;
                s_sg_idx[sg_id] = local_idx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                float m = -1e38f;
                int idx = -1;
                for (uint w = 0; w < num_sg; w++) {
                    float wm = s_sg_max[w];
                    int wi = s_sg_idx[w];
                    if (wi >= 0 && (wm > m || (wm == m && (idx < 0 || wi < idx)))) {
                        m = wm;
                        idx = wi;
                    }
                }
                s_tile_max = m;
                s_tile_argmax = idx;

                int target = target_ids[i];
                if (p.v_start == 0) {
                    target_logits[i] = 0.0f;
                }
                if (target >= p.v_start && target < p.v_start + p.v_count) {
                    target_logits[i] = row[target - p.v_start];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tile_max = s_tile_max;
            int tile_argmax = s_tile_argmax;

            float local_sum = 0.0f;
            float local_comp = 0.0f;
            for (int j = (int)tid; j < p.v_count; j += (int)tg_dim) {
                int g = p.v_start + j;
                if (g != tile_argmax) {
                    neumaier_add(local_sum, local_comp, exp(row[j] - tile_max));
                }
            }
            float sg_total = simd_sum(local_sum + local_comp);
            if (lane_id == 0) {
                s_sg_sum[sg_id] = sg_total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                float tile_sum_other = 0.0f;
                float tile_comp = 0.0f;
                for (uint w = 0; w < num_sg; w++) {
                    neumaier_add(tile_sum_other, tile_comp, s_sg_sum[w]);
                }
                tile_sum_other += tile_comp;

                if (p.v_start == 0) {
                    running_max[i] = tile_max;
                    running_argmax[i] = tile_argmax;
                    running_sum_other[i] = tile_sum_other;
                } else {
                    float prev_max = running_max[i];
                    float prev_sum = running_sum_other[i];
                    if (tile_max > prev_max) {
                        running_sum_other[i] = tile_sum_other + exp(prev_max - tile_max) * (1.0f + prev_sum);
                        running_max[i] = tile_max;
                        running_argmax[i] = tile_argmax;
                    } else {
                        running_sum_other[i] = prev_sum + exp(tile_max - prev_max) * (1.0f + tile_sum_other);
                    }
                }
            }
        }

        // =========================================================================
        // 18. Tiled Softmax Cross-Entropy Finalize Loss (Barron log1p)
        // =========================================================================
        kernel void ce_finalize_loss(
            device const float* running_max [[buffer(0)]],
            device const float* running_sum_other [[buffer(1)]],
            device const float* target_logits [[buffer(2)]],
            device float* inv_denom_out [[buffer(3)]],
            device float* loss_out [[buffer(4)]],
            constant CeFinalizeParams& p [[buffer(5)]],
            uint idx [[thread_position_in_grid]]
        ) {
            int i = (int)idx;
            if (i >= p.valid_count) return;

            float m = running_max[i];
            float s = running_sum_other[i];
            float log_sum_exp = m + log1p_f32(s);
            loss_out[i] = log_sum_exp - target_logits[i];
            inv_denom_out[i] = 1.0f / (1.0f + s);
        }

        // =========================================================================
        // 19. Tiled Softmax Cross-Entropy Write Gradients (in-place on tile_logits)
        // =========================================================================
        kernel void ce_write_grad(
            device float* tile_logits [[buffer(0)]],
            device const int* target_ids [[buffer(1)]],
            device const float* running_max [[buffer(2)]],
            device const int* running_argmax [[buffer(3)]],
            device const float* running_sum_other [[buffer(4)]],
            device const float* inv_denom_arr [[buffer(5)]],
            constant CeTileParams& p [[buffer(6)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            int j = (int)gid.x;
            int i = (int)gid.y;
            if (j >= p.v_count || i >= p.valid_count) return;

            ulong idx = (ulong)i * (ulong)p.v_count + (ulong)j;
            int g = p.v_start + j;
            int max_idx = running_argmax[i];
            int target = target_ids[i];
            float inv_denom = inv_denom_arr[i];

            float grad;
            if (g == max_idx) {
                if (g == target) {
                    grad = (-running_sum_other[i] * inv_denom) * p.grad_scale;
                } else {
                    grad = inv_denom * p.grad_scale;
                }
            } else {
                float prob = exp(tile_logits[idx] - running_max[i]) * inv_denom;
                grad = ((g == target) ? (prob - 1.0f) : prob) * p.grad_scale;
            }

            tile_logits[idx] = grad;
        }
        """;

    [StructLayout(LayoutKind.Sequential)]
    private struct GemmBatchParams
    {
        public int KCols;
        public int MRows;
        public int BatchSize;
        public int HasY;
        public int HasBias;
        public int HasResidual;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct GemmBwdParams
    {
        public int KCols;
        public int MRows;
        public int BatchSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RmsNormBwdParams
    {
        public int SeqLen;
        public int Dim;
        public float Eps;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ElemParams
    {
        public int TotalElements;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ScaleParams
    {
        public float Scale;
        public int TotalElements;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct LoraParams
    {
        public int SeqLen;
        public int Feat;
        public int Rank;
        public float Scaling;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct CeTileParams
    {
        public int VStart;
        public int VCount;
        public int ValidCount;
        public float GradScale;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct CeFinalizeParams
    {
        public int ValidCount;
    }

    private readonly IMetalRuntime _runtime = null!;
    private IntPtr _device;
    private IntPtr _commandQueue;
    private IntPtr _library;
    private IntPtr _dummyBuffer;
    private readonly Dictionary<string, IntPtr> _pipelines = new(StringComparer.Ordinal);
    private readonly Dictionary<string, IntPtr> _functions = new(StringComparer.Ordinal);
    private bool _disposed;

    /// <summary>Gets the Metal device name (e.g., <c>Apple M6</c>).</summary>
    public string DeviceName { get; private set; } = string.Empty;

    /// <summary>Gets the highest supported <see cref="MTLGPUFamily"/> on the active device.</summary>
    public MTLGPUFamily HighestSupportedFamily { get; private set; } = MTLGPUFamily.Unknown;

    /// <summary>Gets the reported SIMD group execution width (32 on Apple Silicon).</summary>
    public int SimdWidth { get; private set; } = 32;

    /// <summary>Gets the number of loaded compute pipelines (expected: 19).</summary>
    public int KernelCount => _pipelines.Count;

    /// <summary>Gets the names of all compiled compute pipelines.</summary>
    public IReadOnlyCollection<string> LoadedKernels => _pipelines.Keys;

    /// <summary>
    /// Gets whether the native Apple Metal runtime is available on this host.
    /// Always returns <see langword="false"/> on Windows and Linux without loading Apple dylibs.
    /// </summary>
    public static bool IsAvailable => OperatingSystem.IsMacOS() && IsAvailableMacOS();

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool IsAvailableMacOS() => MetalDriver.IsAvailable();

    /// <summary>
    /// Creates a new <see cref="MetalLoraKernels"/> instance and runtime-compiles all 19 MSL kernels.
    /// </summary>
    public MetalLoraKernels(int deviceOrdinal = 0)
    {
        if (!OperatingSystem.IsMacOS())
        {
            throw new PlatformNotSupportedException("MetalLoraKernels is only supported on macOS Apple Silicon hosts.");
        }

        _runtime = MetalDriver.NativeRuntime;
        InitializeMacOS(deviceOrdinal);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void InitializeMacOS(int deviceOrdinal)
    {
        try
        {
            _device = _runtime.CreateDevice(deviceOrdinal);
            var props = _runtime.GetDeviceProperties(_device);
            DeviceName = props.Name;
            HighestSupportedFamily = props.HighestSupportedFamily;

            _commandQueue = _runtime.CreateCommandQueue(_device);
            _dummyBuffer = _runtime.CreateSharedBuffer(_device, 16);

            _library = _runtime.CompileLibrary(_device, MslSource, out string? compileErr);
            if (_library == IntPtr.Zero)
            {
                throw new InvalidOperationException($"Failed to compile Glacier.Tune MSL library: {compileErr ?? "unknown error"}");
            }

            foreach (string name in KernelNames)
            {
                IntPtr fn = _runtime.GetFunction(_library, name);
                if (fn == IntPtr.Zero)
                {
                    throw new InvalidOperationException($"MSL function '{name}' was not found in compiled library.");
                }
                _functions[name] = fn;

                IntPtr pso = _runtime.CreateComputePipelineState(_device, fn, out string? psoErr);
                if (pso == IntPtr.Zero)
                {
                    throw new InvalidOperationException($"Failed to create MTLComputePipelineState for '{name}': {psoErr ?? "unknown error"}");
                }
                _pipelines[name] = pso;
            }

            if (_pipelines.TryGetValue("gemm_f32_batch", out IntPtr samplePso))
            {
                SimdWidth = (int)_runtime.GetThreadExecutionWidth(samplePso);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Allocates a zero-copy <c>MTLResourceStorageModeShared</c> buffer (minimum 16 bytes).</summary>
    public IntPtr CreateSharedBuffer(nuint byteLength)
    {
        EnsureMacOSAndNotDisposed();
        return _runtime.CreateSharedBuffer(_device, byteLength < 16 ? 16 : byteLength);
    }

    /// <summary>Allocates a zero-copy <c>MTLResourceStorageModeShared</c> buffer initialized from <paramref name="data"/>.</summary>
    public IntPtr CreateSharedBuffer<T>(ReadOnlySpan<T> data) where T : unmanaged
    {
        EnsureMacOSAndNotDisposed();
        if (data.IsEmpty)
        {
            return _runtime.CreateSharedBuffer(_device, 16);
        }
        return _runtime.CreateSharedBufferWithBytes(_device, MemoryMarshal.AsBytes(data));
    }

    /// <summary>Returns the shared CPU/GPU virtual address of a Metal buffer.</summary>
    public IntPtr GetBufferContents(IntPtr buffer)
    {
        EnsureMacOSAndNotDisposed();
        return _runtime.GetBufferContents(buffer);
    }

    /// <summary>Copies <typeparamref name="T"/> elements out of a shared Metal buffer into a new managed array.</summary>
    public T[] ReadSharedBuffer<T>(IntPtr buffer, int elementCount) where T : unmanaged
    {
        EnsureMacOSAndNotDisposed();
        var result = new T[elementCount];
        if (elementCount == 0) return result;
        void* ptr = (void*)_runtime.GetBufferContents(buffer);
        new ReadOnlySpan<T>(ptr, elementCount).CopyTo(result);
        return result;
    }

    /// <summary>Releases a Metal buffer allocated through this instance.</summary>
    public void ReleaseBuffer(IntPtr buffer)
    {
        if (buffer != IntPtr.Zero && OperatingSystem.IsMacOS())
        {
            _runtime.ReleaseObject(buffer);
        }
    }

    /// <summary>1. <c>gemm_f32_batch</c>: Y = X * W^T (+ bias, optional residual add).</summary>
    public void DispatchGemmF32Batch(
        IntPtr bufY, IntPtr bufX, IntPtr bufW,
        int kCols, int mRows, int batchSize,
        IntPtr bufBias = default, IntPtr bufResidual = default)
    {
        if (mRows <= 0 || batchSize <= 0) return;
        var p = new GemmBatchParams
        {
            KCols = kCols,
            MRows = mRows,
            BatchSize = batchSize,
            HasY = bufY != IntPtr.Zero ? 1 : 0,
            HasBias = bufBias != IntPtr.Zero ? 1 : 0,
            HasResidual = bufResidual != IntPtr.Zero ? 1 : 0
        };
        var grid = MTLSize.Create2D((nuint)((mRows + 3) / 4), (nuint)((batchSize + 7) / 8));
        var tg = MTLSize.Create1D(128);
        ExecuteThreadgroups("gemm_f32_batch", grid, tg, enc =>
        {
            BindOrDummy(enc, bufY, 0);
            BindOrDummy(enc, bufX, 1);
            BindOrDummy(enc, bufW, 2);
            BindOrDummy(enc, bufBias, 3);
            BindOrDummy(enc, bufResidual, 4);
            SetStructBytes(enc, ref p, 5);
        });
    }

    /// <summary>2. <c>gemm_q4_0_batch</c>: Y = X * W_q4_0^T (+ bias, optional residual add).</summary>
    public void DispatchGemmQ4_0Batch(
        IntPtr bufY, IntPtr bufX, IntPtr bufW,
        int kCols, int mRows, int batchSize,
        IntPtr bufBias = default, IntPtr bufResidual = default)
    {
        if (mRows <= 0 || batchSize <= 0) return;
        var p = new GemmBatchParams
        {
            KCols = kCols,
            MRows = mRows,
            BatchSize = batchSize,
            HasY = bufY != IntPtr.Zero ? 1 : 0,
            HasBias = bufBias != IntPtr.Zero ? 1 : 0,
            HasResidual = bufResidual != IntPtr.Zero ? 1 : 0
        };
        var grid = MTLSize.Create2D((nuint)((mRows + 3) / 4), (nuint)((batchSize + 7) / 8));
        var tg = MTLSize.Create1D(128);
        ExecuteThreadgroups("gemm_q4_0_batch", grid, tg, enc =>
        {
            BindOrDummy(enc, bufY, 0);
            BindOrDummy(enc, bufX, 1);
            BindOrDummy(enc, bufW, 2);
            BindOrDummy(enc, bufBias, 3);
            BindOrDummy(enc, bufResidual, 4);
            SetStructBytes(enc, ref p, 5);
        });
    }

    /// <summary>3–7. Dispatches <c>gemm_{q4_k,q6_k,q8_0,q4_0,f32}_bwd</c>: dX += dY * W.</summary>
    public void DispatchGemmBwd(
        GgufType type, IntPtr bufDX, IntPtr bufDY, IntPtr bufW,
        int kCols, int mRows, int batchSize)
    {
        if (kCols <= 0 || mRows <= 0 || batchSize <= 0) return;
        string kernelName = type switch
        {
            GgufType.Q4_K => "gemm_q4_k_bwd",
            GgufType.Q6_K => "gemm_q6_k_bwd",
            GgufType.Q8_0 => "gemm_q8_0_bwd",
            GgufType.Q4_0 => "gemm_q4_0_bwd",
            GgufType.F32 => "gemm_f32_bwd",
            _ => throw new NotSupportedException($"Metal backward GEMM does not support GGUF type {type}.")
        };

        int tgX = type is GgufType.Q4_K or GgufType.Q6_K ? 256 : 128;
        var p = new GemmBwdParams { KCols = kCols, MRows = mRows, BatchSize = batchSize };
        var grid = MTLSize.Create2D((nuint)((kCols + tgX - 1) / tgX), (nuint)((batchSize + 7) / 8));
        var tg = MTLSize.Create1D((nuint)tgX);
        ExecuteThreadgroups(kernelName, grid, tg, enc =>
        {
            BindOrDummy(enc, bufDX, 0);
            BindOrDummy(enc, bufDY, 1);
            BindOrDummy(enc, bufW, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>8. <c>rmsnorm_bwd</c>.</summary>
    public void DispatchRmsNormBwd(
        IntPtr bufDOut, IntPtr bufX, IntPtr bufW, IntPtr bufDX,
        int seqLen, int dim, float eps)
    {
        if (seqLen <= 0 || dim <= 0) return;
        var p = new RmsNormBwdParams { SeqLen = seqLen, Dim = dim, Eps = eps };
        ExecuteThreadgroups("rmsnorm_bwd", MTLSize.Create1D((nuint)seqLen), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, bufDOut, 0);
            BindOrDummy(enc, bufX, 1);
            BindOrDummy(enc, bufW, 2);
            BindOrDummy(enc, bufDX, 3);
            SetStructBytes(enc, ref p, 4);
        });
    }

    /// <summary>9. <c>res_add_out</c>: dst = a + b.</summary>
    public void DispatchResAddOut(IntPtr bufDst, IntPtr bufA, IntPtr bufB, int totalElements)
    {
        if (totalElements <= 0) return;
        var p = new ElemParams { TotalElements = totalElements };
        ExecuteThreads("res_add_out", MTLSize.Create1D((nuint)totalElements), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, bufDst, 0);
            BindOrDummy(enc, bufA, 1);
            BindOrDummy(enc, bufB, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>10. <c>scale_buf</c>: buf *= scale.</summary>
    public void DispatchScaleBuf(IntPtr buf, float scale, int totalElements)
    {
        if (totalElements <= 0) return;
        var p = new ScaleParams { Scale = scale, TotalElements = totalElements };
        ExecuteThreads("scale_buf", MTLSize.Create1D((nuint)totalElements), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, buf, 0);
            SetStructBytes(enc, ref p, 1);
        });
    }

    /// <summary>11. <c>lora_proj_lr</c>: low_rank = X * A.</summary>
    public void DispatchLoraProjLr(IntPtr bufX, IntPtr bufA, IntPtr bufLowRank, int seqLen, int inF, int rank)
    {
        if (seqLen <= 0 || inF <= 0 || rank <= 0) return;
        var p = new LoraParams { SeqLen = seqLen, Feat = inF, Rank = rank, Scaling = 1.0f };
        ExecuteThreadgroups("lora_proj_lr", MTLSize.Create2D((nuint)rank, (nuint)seqLen), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, bufX, 0);
            BindOrDummy(enc, bufA, 1);
            BindOrDummy(enc, bufLowRank, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>12. <c>lora_add_b</c>: Y += scaling * low_rank * B.</summary>
    public void DispatchLoraAddB(IntPtr bufY, IntPtr bufLowRank, IntPtr bufB, int seqLen, int outF, int rank, float scaling)
    {
        if (seqLen <= 0 || outF <= 0 || rank <= 0) return;
        var p = new LoraParams { SeqLen = seqLen, Feat = outF, Rank = rank, Scaling = scaling };
        ExecuteThreads("lora_add_b", MTLSize.Create2D((nuint)outF, (nuint)seqLen), MTLSize.Create2D(64, 1), enc =>
        {
            BindOrDummy(enc, bufY, 0);
            BindOrDummy(enc, bufLowRank, 1);
            BindOrDummy(enc, bufB, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>13. <c>lora_bwd_db</c>: gradB += scaling * low_rank^T * dY.</summary>
    public void DispatchLoraBwdDb(IntPtr bufLowRank, IntPtr bufDY, IntPtr bufGradB, int seqLen, int outF, int rank, float scaling)
    {
        if (seqLen <= 0 || outF <= 0 || rank <= 0) return;
        var p = new LoraParams { SeqLen = seqLen, Feat = outF, Rank = rank, Scaling = scaling };
        ExecuteThreads("lora_bwd_db", MTLSize.Create2D((nuint)outF, (nuint)rank), MTLSize.Create2D(64, 1), enc =>
        {
            BindOrDummy(enc, bufLowRank, 0);
            BindOrDummy(enc, bufDY, 1);
            BindOrDummy(enc, bufGradB, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>14. <c>lora_bwd_dlr</c>: dLR = scaling * dY * B^T.</summary>
    public void DispatchLoraBwdDlr(IntPtr bufDY, IntPtr bufB, IntPtr bufDLR, int seqLen, int outF, int rank, float scaling)
    {
        if (seqLen <= 0 || outF <= 0 || rank <= 0) return;
        var p = new LoraParams { SeqLen = seqLen, Feat = outF, Rank = rank, Scaling = scaling };
        ExecuteThreadgroups("lora_bwd_dlr", MTLSize.Create2D((nuint)rank, (nuint)seqLen), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, bufDY, 0);
            BindOrDummy(enc, bufB, 1);
            BindOrDummy(enc, bufDLR, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>15. <c>lora_bwd_da</c>: gradA += X^T * dLR.</summary>
    public void DispatchLoraBwdDa(IntPtr bufX, IntPtr bufDLR, IntPtr bufGradA, int seqLen, int inF, int rank)
    {
        int total = checked(inF * rank);
        if (seqLen <= 0 || total <= 0) return;
        var p = new LoraParams { SeqLen = seqLen, Feat = inF, Rank = rank, Scaling = 1.0f };
        ExecuteThreads("lora_bwd_da", MTLSize.Create1D((nuint)total), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, bufX, 0);
            BindOrDummy(enc, bufDLR, 1);
            BindOrDummy(enc, bufGradA, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>16. <c>lora_bwd_dx</c>: dX += dLR * A^T.</summary>
    public void DispatchLoraBwdDx(IntPtr bufDLR, IntPtr bufA, IntPtr bufDX, int seqLen, int inF, int rank)
    {
        if (seqLen <= 0 || inF <= 0 || rank <= 0) return;
        var p = new LoraParams { SeqLen = seqLen, Feat = inF, Rank = rank, Scaling = 1.0f };
        ExecuteThreads("lora_bwd_dx", MTLSize.Create2D((nuint)inF, (nuint)seqLen), MTLSize.Create2D(64, 1), enc =>
        {
            BindOrDummy(enc, bufDLR, 0);
            BindOrDummy(enc, bufA, 1);
            BindOrDummy(enc, bufDX, 2);
            SetStructBytes(enc, ref p, 3);
        });
    }

    /// <summary>17. <c>ce_tile_stats</c>: tiled Barron log1p split-sum cross-entropy statistics.</summary>
    public void DispatchCeTileStats(
        IntPtr bufTileLogits, IntPtr bufTargetIds,
        int vStart, int vCount, int validCount,
        IntPtr bufRunningMax, IntPtr bufRunningArgMax, IntPtr bufRunningSumOther, IntPtr bufTargetLogits)
    {
        if (validCount <= 0 || vCount <= 0) return;
        var p = new CeTileParams { VStart = vStart, VCount = vCount, ValidCount = validCount, GradScale = 0.0f };
        ExecuteThreadgroups("ce_tile_stats", MTLSize.Create1D((nuint)validCount), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, bufTileLogits, 0);
            BindOrDummy(enc, bufTargetIds, 1);
            BindOrDummy(enc, bufRunningMax, 2);
            BindOrDummy(enc, bufRunningArgMax, 3);
            BindOrDummy(enc, bufRunningSumOther, 4);
            BindOrDummy(enc, bufTargetLogits, 5);
            SetStructBytes(enc, ref p, 6);
        });
    }

    /// <summary>18. <c>ce_finalize_loss</c>: finalizes per-token cross-entropy loss and inverse denominator.</summary>
    public void DispatchCeFinalizeLoss(
        IntPtr bufRunningMax, IntPtr bufRunningSumOther, IntPtr bufTargetLogits,
        IntPtr bufInvDenomOut, IntPtr bufLossOut, int validCount)
    {
        if (validCount <= 0) return;
        var p = new CeFinalizeParams { ValidCount = validCount };
        ExecuteThreads("ce_finalize_loss", MTLSize.Create1D((nuint)validCount), MTLSize.Create1D(256), enc =>
        {
            BindOrDummy(enc, bufRunningMax, 0);
            BindOrDummy(enc, bufRunningSumOther, 1);
            BindOrDummy(enc, bufTargetLogits, 2);
            BindOrDummy(enc, bufInvDenomOut, 3);
            BindOrDummy(enc, bufLossOut, 4);
            SetStructBytes(enc, ref p, 5);
        });
    }

    /// <summary>19. <c>ce_write_grad</c>: writes cross-entropy gradients in-place over <paramref name="bufTileLogits"/>.</summary>
    public void DispatchCeWriteGrad(
        IntPtr bufTileLogits, IntPtr bufTargetIds,
        int vStart, int vCount, int validCount,
        IntPtr bufRunningMax, IntPtr bufRunningArgMax, IntPtr bufRunningSumOther, IntPtr bufInvDenomArr,
        float gradScale)
    {
        if (validCount <= 0 || vCount <= 0) return;
        var p = new CeTileParams { VStart = vStart, VCount = vCount, ValidCount = validCount, GradScale = gradScale };
        ExecuteThreads("ce_write_grad", MTLSize.Create2D((nuint)vCount, (nuint)validCount), MTLSize.Create2D(64, 1), enc =>
        {
            BindOrDummy(enc, bufTileLogits, 0);
            BindOrDummy(enc, bufTargetIds, 1);
            BindOrDummy(enc, bufRunningMax, 2);
            BindOrDummy(enc, bufRunningArgMax, 3);
            BindOrDummy(enc, bufRunningSumOther, 4);
            BindOrDummy(enc, bufInvDenomArr, 5);
            SetStructBytes(enc, ref p, 6);
        });
    }

    private void BindOrDummy(IntPtr encoder, IntPtr buffer, nuint index)
    {
        _runtime.SetBuffer(encoder, buffer != IntPtr.Zero ? buffer : _dummyBuffer, 0, index);
    }

    private void SetStructBytes<T>(IntPtr encoder, ref T value, nuint index) where T : unmanaged
    {
        ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref value, 1));
        _runtime.SetBytes(encoder, bytes, index);
    }

    private void ExecuteThreadgroups(string kernelName, MTLSize threadgroupsPerGrid, MTLSize threadsPerThreadgroup, Action<IntPtr> encodeArgs)
    {
        EnsureMacOSAndNotDisposed();
        IntPtr pso = _pipelines[kernelName];
        IntPtr cb = _runtime.CreateCommandBuffer(_commandQueue);
        IntPtr enc = IntPtr.Zero;
        bool ended = false;
        try
        {
            enc = _runtime.CreateComputeCommandEncoder(cb);
            _runtime.SetComputePipelineState(enc, pso);
            encodeArgs(enc);
            _runtime.DispatchThreadgroups(enc, threadgroupsPerGrid, threadsPerThreadgroup);
            _runtime.EndEncoding(enc);
            ended = true;
            _runtime.Commit(cb);
            _runtime.WaitUntilCompleted(cb);
        }
        finally
        {
            if (enc != IntPtr.Zero)
            {
                if (!ended)
                {
                    try
                    {
                        _runtime.EndEncoding(enc);
                    }
                    catch
                    {
                        // Preserve original exception while still releasing encoder and command buffer.
                    }
                }
                _runtime.ReleaseObject(enc);
            }
            _runtime.ReleaseObject(cb);
        }
    }

    private void ExecuteThreads(string kernelName, MTLSize threadsPerGrid, MTLSize threadsPerThreadgroup, Action<IntPtr> encodeArgs)
    {
        EnsureMacOSAndNotDisposed();
        IntPtr pso = _pipelines[kernelName];
        IntPtr cb = _runtime.CreateCommandBuffer(_commandQueue);
        IntPtr enc = IntPtr.Zero;
        bool ended = false;
        try
        {
            enc = _runtime.CreateComputeCommandEncoder(cb);
            _runtime.SetComputePipelineState(enc, pso);
            encodeArgs(enc);
            _runtime.DispatchThreads(enc, threadsPerGrid, threadsPerThreadgroup);
            _runtime.EndEncoding(enc);
            ended = true;
            _runtime.Commit(cb);
            _runtime.WaitUntilCompleted(cb);
        }
        finally
        {
            if (enc != IntPtr.Zero)
            {
                if (!ended)
                {
                    try
                    {
                        _runtime.EndEncoding(enc);
                    }
                    catch
                    {
                        // Preserve original exception while still releasing encoder and command buffer.
                    }
                }
                _runtime.ReleaseObject(enc);
            }
            _runtime.ReleaseObject(cb);
        }
    }

    private void EnsureMacOSAndNotDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!OperatingSystem.IsMacOS())
        {
            throw new PlatformNotSupportedException("MetalLoraKernels is only supported on macOS.");
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (!OperatingSystem.IsMacOS()) return;

        foreach (IntPtr pso in _pipelines.Values)
        {
            _runtime.ReleaseObject(pso);
        }
        _pipelines.Clear();

        foreach (IntPtr fn in _functions.Values)
        {
            _runtime.ReleaseObject(fn);
        }
        _functions.Clear();

        if (_library != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_library);
            _library = IntPtr.Zero;
        }
        if (_dummyBuffer != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_dummyBuffer);
            _dummyBuffer = IntPtr.Zero;
        }
        if (_commandQueue != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_commandQueue);
            _commandQueue = IntPtr.Zero;
        }
        if (_device != IntPtr.Zero)
        {
            _runtime.ReleaseObject(_device);
            _device = IntPtr.Zero;
        }
    }
}
