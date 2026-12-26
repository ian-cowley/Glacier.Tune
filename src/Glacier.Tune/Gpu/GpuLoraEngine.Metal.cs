// <copyright file="GpuLoraEngine.Metal.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Tune.Gpu;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;

public sealed unsafe partial class GpuLoraEngine
{
    /// <summary>
    /// Additional 12 MSL 3.1/4 kernel names appended to <see cref="MetalLoraKernels.KernelNames"/>
    /// for full model-resident Apple Silicon Metal 4 training in <see cref="GpuLoraEngine"/>.
    /// </summary>
    public static readonly string[] ExtraMetalKernelNames =
    [
        "gemm_q8_0_batch",
        "gemm_q4_k_batch",
        "gemm_q6_k_batch",
        "rms_norm_batch",
        "swiglu_kernel",
        "swiglu_bwd_kernel",
        "vec_add_kernel",
        "rope_batch",
        "tune_attn_causal_gqa_fwd",
        "tune_attn_bwd_preprocess_d",
        "tune_attn_causal_gqa_bwd_dq",
        "tune_attn_causal_gqa_bwd_dk_dv"
    ];

    /// <summary>
    /// Additional 12 MSL 3.1/4 kernels appended to <see cref="MetalLoraKernels.MslSource"/> for full
    /// model-resident Apple Silicon Metal 4 LoRA training across Llama/Qwen dense, LFM3, and Gemma 4 Dense.
    /// Zero <c>double</c> types, byte-safe unaligned GGML decoding, 32-lane <c>simd_sum</c>, and &lt;= 16.5 KiB threadgroup memory.
    /// </summary>
    public const string ExtraMetalMslSource = """
        struct RmsNormBatchParams {
            int batch_size;
            int dim;
            float eps;
        };

        struct RopeBatchParams {
            int n_heads_q;
            int n_heads_kv;
            int head_dim;
            int start_pos;
            int batch_size;
            float freq_base;
            float freq_scale;
        };

        struct AttnTrainParams {
            int seq_len;
            int n_heads_q;
            int n_heads_kv;
            int head_dim;
            float attn_scale;
            int has_lse;
        };

        inline int attn_tile_bc_metal(int head_dim) {
            if (head_dim <= 64) return 32;
            if (head_dim <= 128) return 16;
            if (head_dim <= 256) return 8;
            if (head_dim <= 512) return 4;
            return 2;
        }

        // =========================================================================
        // 20. Batched Forward GEMM for Q8_0: Y[batch_size, m_rows] = X[batch_size, k_cols] * W^T
        // =========================================================================
        kernel void gemm_q8_0_batch(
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

            int nb = p.k_cols / QK8_0;
            ulong row_base = (ulong)row * (ulong)nb;

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int b = 0; b < nb; b++) {
                ulong blk_off = (row_base + (ulong)b) * BLOCK_Q8_0_BYTES;
                float d = read_f16_le(W + blk_off);
                float w = d * (float)(char)W[blk_off + 2ul + (ulong)lane_id];
                int col = b * QK8_0 + lane_id;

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
        // 21. Batched Forward GEMM for Q4_K: Y[batch_size, m_rows] = X[batch_size, k_cols] * W^T
        // =========================================================================
        kernel void gemm_q4_k_batch(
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

            int nb = p.k_cols / QK_K;
            ulong row_base = (ulong)row * (ulong)nb;

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int sb = 0; sb < nb; sb++) {
                ulong blk_off = (row_base + (ulong)sb) * BLOCK_Q4_K_BYTES;
                float d = read_f16_le(W + blk_off);
                float dmin = read_f16_le(W + blk_off + 2ul);
                device const uchar* sc_ptr = W + blk_off + 4ul;

                for (int pair = 0; pair < 4; pair++) {
                    uchar sc1, m1, sc2, m2;
                    get_scale_min_k4(pair * 2, sc_ptr, &sc1, &m1);
                    get_scale_min_k4(pair * 2 + 1, sc_ptr, &sc2, &m2);
                    float d1 = d * (float)sc1;
                    float dm1 = dmin * (float)m1;
                    float d2 = d * (float)sc2;
                    float dm2 = dmin * (float)m2;

                    uchar qb = W[blk_off + 16ul + (ulong)(pair * 32 + lane_id)];
                    float w1 = fma(d1, (float)(qb & 0x0F), -dm1);
                    float w2 = fma(d2, (float)(qb >> 4), -dm2);

                    int col1 = sb * QK_K + pair * 64 + lane_id;
                    int col2 = col1 + 32;

                    for (int i = 0; i < 8; i++) {
                        int t = t_base + i;
                        if (t < p.batch_size) {
                            ulong x_row = (ulong)t * (ulong)p.k_cols;
                            acc[i] = fma(w1, X[x_row + (ulong)col1], acc[i]);
                            acc[i] = fma(w2, X[x_row + (ulong)col2], acc[i]);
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
        // 22. Batched Forward GEMM for Q6_K: Y[batch_size, m_rows] = X[batch_size, k_cols] * W^T
        // =========================================================================
        kernel void gemm_q6_k_batch(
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

            int nb = p.k_cols / QK_K;
            ulong row_base = (ulong)row * (ulong)nb;
            int is_idx = lane_id >> 4;

            float acc[8];
            for (int i = 0; i < 8; i++) acc[i] = 0.0f;

            for (int sb = 0; sb < nb; sb++) {
                ulong blk_off = (row_base + (ulong)sb) * BLOCK_Q6_K_BYTES;
                float d = read_f16_le(W + blk_off + 208ul);

                for (int half_idx = 0; half_idx < 2; half_idx++) {
                    ulong ql_off = blk_off + (ulong)(half_idx * 64);
                    ulong qh_off = blk_off + 128ul + (ulong)(half_idx * 32);
                    ulong sc_off = blk_off + 192ul + (ulong)(half_idx * 8);

                    uchar ql0 = W[ql_off + (ulong)lane_id];
                    uchar ql1 = W[ql_off + (ulong)(lane_id + 32)];
                    uchar qh = W[qh_off + (ulong)lane_id];

                    int q1 = (int)((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql1 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql0 >> 4)   | (((qh >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql1 >> 4)   | (((qh >> 6) & 3) << 4)) - 32;

                    float w1 = d * (float)(char)W[sc_off + (ulong)(is_idx + 0)] * (float)q1;
                    float w2 = d * (float)(char)W[sc_off + (ulong)(is_idx + 2)] * (float)q2;
                    float w3 = d * (float)(char)W[sc_off + (ulong)(is_idx + 4)] * (float)q3;
                    float w4 = d * (float)(char)W[sc_off + (ulong)(is_idx + 6)] * (float)q4;

                    int col0 = sb * QK_K + half_idx * 128 + lane_id;

                    for (int i = 0; i < 8; i++) {
                        int t = t_base + i;
                        if (t < p.batch_size) {
                            ulong x_row = (ulong)t * (ulong)p.k_cols + (ulong)col0;
                            acc[i] = fma(w1, X[x_row + 0ul], acc[i]);
                            acc[i] = fma(w2, X[x_row + 32ul], acc[i]);
                            acc[i] = fma(w3, X[x_row + 64ul], acc[i]);
                            acc[i] = fma(w4, X[x_row + 96ul], acc[i]);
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
        // 23. Resident Batched RMSNorm Forward
        // =========================================================================
        kernel void rms_norm_batch(
            device const float* x [[buffer(0)]],
            device const float* w [[buffer(1)]],
            device float* dst [[buffer(2)]],
            constant RmsNormBatchParams& p [[buffer(3)]],
            uint gid [[threadgroup_position_in_grid]],
            uint tid [[thread_position_in_threadgroup]],
            uint tg_dim [[threads_per_threadgroup]]
        ) {
            int t = (int)gid;
            if (t >= p.batch_size || p.dim <= 0) return;

            threadgroup float s_sg_sum[32];

            ulong row_off = (ulong)t * (ulong)p.dim;
            float local_sq = 0.0f;
            for (int i = (int)tid; i < p.dim; i += (int)tg_dim) {
                float xv = x[row_off + (ulong)i];
                local_sq = fma(xv, xv, local_sq);
            }

            float sum_sq = tg_reduce_sum(local_sq, s_sg_sum, tid, tg_dim);
            float inv_rms = rsqrt(sum_sq / (float)p.dim + p.eps);

            for (int i = (int)tid; i < p.dim; i += (int)tg_dim) {
                dst[row_off + (ulong)i] = x[row_off + (ulong)i] * inv_rms * w[i];
            }
        }

        // =========================================================================
        // 24. SwiGLU Forward (overflow-safe sigmoid)
        // =========================================================================
        kernel void swiglu_kernel(
            device const float* gate [[buffer(0)]],
            device const float* up [[buffer(1)]],
            device float* dst [[buffer(2)]],
            constant ElemParams& p [[buffer(3)]],
            uint idx [[thread_position_in_grid]]
        ) {
            if ((int)idx < p.total_elements) {
                float g = gate[idx];
                float e = exp(-fabs(g));
                float sig = (g >= 0.0f ? 1.0f : e) / (1.0f + e);
                dst[idx] = g * sig * up[idx];
            }
        }

        // =========================================================================
        // 25. SwiGLU Backward (overflow-safe sigmoid)
        // =========================================================================
        kernel void swiglu_bwd_kernel(
            device const float* d_hidden [[buffer(0)]],
            device const float* gate [[buffer(1)]],
            device const float* up [[buffer(2)]],
            device float* d_gate [[buffer(3)]],
            device float* d_up [[buffer(4)]],
            constant ElemParams& p [[buffer(5)]],
            uint idx [[thread_position_in_grid]]
        ) {
            if ((int)idx < p.total_elements) {
                float dh = d_hidden[idx];
                float g = gate[idx];
                float u = up[idx];
                float e = exp(-fabs(g));
                float sig = (g >= 0.0f ? 1.0f : e) / (1.0f + e);
                float silu_g = g * sig;
                d_up[idx] = dh * silu_g;
                float d_silu = sig * fma(g, 1.0f - sig, 1.0f);
                d_gate[idx] = dh * u * d_silu;
            }
        }

        // =========================================================================
        // 26. In-Place Vector Add: a[i] += b[i]
        // =========================================================================
        kernel void vec_add_kernel(
            device float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            constant ElemParams& p [[buffer(2)]],
            uint idx [[thread_position_in_grid]]
        ) {
            if ((int)idx < p.total_elements) {
                a[idx] += b[idx];
            }
        }

        // =========================================================================
        // 27. Batched NeoX Split-Half RoPE (forward freq_scale=+1, backward freq_scale=-1)
        // =========================================================================
        kernel void rope_batch(
            device float* q [[buffer(0)]],
            device float* k [[buffer(1)]],
            constant RopeBatchParams& p [[buffer(2)]],
            uint idx [[thread_position_in_grid]]
        ) {
            int half_dim = p.head_dim >> 1;
            if (half_dim <= 0) return;

            int q_half = p.n_heads_q * half_dim;
            int total_half = (p.n_heads_q + p.n_heads_kv) * half_dim;
            int total_all = total_half * p.batch_size;
            if ((int)idx >= total_all) return;

            int b = (int)idx / total_half;
            int rem = (int)idx - b * total_half;
            int pos = p.start_pos + b;

            if (rem < q_half) {
                int h = rem / half_dim;
                int i = rem - h * half_dim;
                float inv_freq = (1.0f / pow(p.freq_base, (float)(2 * i) / (float)p.head_dim)) * p.freq_scale;
                float angle = (float)pos * inv_freq;
                float c = cos(angle);
                float s = sin(angle);
                ulong off = ((ulong)b * (ulong)p.n_heads_q + (ulong)h) * (ulong)p.head_dim + (ulong)i;
                float v0 = q[off];
                float v1 = q[off + (ulong)half_dim];
                q[off] = v0 * c - v1 * s;
                q[off + (ulong)half_dim] = fma(v0, s, v1 * c);
            } else {
                int krem = rem - q_half;
                int h = krem / half_dim;
                int i = krem - h * half_dim;
                float inv_freq = (1.0f / pow(p.freq_base, (float)(2 * i) / (float)p.head_dim)) * p.freq_scale;
                float angle = (float)pos * inv_freq;
                float c = cos(angle);
                float s = sin(angle);
                ulong off = ((ulong)b * (ulong)p.n_heads_kv + (ulong)h) * (ulong)p.head_dim + (ulong)i;
                float v0 = k[off];
                float v1 = k[off + (ulong)half_dim];
                k[off] = v0 * c - v1 * s;
                k[off + (ulong)half_dim] = fma(v0, s, v1 * c);
            }
        }

        // =========================================================================
        // 28. Causal GQA FlashAttention-2 Forward (K/V Tiled, <= 16.5 KiB TG memory)
        // =========================================================================
        kernel void tune_attn_causal_gqa_fwd(
            device const float* q [[buffer(0)]],
            device const float* k [[buffer(1)]],
            device const float* v [[buffer(2)]],
            device float* attn_out [[buffer(3)]],
            device float* lse_out [[buffer(4)]],
            constant AttnTrainParams& p [[buffer(5)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]],
            uint2 tg_dim_v [[threads_per_threadgroup]]
        ) {
            int h = (int)gid.x;
            int i = (int)gid.y;
            uint tid = lid.x;
            uint tg_dim = tg_dim_v.x;
            if (h >= p.n_heads_q || i >= p.seq_len || p.n_heads_kv <= 0 || p.n_heads_q < p.n_heads_kv) return;

            int group_size = p.n_heads_q / p.n_heads_kv;
            int h_kv = h / group_size;
            int bc = attn_tile_bc_metal(p.head_dim);

            threadgroup float s_sg_sum[32];
            threadgroup float smem[4096];
            threadgroup float* s_k = smem;
            threadgroup float* s_v = smem + (uint)(bc * p.head_dim);

            ulong q_offset = ((ulong)i * (ulong)p.n_heads_q + (ulong)h) * (ulong)p.head_dim + (ulong)tid;
            float q_d = ((int)tid < p.head_dim) ? q[q_offset] : 0.0f;

            float m = -1e30f;
            float l = 0.0f;
            float acc = 0.0f;

            for (int j_start = 0; j_start <= i; j_start += bc) {
                int tile_len = min(bc, i - j_start + 1);
                int total_elems = tile_len * p.head_dim;

                for (int idx = (int)tid; idx < total_elems; idx += (int)tg_dim) {
                    int t = idx / p.head_dim;
                    int d = idx - t * p.head_dim;
                    int j = j_start + t;
                    ulong kv_off = ((ulong)j * (ulong)p.n_heads_kv + (ulong)h_kv) * (ulong)p.head_dim + (ulong)d;
                    s_k[idx] = k[kv_off];
                    s_v[idx] = v[kv_off];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int t = 0; t < tile_len; t++) {
                    float k_d = ((int)tid < p.head_dim) ? s_k[t * p.head_dim + (int)tid] : 0.0f;
                    float v_d = ((int)tid < p.head_dim) ? s_v[t * p.head_dim + (int)tid] : 0.0f;

                    float total_dot = tg_reduce_sum(q_d * k_d, s_sg_sum, tid, tg_dim);
                    float s_t = total_dot * p.attn_scale;

                    float m_new = fmax(m, s_t);
                    float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
                    float w_t = exp(s_t - m_new);

                    acc = fma(w_t, v_d, acc * alpha);
                    l = l * alpha + w_t;
                    m = m_new;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if ((int)tid < p.head_dim) {
                ulong out_offset = ((ulong)i * (ulong)p.n_heads_q + (ulong)h) * (ulong)p.head_dim + (ulong)tid;
                attn_out[out_offset] = (l > 0.0f) ? (acc / l) : 0.0f;
            }

            if (p.has_lse != 0 && tid == 0) {
                lse_out[(ulong)h * (ulong)p.seq_len + (ulong)i] = (l > 0.0f) ? (m + log(l)) : -1e30f;
            }
        }

        // =========================================================================
        // 29. FlashAttention-2 Preprocess D[h, i] = sum_d dOut[i, h, d] * Out[i, h, d]
        // =========================================================================
        kernel void tune_attn_bwd_preprocess_d(
            device const float* d_out [[buffer(0)]],
            device const float* attn_out [[buffer(1)]],
            device float* d_buf [[buffer(2)]],
            constant AttnTrainParams& p [[buffer(3)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]],
            uint2 tg_dim_v [[threads_per_threadgroup]]
        ) {
            int h = (int)gid.x;
            int i = (int)gid.y;
            uint tid = lid.x;
            uint tg_dim = tg_dim_v.x;
            if (h >= p.n_heads_q || i >= p.seq_len) return;

            threadgroup float s_sg_sum[32];

            ulong offset = ((ulong)i * (ulong)p.n_heads_q + (ulong)h) * (ulong)p.head_dim + (ulong)tid;
            float prod = ((int)tid < p.head_dim) ? (d_out[offset] * attn_out[offset]) : 0.0f;
            float total = tg_reduce_sum(prod, s_sg_sum, tid, tg_dim);
            if (tid == 0) {
                d_buf[(ulong)h * (ulong)p.seq_len + (ulong)i] = total;
            }
        }

        // =========================================================================
        // 30. Causal GQA FlashAttention-2 Backward: dQ (<= 16.5 KiB TG memory)
        // =========================================================================
        kernel void tune_attn_causal_gqa_bwd_dq(
            device const float* q [[buffer(0)]],
            device const float* k [[buffer(1)]],
            device const float* v [[buffer(2)]],
            device const float* d_out [[buffer(3)]],
            device const float* lse [[buffer(4)]],
            device const float* d_buf [[buffer(5)]],
            device float* dq [[buffer(6)]],
            constant AttnTrainParams& p [[buffer(7)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]],
            uint2 tg_dim_v [[threads_per_threadgroup]]
        ) {
            int h = (int)gid.x;
            int i = (int)gid.y;
            uint tid = lid.x;
            uint tg_dim = tg_dim_v.x;
            if (h >= p.n_heads_q || i >= p.seq_len || p.n_heads_kv <= 0 || p.n_heads_q < p.n_heads_kv) return;

            int group_size = p.n_heads_q / p.n_heads_kv;
            int h_kv = h / group_size;
            int bc = attn_tile_bc_metal(p.head_dim);

            threadgroup float s_sg_sum[32];
            threadgroup float smem[4096];
            threadgroup float* s_k = smem;
            threadgroup float* s_v = smem + (uint)(bc * p.head_dim);

            ulong out_offset = ((ulong)i * (ulong)p.n_heads_q + (ulong)h) * (ulong)p.head_dim + (ulong)tid;
            float q_d = ((int)tid < p.head_dim) ? q[out_offset] : 0.0f;
            float dout_d = ((int)tid < p.head_dim) ? d_out[out_offset] : 0.0f;
            float lse_i = lse[(ulong)h * (ulong)p.seq_len + (ulong)i];
            float d_i = d_buf[(ulong)h * (ulong)p.seq_len + (ulong)i];

            float acc_dq = 0.0f;
            for (int j_start = 0; j_start <= i; j_start += bc) {
                int tile_len = min(bc, i - j_start + 1);
                int total_elems = tile_len * p.head_dim;

                for (int idx = (int)tid; idx < total_elems; idx += (int)tg_dim) {
                    int t = idx / p.head_dim;
                    int d = idx - t * p.head_dim;
                    int j = j_start + t;
                    ulong kv_off = ((ulong)j * (ulong)p.n_heads_kv + (ulong)h_kv) * (ulong)p.head_dim + (ulong)d;
                    s_k[idx] = k[kv_off];
                    s_v[idx] = v[kv_off];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int t = 0; t < tile_len; t++) {
                    float k_d = ((int)tid < p.head_dim) ? s_k[t * p.head_dim + (int)tid] : 0.0f;
                    float v_d = ((int)tid < p.head_dim) ? s_v[t * p.head_dim + (int)tid] : 0.0f;

                    float s_t = tg_reduce_sum(q_d * k_d, s_sg_sum, tid, tg_dim) * p.attn_scale;
                    float dp_t = tg_reduce_sum(dout_d * v_d, s_sg_sum, tid, tg_dim);
                    float p_t = exp(s_t - lse_i);
                    float ds_t = p_t * (dp_t - d_i) * p.attn_scale;

                    if ((int)tid < p.head_dim) {
                        acc_dq = fma(ds_t, k_d, acc_dq);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if ((int)tid < p.head_dim) {
                dq[out_offset] = acc_dq;
            }
        }

        // =========================================================================
        // 31. Causal GQA FlashAttention-2 Backward: dK & dV (<= 16.5 KiB TG memory)
        // =========================================================================
        kernel void tune_attn_causal_gqa_bwd_dk_dv(
            device const float* q [[buffer(0)]],
            device const float* k [[buffer(1)]],
            device const float* v [[buffer(2)]],
            device const float* d_out [[buffer(3)]],
            device const float* lse [[buffer(4)]],
            device const float* d_buf [[buffer(5)]],
            device float* dk [[buffer(6)]],
            device float* dv [[buffer(7)]],
            constant AttnTrainParams& p [[buffer(8)]],
            uint2 gid [[threadgroup_position_in_grid]],
            uint2 lid [[thread_position_in_threadgroup]],
            uint2 tg_dim_v [[threads_per_threadgroup]]
        ) {
            int kv_h = (int)gid.x;
            int j = (int)gid.y;
            uint tid = lid.x;
            uint tg_dim = tg_dim_v.x;
            if (kv_h >= p.n_heads_kv || j >= p.seq_len || p.n_heads_kv <= 0 || p.n_heads_q < p.n_heads_kv) return;

            int group_size = p.n_heads_q / p.n_heads_kv;
            int start_h = kv_h * group_size;
            int end_h = start_h + group_size;
            int bc = attn_tile_bc_metal(p.head_dim);

            threadgroup float s_sg_sum[32];
            threadgroup float smem[4096];
            threadgroup float* s_q = smem;
            threadgroup float* s_dout = smem + (uint)(bc * p.head_dim);

            ulong kv_offset = ((ulong)j * (ulong)p.n_heads_kv + (ulong)kv_h) * (ulong)p.head_dim + (ulong)tid;
            float k_d = ((int)tid < p.head_dim) ? k[kv_offset] : 0.0f;
            float v_d = ((int)tid < p.head_dim) ? v[kv_offset] : 0.0f;

            float acc_dk = 0.0f;
            float acc_dv = 0.0f;

            for (int h = start_h; h < end_h; h++) {
                for (int i_start = j; i_start < p.seq_len; i_start += bc) {
                    int tile_len = min(bc, p.seq_len - i_start);
                    int total_elems = tile_len * p.head_dim;

                    for (int idx = (int)tid; idx < total_elems; idx += (int)tg_dim) {
                        int t = idx / p.head_dim;
                        int d = idx - t * p.head_dim;
                        int i = i_start + t;
                        ulong q_off = ((ulong)i * (ulong)p.n_heads_q + (ulong)h) * (ulong)p.head_dim + (ulong)d;
                        s_q[idx] = q[q_off];
                        s_dout[idx] = d_out[q_off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int t = 0; t < tile_len; t++) {
                        int i = i_start + t;
                        float q_d = ((int)tid < p.head_dim) ? s_q[t * p.head_dim + (int)tid] : 0.0f;
                        float dout_d = ((int)tid < p.head_dim) ? s_dout[t * p.head_dim + (int)tid] : 0.0f;

                        float s_t = tg_reduce_sum(q_d * k_d, s_sg_sum, tid, tg_dim) * p.attn_scale;
                        float dp_t = tg_reduce_sum(dout_d * v_d, s_sg_sum, tid, tg_dim);
                        float lse_i = lse[(ulong)h * (ulong)p.seq_len + (ulong)i];
                        float d_i = d_buf[(ulong)h * (ulong)p.seq_len + (ulong)i];

                        float p_t = exp(s_t - lse_i);
                        float ds_t = p_t * (dp_t - d_i) * p.attn_scale;

                        if ((int)tid < p.head_dim) {
                            acc_dk = fma(ds_t, q_d, acc_dk);
                            acc_dv = fma(p_t, dout_d, acc_dv);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if ((int)tid < p.head_dim) {
                dk[kv_offset] = acc_dk;
                dv[kv_offset] = acc_dv;
            }
        }
        """;

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalGemmBatchParams
    {
        public int KCols;
        public int MRows;
        public int BatchSize;
        public int HasY;
        public int HasBias;
        public int HasResidual;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalGemmBwdParams
    {
        public int KCols;
        public int MRows;
        public int BatchSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalRmsNormBatchParams
    {
        public int BatchSize;
        public int Dim;
        public float Eps;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalRmsNormBwdParams
    {
        public int SeqLen;
        public int Dim;
        public float Eps;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalElemParams
    {
        public int TotalElements;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalScaleParams
    {
        public float Scale;
        public int TotalElements;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalLoraParams
    {
        public int SeqLen;
        public int Feat;
        public int Rank;
        public float Scaling;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalCeTileParams
    {
        public int VStart;
        public int VCount;
        public int ValidCount;
        public float GradScale;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalCeFinalizeParams
    {
        public int ValidCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalRopeBatchParams
    {
        public int NHeadsQ;
        public int NHeadsKv;
        public int HeadDim;
        public int StartPos;
        public int BatchSize;
        public float FreqBase;
        public float FreqScale;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MetalAttnTrainParams
    {
        public int SeqLen;
        public int NHeadsQ;
        public int NHeadsKv;
        public int HeadDim;
        public float AttnScale;
        public int HasLse;
    }

    private MetalContext? _metal;
    private IntPtr _metalLibrary;
    private readonly Dictionary<string, IntPtr> _metalPipelines = new(StringComparer.Ordinal);

    /// <summary>
    /// Gets whether Apple Silicon Metal 3/4 training acceleration is available on this host.
    /// Always returns <see langword="false"/> on Windows and Linux without loading Apple dylibs.
    /// </summary>
    public static bool IsMetalSupported => OperatingSystem.IsMacOS() && IsMetalSupportedMacOS();

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool IsMetalSupportedMacOS() => MetalContext.IsSupported;

    private void InitializeMetal(int deviceOrdinal)
    {
        if (!OperatingSystem.IsMacOS())
        {
            throw new PlatformNotSupportedException("Apple Metal GPU backend is only supported on macOS Apple Silicon hosts.");
        }
        InitializeMetalMacOS(deviceOrdinal);
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void InitializeMetalMacOS(int deviceOrdinal)
    {
        _metal = new MetalContext(deviceOrdinal);
        string fullMsl = MetalLoraKernels.MslSource + "\n" + ExtraMetalMslSource;
        _metalLibrary = _metal.CompileLibrary(fullMsl);

        foreach (string name in MetalLoraKernels.KernelNames)
        {
            _metalPipelines[name] = _metal.CreatePipeline(_metalLibrary, name, out _, out _);
        }
        foreach (string name in ExtraMetalKernelNames)
        {
            _metalPipelines[name] = _metal.CreatePipeline(_metalLibrary, name, out _, out _);
        }
    }

    private void DisposeMetalResources()
    {
        if (_metal == null) return;
        if (OperatingSystem.IsMacOS())
        {
            DisposeMetalResourcesMacOS();
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void DisposeMetalResourcesMacOS()
    {
        foreach (IntPtr pso in _metalPipelines.Values)
        {
            if (pso != IntPtr.Zero) MetalDriver.ReleaseObject(pso);
        }
        _metalPipelines.Clear();

        if (_metalLibrary != IntPtr.Zero)
        {
            MetalDriver.ReleaseObject(_metalLibrary);
            _metalLibrary = IntPtr.Zero;
        }

        _metal?.Dispose();
        _metal = null;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool TryBeginMetalBatch()
    {
        if (_metal == null || _metal.IsBatchActive) return false;
        _metal.BeginBatch();
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void EndMetalBatch(bool started, bool faulted = false)
    {
        if (!started || _metal == null || !_metal.IsBatchActive) return;
        if (faulted) _metal.CancelBatch();
        else _metal.EndBatchAndWait();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private (IntPtr Buffer, nuint Offset, nuint Index) BindMetal(IntPtr ptr, nuint index)
    {
        var metal = _metal!;
        if (ptr == IntPtr.Zero) return (metal.DummyBufferHandle, 0, index);
        if (!metal.TryResolveBuffer(ptr, out IntPtr mtlBuf, out nuint off))
        {
            throw new InvalidOperationException($"UMA pointer 0x{(ulong)ptr:X} is not backed by an active MetalContext shared buffer.");
        }
        return (mtlBuf, off, index);
    }

    private void MetalDispatchGemmBatch(
        GgufType type,
        IntPtr dY,
        IntPtr dX,
        IntPtr dW,
        int kCols,
        int mRows,
        int batchSize,
        IntPtr dBias,
        IntPtr dResidual)
    {
        if (mRows <= 0 || batchSize <= 0) return;
        string kernelName = type switch
        {
            GgufType.Q4_K => "gemm_q4_k_batch",
            GgufType.Q6_K => "gemm_q6_k_batch",
            GgufType.Q8_0 => "gemm_q8_0_batch",
            GgufType.Q4_0 => "gemm_q4_0_batch",
            GgufType.F32 => "gemm_f32_batch",
            _ => throw new NotSupportedException($"Metal batch GEMM does not support type {type}")
        };

        var p = new MetalGemmBatchParams
        {
            KCols = kCols,
            MRows = mRows,
            BatchSize = batchSize,
            HasY = dY != IntPtr.Zero ? 1 : 0,
            HasBias = dBias != IntPtr.Zero ? 1 : 0,
            HasResidual = dResidual != IntPtr.Zero ? 1 : 0
        };

        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[5];
        bindings[0] = BindMetal(dY, 0);
        bindings[1] = BindMetal(dX, 1);
        bindings[2] = BindMetal(dW, 2);
        bindings[3] = BindMetal(dBias, 3);
        bindings[4] = BindMetal(dResidual, 4);

        var groups = MetalSize.Create2D((nuint)((mRows + 3) / 4), (nuint)((batchSize + 7) / 8));
        var tg = MetalSize.Create1D(128);
        _metal!.DispatchCompute(
            _metalPipelines[kernelName],
            groups,
            tg,
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            5);
    }

    private void MetalDispatchGemmBwd(
        GgufType type,
        IntPtr dDX,
        IntPtr dDY,
        IntPtr dW,
        int kCols,
        int mRows,
        int batchSize)
    {
        if (kCols <= 0 || mRows <= 0 || batchSize <= 0) return;
        string kernelName = type switch
        {
            GgufType.Q4_K => "gemm_q4_k_bwd",
            GgufType.Q6_K => "gemm_q6_k_bwd",
            GgufType.Q8_0 => "gemm_q8_0_bwd",
            GgufType.Q4_0 => "gemm_q4_0_bwd",
            GgufType.F32 => "gemm_f32_bwd",
            _ => throw new NotSupportedException($"Metal backward GEMM does not support type {type}")
        };

        int tgX = type is GgufType.Q4_K or GgufType.Q6_K ? 256 : 128;
        var p = new MetalGemmBwdParams { KCols = kCols, MRows = mRows, BatchSize = batchSize };

        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[3];
        bindings[0] = BindMetal(dDX, 0);
        bindings[1] = BindMetal(dDY, 1);
        bindings[2] = BindMetal(dW, 2);

        var groups = MetalSize.Create2D((nuint)((kCols + tgX - 1) / tgX), (nuint)((batchSize + 7) / 8));
        var tg = MetalSize.Create1D((nuint)tgX);
        _metal!.DispatchCompute(
            _metalPipelines[kernelName],
            groups,
            tg,
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            3);
    }

    private void MetalDispatchRmsNormBatch(IntPtr dX, IntPtr dWeight, IntPtr dDst, int batchSize, int size, float eps)
    {
        if (batchSize <= 0 || size <= 0) return;
        var p = new MetalRmsNormBatchParams { BatchSize = batchSize, Dim = size, Eps = eps };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[3];
        bindings[0] = BindMetal(dX, 0);
        bindings[1] = BindMetal(dWeight, 1);
        bindings[2] = BindMetal(dDst, 2);

        _metal!.DispatchCompute(
            _metalPipelines["rms_norm_batch"],
            MetalSize.Create1D((nuint)batchSize),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            3);
    }

    private void MetalDispatchRmsNormBwd(IntPtr dDOut, IntPtr dX, IntPtr dWeight, IntPtr dDX, int seqLen, int dim, float eps)
    {
        if (seqLen <= 0 || dim <= 0) return;
        var p = new MetalRmsNormBwdParams { SeqLen = seqLen, Dim = dim, Eps = eps };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[4];
        bindings[0] = BindMetal(dDOut, 0);
        bindings[1] = BindMetal(dX, 1);
        bindings[2] = BindMetal(dWeight, 2);
        bindings[3] = BindMetal(dDX, 3);

        _metal!.DispatchCompute(
            _metalPipelines["rmsnorm_bwd"],
            MetalSize.Create1D((nuint)seqLen),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            4);
    }

    private void MetalDispatchSwiglu(IntPtr dDst, IntPtr dGate, IntPtr dUp, int size)
    {
        if (size <= 0) return;
        var p = new MetalElemParams { TotalElements = size };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[3];
        bindings[0] = BindMetal(dGate, 0);
        bindings[1] = BindMetal(dUp, 1);
        bindings[2] = BindMetal(dDst, 2);

        _metal!.DispatchCompute(
            _metalPipelines["swiglu_kernel"],
            MetalSize.Create1D((nuint)((size + 255) / 256)),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            3);
    }

    private void MetalDispatchSwigluBwd(IntPtr dDHidden, IntPtr dGate, IntPtr dUp, IntPtr dDGate, IntPtr dDUp, int size)
    {
        if (size <= 0) return;
        var p = new MetalElemParams { TotalElements = size };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[5];
        bindings[0] = BindMetal(dDHidden, 0);
        bindings[1] = BindMetal(dGate, 1);
        bindings[2] = BindMetal(dUp, 2);
        bindings[3] = BindMetal(dDGate, 3);
        bindings[4] = BindMetal(dDUp, 4);

        _metal!.DispatchCompute(
            _metalPipelines["swiglu_bwd_kernel"],
            MetalSize.Create1D((nuint)((size + 255) / 256)),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            5);
    }

    private void MetalDispatchVecAdd(IntPtr dA, IntPtr dB, int size)
    {
        if (size <= 0) return;
        var p = new MetalElemParams { TotalElements = size };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[2];
        bindings[0] = BindMetal(dA, 0);
        bindings[1] = BindMetal(dB, 1);

        _metal!.DispatchCompute(
            _metalPipelines["vec_add_kernel"],
            MetalSize.Create1D((nuint)((size + 255) / 256)),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            2);
    }

    private void MetalDispatchResAddOut(IntPtr dDst, IntPtr dA, IntPtr dB, int totalElements)
    {
        if (totalElements <= 0) return;
        var p = new MetalElemParams { TotalElements = totalElements };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[3];
        bindings[0] = BindMetal(dDst, 0);
        bindings[1] = BindMetal(dA, 1);
        bindings[2] = BindMetal(dB, 2);

        _metal!.DispatchCompute(
            _metalPipelines["res_add_out"],
            MetalSize.Create1D((nuint)((totalElements + 255) / 256)),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            3);
    }

    private void MetalDispatchScaleBuf(IntPtr dBuf, float scale, int totalElements)
    {
        if (totalElements <= 0) return;
        var p = new MetalScaleParams { Scale = scale, TotalElements = totalElements };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[1];
        bindings[0] = BindMetal(dBuf, 0);

        _metal!.DispatchCompute(
            _metalPipelines["scale_buf"],
            MetalSize.Create1D((nuint)((totalElements + 255) / 256)),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            1);
    }

    private void MetalDispatchRopeBatch(
        IntPtr dQ, IntPtr dK,
        int nHeadsQ, int nHeadsKv, int headDim, int seqLen,
        float freqBase, float freqScale)
    {
        int halfDim = headDim / 2;
        int totalAll = (nHeadsQ + nHeadsKv) * halfDim * seqLen;
        if (totalAll <= 0) return;

        var p = new MetalRopeBatchParams
        {
            NHeadsQ = nHeadsQ,
            NHeadsKv = nHeadsKv,
            HeadDim = headDim,
            StartPos = 0,
            BatchSize = seqLen,
            FreqBase = freqBase,
            FreqScale = freqScale
        };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[2];
        bindings[0] = BindMetal(dQ, 0);
        bindings[1] = BindMetal(dK, 1);

        _metal!.DispatchCompute(
            _metalPipelines["rope_batch"],
            MetalSize.Create1D((nuint)((totalAll + 255) / 256)),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            2);
    }

    private void MetalDispatchAttnTrainFwd(
        IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dAttnOut, IntPtr dLseOut,
        int seqLen, int nHeadsQ, int nHeadsKv, int headDim, float scale)
    {
        if (seqLen <= 0 || nHeadsQ <= 0) return;
        uint tgDim = (uint)(((headDim + 31) / 32) * 32);
        var p = new MetalAttnTrainParams
        {
            SeqLen = seqLen,
            NHeadsQ = nHeadsQ,
            NHeadsKv = nHeadsKv,
            HeadDim = headDim,
            AttnScale = scale,
            HasLse = dLseOut != IntPtr.Zero ? 1 : 0
        };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[5];
        bindings[0] = BindMetal(dQ, 0);
        bindings[1] = BindMetal(dK, 1);
        bindings[2] = BindMetal(dV, 2);
        bindings[3] = BindMetal(dAttnOut, 3);
        bindings[4] = BindMetal(dLseOut, 4);

        _metal!.DispatchCompute(
            _metalPipelines["tune_attn_causal_gqa_fwd"],
            MetalSize.Create2D((nuint)nHeadsQ, (nuint)seqLen),
            MetalSize.Create1D(tgDim),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            5);
    }

    private void MetalDispatchAttnTrainBwd(
        IntPtr dDOut, IntPtr dAttnOut, IntPtr dQ, IntPtr dK, IntPtr dV, IntPtr dLse,
        IntPtr dAttnD, IntPtr dDq, IntPtr dDk, IntPtr dDv,
        int seqLen, int nHeadsQ, int nHeadsKv, int headDim, float scale)
    {
        if (seqLen <= 0 || nHeadsQ <= 0) return;
        uint tgDim = (uint)(((headDim + 31) / 32) * 32);
        var p = new MetalAttnTrainParams
        {
            SeqLen = seqLen,
            NHeadsQ = nHeadsQ,
            NHeadsKv = nHeadsKv,
            HeadDim = headDim,
            AttnScale = scale,
            HasLse = 1
        };
        ReadOnlySpan<byte> pBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1));

        bool batched = TryBeginMetalBatch();
        try
        {
            Span<(IntPtr, nuint, nuint)> bPre = stackalloc (IntPtr, nuint, nuint)[3];
            bPre[0] = BindMetal(dDOut, 0);
            bPre[1] = BindMetal(dAttnOut, 1);
            bPre[2] = BindMetal(dAttnD, 2);
            _metal!.DispatchCompute(
                _metalPipelines["tune_attn_bwd_preprocess_d"],
                MetalSize.Create2D((nuint)nHeadsQ, (nuint)seqLen),
                MetalSize.Create1D(tgDim),
                bPre,
                pBytes,
                3);

            Span<(IntPtr, nuint, nuint)> bDq = stackalloc (IntPtr, nuint, nuint)[7];
            bDq[0] = BindMetal(dQ, 0);
            bDq[1] = BindMetal(dK, 1);
            bDq[2] = BindMetal(dV, 2);
            bDq[3] = BindMetal(dDOut, 3);
            bDq[4] = BindMetal(dLse, 4);
            bDq[5] = BindMetal(dAttnD, 5);
            bDq[6] = BindMetal(dDq, 6);
            _metal.DispatchCompute(
                _metalPipelines["tune_attn_causal_gqa_bwd_dq"],
                MetalSize.Create2D((nuint)nHeadsQ, (nuint)seqLen),
                MetalSize.Create1D(tgDim),
                bDq,
                pBytes,
                7);

            Span<(IntPtr, nuint, nuint)> bKv = stackalloc (IntPtr, nuint, nuint)[8];
            bKv[0] = BindMetal(dQ, 0);
            bKv[1] = BindMetal(dK, 1);
            bKv[2] = BindMetal(dV, 2);
            bKv[3] = BindMetal(dDOut, 3);
            bKv[4] = BindMetal(dLse, 4);
            bKv[5] = BindMetal(dAttnD, 5);
            bKv[6] = BindMetal(dDk, 6);
            bKv[7] = BindMetal(dDv, 7);
            _metal.DispatchCompute(
                _metalPipelines["tune_attn_causal_gqa_bwd_dk_dv"],
                MetalSize.Create2D((nuint)nHeadsKv, (nuint)seqLen),
                MetalSize.Create1D(tgDim),
                bKv,
                pBytes,
                8);
        }
        catch
        {
            EndMetalBatch(batched, faulted: true);
            throw;
        }
        EndMetalBatch(batched);
    }

    private void MetalDispatchLoraForward(
        IntPtr dX, IntPtr dA, IntPtr dB, IntPtr dLr, IntPtr dY,
        int seqLen, int inFeatures, int outFeatures, int rank, float scaling)
    {
        bool batched = TryBeginMetalBatch();
        try
        {
            var pProj = new MetalLoraParams { SeqLen = seqLen, Feat = inFeatures, Rank = rank, Scaling = 1.0f };
            Span<(IntPtr, nuint, nuint)> bProj = stackalloc (IntPtr, nuint, nuint)[3];
            bProj[0] = BindMetal(dX, 0);
            bProj[1] = BindMetal(dA, 1);
            bProj[2] = BindMetal(dLr, 2);
            _metal!.DispatchCompute(
                _metalPipelines["lora_proj_lr"],
                MetalSize.Create2D((nuint)rank, (nuint)seqLen),
                MetalSize.Create1D(256),
                bProj,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pProj, 1)),
                3);

            var pAdd = new MetalLoraParams { SeqLen = seqLen, Feat = outFeatures, Rank = rank, Scaling = scaling };
            Span<(IntPtr, nuint, nuint)> bAdd = stackalloc (IntPtr, nuint, nuint)[3];
            bAdd[0] = BindMetal(dY, 0);
            bAdd[1] = BindMetal(dLr, 1);
            bAdd[2] = BindMetal(dB, 2);
            _metal.DispatchCompute(
                _metalPipelines["lora_add_b"],
                MetalSize.Create2D((nuint)((outFeatures + 63) / 64), (nuint)seqLen),
                MetalSize.Create2D(64, 1),
                bAdd,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pAdd, 1)),
                3);
        }
        catch
        {
            EndMetalBatch(batched, faulted: true);
            throw;
        }
        EndMetalBatch(batched);
    }

    private void MetalDispatchLoraBackward(
        IntPtr dX, IntPtr dDY, IntPtr dA, IntPtr dB, IntPtr dGradA, IntPtr dGradB, IntPtr dLr, IntPtr dDXOut,
        int seqLen, int inFeatures, int outFeatures, int rank, float scaling)
    {
        bool batched = TryBeginMetalBatch();
        try
        {
            // 1. lowRank = X * A
            var pProj = new MetalLoraParams { SeqLen = seqLen, Feat = inFeatures, Rank = rank, Scaling = 1.0f };
            Span<(IntPtr, nuint, nuint)> bProj = stackalloc (IntPtr, nuint, nuint)[3];
            bProj[0] = BindMetal(dX, 0);
            bProj[1] = BindMetal(dA, 1);
            bProj[2] = BindMetal(dLr, 2);
            _metal!.DispatchCompute(
                _metalPipelines["lora_proj_lr"],
                MetalSize.Create2D((nuint)rank, (nuint)seqLen),
                MetalSize.Create1D(256),
                bProj,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pProj, 1)),
                3);

            // 2. gradB += scaling * lowRank^T * dY
            var pDb = new MetalLoraParams { SeqLen = seqLen, Feat = outFeatures, Rank = rank, Scaling = scaling };
            Span<(IntPtr, nuint, nuint)> bDb = stackalloc (IntPtr, nuint, nuint)[3];
            bDb[0] = BindMetal(dLr, 0);
            bDb[1] = BindMetal(dDY, 1);
            bDb[2] = BindMetal(dGradB, 2);
            _metal.DispatchCompute(
                _metalPipelines["lora_bwd_db"],
                MetalSize.Create2D((nuint)((outFeatures + 63) / 64), (nuint)rank),
                MetalSize.Create2D(64, 1),
                bDb,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pDb, 1)),
                3);

            // 3. dLR = scaling * dY * B^T
            var pDlr = new MetalLoraParams { SeqLen = seqLen, Feat = outFeatures, Rank = rank, Scaling = scaling };
            Span<(IntPtr, nuint, nuint)> bDlr = stackalloc (IntPtr, nuint, nuint)[3];
            bDlr[0] = BindMetal(dDY, 0);
            bDlr[1] = BindMetal(dB, 1);
            bDlr[2] = BindMetal(dLr, 2);
            _metal.DispatchCompute(
                _metalPipelines["lora_bwd_dlr"],
                MetalSize.Create2D((nuint)rank, (nuint)seqLen),
                MetalSize.Create1D(256),
                bDlr,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pDlr, 1)),
                3);

            // 4. gradA += X^T * dLR
            int totalA = checked(inFeatures * rank);
            var pDa = new MetalLoraParams { SeqLen = seqLen, Feat = inFeatures, Rank = rank, Scaling = 1.0f };
            Span<(IntPtr, nuint, nuint)> bDa = stackalloc (IntPtr, nuint, nuint)[3];
            bDa[0] = BindMetal(dX, 0);
            bDa[1] = BindMetal(dLr, 1);
            bDa[2] = BindMetal(dGradA, 2);
            _metal.DispatchCompute(
                _metalPipelines["lora_bwd_da"],
                MetalSize.Create1D((nuint)((totalA + 255) / 256)),
                MetalSize.Create1D(256),
                bDa,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pDa, 1)),
                3);

            // 5. dX += dLR * A^T
            if (dDXOut != IntPtr.Zero)
            {
                var pDx = new MetalLoraParams { SeqLen = seqLen, Feat = inFeatures, Rank = rank, Scaling = 1.0f };
                Span<(IntPtr, nuint, nuint)> bDx = stackalloc (IntPtr, nuint, nuint)[3];
                bDx[0] = BindMetal(dLr, 0);
                bDx[1] = BindMetal(dA, 1);
                bDx[2] = BindMetal(dDXOut, 2);
                _metal.DispatchCompute(
                    _metalPipelines["lora_bwd_dx"],
                    MetalSize.Create2D((nuint)((inFeatures + 63) / 64), (nuint)seqLen),
                    MetalSize.Create2D(64, 1),
                    bDx,
                    MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pDx, 1)),
                    3);
            }
        }
        catch
        {
            EndMetalBatch(batched, faulted: true);
            throw;
        }
        EndMetalBatch(batched);
    }

    private void MetalDispatchPissaResidualBackwardDx(
        IntPtr dDY, IntPtr dPissaA, IntPtr dPissaB, IntPtr dLr, IntPtr dDXOut,
        int seqLen, int inFeatures, int outFeatures, int rank, float negScaling)
    {
        bool batched = TryBeginMetalBatch();
        try
        {
            var pDlr = new MetalLoraParams { SeqLen = seqLen, Feat = outFeatures, Rank = rank, Scaling = negScaling };
            Span<(IntPtr, nuint, nuint)> bDlr = stackalloc (IntPtr, nuint, nuint)[3];
            bDlr[0] = BindMetal(dDY, 0);
            bDlr[1] = BindMetal(dPissaB, 1);
            bDlr[2] = BindMetal(dLr, 2);
            _metal!.DispatchCompute(
                _metalPipelines["lora_bwd_dlr"],
                MetalSize.Create2D((nuint)rank, (nuint)seqLen),
                MetalSize.Create1D(256),
                bDlr,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pDlr, 1)),
                3);

            var pDx = new MetalLoraParams { SeqLen = seqLen, Feat = inFeatures, Rank = rank, Scaling = 1.0f };
            Span<(IntPtr, nuint, nuint)> bDx = stackalloc (IntPtr, nuint, nuint)[3];
            bDx[0] = BindMetal(dLr, 0);
            bDx[1] = BindMetal(dPissaA, 1);
            bDx[2] = BindMetal(dDXOut, 2);
            _metal.DispatchCompute(
                _metalPipelines["lora_bwd_dx"],
                MetalSize.Create2D((nuint)((inFeatures + 63) / 64), (nuint)seqLen),
                MetalSize.Create2D(64, 1),
                bDx,
                MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pDx, 1)),
                3);
        }
        catch
        {
            EndMetalBatch(batched, faulted: true);
            throw;
        }
        EndMetalBatch(batched);
    }

    private void MetalDispatchCeTileStats(IntPtr dTileLogits, IntPtr dTargetIds, int vStart, int vCount, int validCount)
    {
        var p = new MetalCeTileParams { VStart = vStart, VCount = vCount, ValidCount = validCount, GradScale = 0.0f };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[6];
        bindings[0] = BindMetal(dTileLogits, 0);
        bindings[1] = BindMetal(dTargetIds, 1);
        bindings[2] = BindMetal(_dCeMax, 2);
        bindings[3] = BindMetal(_dCeArgMax, 3);
        bindings[4] = BindMetal(_dCeSumOther, 4);
        bindings[5] = BindMetal(_dCeTargetLogits, 5);

        _metal!.DispatchCompute(
            _metalPipelines["ce_tile_stats"],
            MetalSize.Create1D((nuint)validCount),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            6);
    }

    private void MetalDispatchCeFinalizeLoss(int validCount)
    {
        var p = new MetalCeFinalizeParams { ValidCount = validCount };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[5];
        bindings[0] = BindMetal(_dCeMax, 0);
        bindings[1] = BindMetal(_dCeSumOther, 1);
        bindings[2] = BindMetal(_dCeTargetLogits, 2);
        bindings[3] = BindMetal(_dCeInvDenom, 3);
        bindings[4] = BindMetal(_dCeLosses, 4);

        _metal!.DispatchCompute(
            _metalPipelines["ce_finalize_loss"],
            MetalSize.Create1D((nuint)((validCount + 255) / 256)),
            MetalSize.Create1D(256),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            5);
    }

    private void MetalDispatchCeWriteGrad(IntPtr dTileLogits, IntPtr dTargetIds, int vStart, int vCount, int validCount, float gradScale)
    {
        var p = new MetalCeTileParams { VStart = vStart, VCount = vCount, ValidCount = validCount, GradScale = gradScale };
        Span<(IntPtr, nuint, nuint)> bindings = stackalloc (IntPtr, nuint, nuint)[6];
        bindings[0] = BindMetal(dTileLogits, 0);
        bindings[1] = BindMetal(dTargetIds, 1);
        bindings[2] = BindMetal(_dCeMax, 2);
        bindings[3] = BindMetal(_dCeArgMax, 3);
        bindings[4] = BindMetal(_dCeSumOther, 4);
        bindings[5] = BindMetal(_dCeInvDenom, 5);

        _metal!.DispatchCompute(
            _metalPipelines["ce_write_grad"],
            MetalSize.Create2D((nuint)((vCount + 63) / 64), (nuint)validCount),
            MetalSize.Create2D(64, 1),
            bindings,
            MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref p, 1)),
            6);
    }
}
