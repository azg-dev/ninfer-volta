#include "ops/softmax_attention/dense/causal_cache/int4/v100/volta_direct_i4.h"

#include "core/device.h"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/kv_cache/kernels/layout.cuh"
#include "ops/kv_cache/v100/rht_int4.cuh"
#include "ops/softmax_attention/kernels/causal/merge.cuh"
#include "ops/softmax_attention/kernels/causal/tile_io.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

inline constexpr int kDirectKeys      = 32;
inline constexpr int kDirectQStride   = kCausalHeadDim + 8;
inline constexpr int kDirectPStride   = kDirectKeys + 8;
inline constexpr int kStagedKeyStride = kCausalHeadDim;

// Zero-conflict SMEM chunk bijection for kStagedKeyStride=256 (32 x 16B chunks per key).
// Guarantees qw_max=1 (zero bank conflicts) across K reads, V reads, and commit STS.128.
__device__ __forceinline__ int staged_kv_chunk(int row, int c) {
    const int c_swiz = ((c & 3) << 3) | ((c >> 2) ^ ((c & 1) | ((c & 2) << 1)));
    return c_swiz ^ (row & 7);
}

__host__ __device__ constexpr std::size_t direct_i4_smem_bytes(int tiles) {
    return static_cast<std::size_t>(tiles) * (8 * kDirectQStride + 8 * kDirectPStride) *
           sizeof(half);
}

__host__ __device__ constexpr std::size_t staged_i4_smem_bytes(int tiles) {
    return (static_cast<std::size_t>(tiles) * 8 * kDirectQStride +
            static_cast<std::size_t>(kDirectKeys) * kStagedKeyStride +
            static_cast<std::size_t>(tiles) * 8 * kDirectPStride) *
           sizeof(half);
}

// Five and six row tiles (6-8 tokens on H24/Kv4) fit 2 CTAs/SM (~91.6 KB inside V100's 96 KB
// carve-out) with zero LUT SMEM and zero bank conflicts, overlapping K/V phases across CTAs.
template <int Tiles>
inline constexpr int kStagedI4MinBlocks = (Tiles <= 2) ? 3 : (Tiles <= 6) ? 2 : 1;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

__device__ __forceinline__ void direct_mma_row_row(float (&d)[8], unsigned a0, unsigned a1,
                                                   unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float direct_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float direct_max3(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
}

__device__ __forceinline__ float direct_sum3(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v + __shfl_xor_sync(0xffffffffu, v, 8);
}

__device__ __forceinline__ bool i4_scale_exceeds_fp16_safe(__half sc) {
    return (__half_as_ushort(sc) & 0x7fffu) > 0x7000u; // > 8192.0h (7 * sc > 57344)
}

__device__ __forceinline__ bool i4_scale_below_safe_down(__half sc) {
    const unsigned u = __half_as_ushort(sc) & 0x7fffu;
    return u != 0u && u < 0x1000u; // < 2^-11 (times 0.125h would leave FP16 normal range)
}

__device__ __forceinline__ double i4_dequant_like_hmma_f64(int code, __half sc) {
    const __half qh = __int2half_rn(code);
    if (i4_scale_exceeds_fp16_safe(sc)) {
        return static_cast<double>(__half2float(__hmul(qh, __hmul(sc, __ushort_as_half(0x3000u))))) *
               8.0;
    }
    return static_cast<double>(__half2float(__hmul(qh, sc)));
}

__device__ __noinline__ float direct_i4_qk_cold_fp32(
    const half* q_w, const std::uint8_t* k_pages, const __half* k_scale, std::int64_t record,
    int kvh, int off0, int k0, int window, int q_r, int local_k, float q_inv) {
    if (k0 + local_k >= window) return 0.0f;
    const int k_off          = off0 + local_k;
    const std::uint8_t* kptr = k_pages + kv::Int4G32Layout::code_offset(record, kvh, 0, k_off);
    const __half* kscp       = k_scale + kv::Int4G32Layout::scale_offset(record, kvh, 0, k_off);
    const half* qrow         = q_w + q_r * kDirectQStride;
    double dot               = 0.0;
    for (int d = 0; d < kCausalHeadDim; ++d) {
        dot = fma(static_cast<double>(__half2float(qrow[d])),
                  i4_dequant_like_hmma_f64(kv::extract_i4_code(kptr, d), kscp[d >> 5]), dot);
    }
    return static_cast<float>(dot * static_cast<double>(q_inv) * 0.5);
}

__device__ __noinline__ float direct_i4_pv_cold_fp32(
    const half* p_w, const std::uint8_t* v_pages, const __half* v_scale, std::int64_t record,
    int kvh, int off0, int k0, int max_pos, int window, int k_begin, int k_end, int p_r, int dim,
    float cur) {
    double acc = static_cast<double>(cur);
    for (int lk = k_begin; lk < k_end; ++lk) {
        const int key_pos = k0 + lk;
        if (key_pos > max_pos || key_pos >= window) continue;
        const float pv = __half2float(p_w[p_r * kDirectPStride + lk]);
        const std::uint8_t* vptr =
            v_pages + kv::Int4G32Layout::code_offset(record, kvh, 0, off0 + lk);
        const __half vsc =
            v_scale[kv::Int4G32Layout::scale_offset(record, kvh, dim >> 5, off0 + lk)];
        acc = fma(static_cast<double>(pv),
                  i4_dequant_like_hmma_f64(kv::extract_i4_code(vptr, dim), vsc), acc);
    }
    return static_cast<float>(acc);
}

__device__ __forceinline__ float warp_max_abs_f32(float v) {
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, step));
    return v;
}

template <typename Geometry>
__global__ void __launch_bounds__(32) causal_attention_direct_prepare_q_rht_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ valid_columns,
    half* __restrict__ out, float* __restrict__ q_inv_out, int tokens, float scale_natural) {
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.x);
    const int qh    = row % Geometry::QHeads;
    const int token = (row / Geometry::QHeads) % tokens;
    const int batch = (row / Geometry::QHeads) / tokens;
    half* dst       = out + static_cast<std::int64_t>(row) * kCausalHeadDim;
    if (valid_columns != nullptr && token >= valid_columns[batch]) {
#pragma unroll
        for (int p = 0; p < 8; ++p) dst[lane + 32 * p] = __ushort_as_half(0);
        if (lane == 0) q_inv_out[row] = 1.0f;
        return;
    }
    q += static_cast<std::int64_t>(kCausalHeadDim) * Geometry::QHeads *
         static_cast<std::int64_t>(batch) * tokens;
    float vals[8];
    float pre_max = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        vals[p] = __bfloat162float(q[causal_q_index<Geometry>(qh, lane + 32 * p, token)]);
        pre_max = fmaxf(pre_max, fabsf(vals[p]));
    }
    pre_max       = warp_max_abs_f32(pre_max);
    float inv_row = 1.0f;
    if (__builtin_expect(pre_max > 1.0e34f && isfinite(pre_max), false)) {
        constexpr float kPreDown = 1.0f / 65536.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) vals[p] *= kPreDown;
        inv_row = 65536.0f;
    } else if (__builtin_expect(pre_max > 0.0f && pre_max < 1.0e-30f, false)) {
        constexpr float kPreUp = 65536.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) vals[p] *= kPreUp;
        inv_row = 1.0f / 65536.0f;
    }
    kv::rht_d256_forward_inplace(vals, lane);
    float post_max    = 0.0f;
    float post_min_nz = 3.4028234e38f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        vals[p] *= scale_natural;
        const float av = fabsf(vals[p]);
        post_max       = fmaxf(post_max, av);
        if (av > 0.0f) post_min_nz = fminf(post_min_nz, av);
    }
    post_max = warp_max_abs_f32(post_max);
#pragma unroll
    for (int step = 16; step > 0; step >>= 1)
        post_min_nz = fminf(post_min_nz, __shfl_xor_sync(0xffffffffu, post_min_nz, step));
    float q_sc = 1.0f;
    if (__builtin_expect(post_max > 0.0f && isfinite(post_max) &&
                             (post_max > 16384.0f || post_min_nz < (1.0f / 4096.0f)),
                         false)) {
        const int exp    = static_cast<int>((__float_as_uint(post_max) >> 23) & 0xffu) - 127;
        const int target = (post_max > 16384.0f) ? 8 : 14;
        const int shift  = max(-125, min(120, target - exp));
        q_sc             = __uint_as_float(static_cast<unsigned>(127 + shift) << 23);
        inv_row *= __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    }
    if (lane == 0) q_inv_out[row] = inv_row;
#pragma unroll
    for (int p = 0; p < 8; ++p) dst[lane + 32 * p] = __float2half_rn(vals[p] * q_sc);
}

template <typename Geometry>
__device__ __forceinline__ void direct_fill_q_rows(const half* q_prepared, half* q_s, int kvh,
                                                   int row0, int rows, int lane) {
    constexpr int G = Geometry::GroupSize;
    for (int rr = 0; rr < 8; ++rr) {
        const int row = row0 + rr;
        uint4 value   = make_uint4(0, 0, 0, 0);
        if (row < rows) {
            value = __ldg(reinterpret_cast<const uint4*>(
                q_prepared +
                (static_cast<std::int64_t>(row / G) * Geometry::QHeads + kvh * G + row % G) *
                    kCausalHeadDim +
                lane * 8));
        }
        *reinterpret_cast<uint4*>(q_s + row * kDirectQStride + lane * 8) = value;
    }
    __syncwarp();
}

__device__ __forceinline__ void direct_softmax_step(float (&s)[8], float (&o)[8][8], float& m_lo,
                                                    float& m_hi, float& l_lo, float& l_hi,
                                                    bool masked, int key0, int pos_lo, int pos_hi) {
    constexpr float kNegInf = -INFINITY;
    constexpr unsigned Full = 0xffffffffu;
    if (masked) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key     = key0 + (i & 1) + ((i >> 2) << 4);
            const int row_pos = (i & 2) ? pos_hi : pos_lo;
            s[i]              = key <= row_pos ? s[i] : kNegInf;
        }
    }
    const float mx_lo = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5]));
    const float mx_hi = fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7]));
    constexpr float kTwoLog2E = 2.0f * common::kLog2E;
    if (__any_sync(Full, mx_lo > m_lo + 2.75f || mx_hi > m_hi + 2.75f)) {
        const float new_lo = fmaxf(m_lo, direct_max3(mx_lo));
        const float new_hi = fmaxf(m_hi, direct_max3(mx_hi));
        const float alpha_lo =
            new_lo == kNegInf ? 1.0f : direct_ex2((m_lo - new_lo) * kTwoLog2E);
        const float alpha_hi =
            new_hi == kNegInf ? 1.0f : direct_ex2((m_hi - new_hi) * kTwoLog2E);
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;
#pragma unroll
        for (int cb = 0; cb < 8; ++cb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) o[cb][i] *= (i & 2) ? alpha_hi : alpha_lo;
        }
        m_lo = new_lo;
        m_hi = new_hi;
    }
    const float base_lo = m_lo == kNegInf ? 0.0f : m_lo;
    const float base_hi = m_hi == kNegInf ? 0.0f : m_hi;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[i] = direct_ex2((s[i] - ((i & 2) ? base_hi : base_lo)) * kTwoLog2E);
        if (i & 2)
            l_hi += s[i];
        else
            l_lo += s[i];
    }
}

template <typename Geometry>
__device__ __forceinline__ void direct_write_partials(const float (&o)[8][8], float m_lo,
                                                      float m_hi, float l_lo, float l_hi, int kvh,
                                                      int split, int row0, int rows, int tokens,
                                                      int lane, float* partial_acc,
                                                      float* partial_m, float* partial_l) {
    constexpr int G    = Geometry::GroupSize;
    const int qp       = (lane >> 2) & 3;
    const int c_row_lo = (((lane >> 4) & 1) << 2) | (lane & 1);
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const int row = row0 + ((i & 2) | c_row_lo);
        if (row >= rows) continue;
        const int token = row / G;
        const int qh    = kvh * G + row % G;
#pragma unroll
        for (int cb = 0; cb < 8; ++cb) {
            const int dim = (cb >> 2) * 128 + (qp + 4 * (i >> 2)) * 16 + (cb & 3) * 4 +
                            (((lane >> 1) & 1) << 1);
            *reinterpret_cast<float2*>(
                partial_acc + causal_partial_index<Geometry>(qh, dim, token, split, tokens)) =
                make_float2(o[cb][i], o[cb][i + 1]);
        }
    }
    if ((lane & 14) == 0) {
        const int row_lo = row0 + c_row_lo;
        const int row_hi = row_lo + 2;
        if (row_lo < rows) {
            const auto idx =
                causal_stat_index<Geometry>(kvh * G + row_lo % G, row_lo / G, split, tokens);
            partial_m[idx] = l_lo > 0.0f ? m_lo : -CUDART_INF_F;
            partial_l[idx] = l_lo;
        }
        if (row_hi < rows) {
            const auto idx =
                causal_stat_index<Geometry>(kvh * G + row_hi % G, row_hi / G, split, tokens);
            partial_m[idx] = l_hi > 0.0f ? m_hi : -CUDART_INF_F;
            partial_l[idx] = l_hi;
        }
    }
}

template <typename Geometry, bool MultiBatch, bool Masked>
__global__ void __launch_bounds__(32) causal_attention_direct_i4_kernel(
    const half* __restrict__ q_prepared, const float* __restrict__ q_inv_scales,
    const std::int32_t* __restrict__ pos, const std::uint8_t* __restrict__ k_pages,
    const std::uint8_t* __restrict__ v_pages, const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale, const std::int64_t* __restrict__ block_tables,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
    std::int32_t table_stride, int tokens, std::int32_t logical_capacity,
    CausalKvPartition partition, float* __restrict__ partial_acc, float* __restrict__ partial_m,
    float* __restrict__ partial_l) {
    constexpr int D         = kCausalHeadDim;
    constexpr int G         = Geometry::GroupSize;
    constexpr float kNegInf = -INFINITY;
    constexpr unsigned Full = 0xffffffffu;

    extern __shared__ __align__(16) unsigned char direct_smem[];
    half* q_s = reinterpret_cast<half*>(direct_smem);
    half* p_w = q_s + 8 * kDirectQStride;

    CausalProducerSplit assignment{MultiBatch ? static_cast<int>(blockIdx.z) : 0,
                                   static_cast<int>(blockIdx.y),
                                   {0, -1, 0}};
    if constexpr (MultiBatch) {
        assignment = causal_producer_split<MultiBatch, Masked, false>(
            partition, pos, valid_columns, tokens, logical_capacity);
        if (assignment.batch < 0) return;
    }

    const int kvh   = static_cast<int>(blockIdx.x);
    const int batch = MultiBatch ? assignment.batch : 0;
    const int split = MultiBatch ? assignment.split : static_cast<int>(blockIdx.y);
    const int lane  = static_cast<int>(threadIdx.x);
    const int rows  = tokens * G;

    int valid_tokens = tokens;
    if constexpr (Masked) {
        const int vc = valid_columns[batch];
        valid_tokens = vc <= 0 ? 0 : (vc < tokens ? vc : tokens);
    }
    if (valid_tokens == 0) return;

    pos += static_cast<std::int64_t>(batch) * tokens;
    q_prepared += static_cast<std::int64_t>(batch) * tokens * Geometry::QHeads * D;
    q_inv_scales += static_cast<std::int64_t>(batch) * tokens * Geometry::QHeads;
    if constexpr (MultiBatch) {
        const std::int64_t stat_row =
            static_cast<std::int64_t>(assignment.slots.offset) * Geometry::QHeads * tokens;
        partial_acc += stat_row * D;
        partial_m += stat_row;
        partial_l += stat_row;
    }

    int window = assignment.slots.window;
    int active = assignment.slots.count;
    if (active < 0) {
        const int first_pos = pos[0];
        const int last_pos  = pos[valid_tokens - 1];
        if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) return;
        window = last_pos + 1;
        active = partition.active(window);
    }
    if (split >= active) return;

    const int logical_tiles = common::div_up(window, kDirectKeys);
    const int begin         = (split * logical_tiles / active) * kDirectKeys;
    const int end           = min(((split + 1) * logical_tiles / active) * kDirectKeys, window);

    const std::int64_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows == nullptr ? 0 : table_rows[batch]) * table_stride;

    const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qp       = (lane >> 2) & 3;
    const int hi       = (lane >> 4) & 1;
    const int c_row_lo = (hi << 2) | (lane & 1);
    const int row_lo   = c_row_lo;
    const int row_hi   = row_lo + 2;
    const int pos_lo     = row_lo < valid_tokens * G ? pos[row_lo / G] : -1;
    const int pos_hi     = row_hi < valid_tokens * G ? pos[row_hi / G] : -1;
    const float q_inv_lo = row_lo < rows
                               ? q_inv_scales[(row_lo / G) * Geometry::QHeads + kvh * G + row_lo % G]
                               : 1.0f;
    const float q_inv_hi = row_hi < rows
                               ? q_inv_scales[(row_hi / G) * Geometry::QHeads + kvh * G + row_hi % G]
                               : 1.0f;

    float o[8][8];
#pragma unroll
    for (int cb = 0; cb < 8; ++cb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[cb][i] = 0.0f;
    }
    float m_lo = kNegInf, m_hi = kNegInf, l_lo = 0.0f, l_hi = 0.0f;

    if (begin < end) {
        direct_fill_q_rows<Geometry>(q_prepared, q_s, kvh, 0, rows, lane);

        int warp_min = lane < 8 ? (lane < valid_tokens * G ? pos[lane / G] : -1) : 0x7fffffff;
        int max_pos  = lane < valid_tokens ? pos[lane] : -1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            warp_min = min(warp_min, __shfl_xor_sync(Full, warp_min, off));
            max_pos  = max(max_pos, __shfl_xor_sync(Full, max_pos, off));
        }

        const int b_sel  = qp * 4 + (lane & 3) + hi * 16;
        const int c_sel  = qp * 4 + (((lane >> 1) & 1) << 1);
        const int v_dim  = (qp + 4 * hi) * 16;
        const half* qrow = q_s + r * kDirectQStride;
        const half* prow = p_w + r * kDirectPStride;

        for (int k0 = begin; k0 < end; k0 += kDirectKeys) {
            const std::int64_t record = block_table[k0 >> kv::kPageShift];
            const int off0            = k0 & kv::kPageMask;

            const int k_off           = off0 + b_sel;
            const bool live_k         = (k0 + b_sel) < window;
            const std::uint8_t* kptr  = k_pages + kv::Int4G32Layout::code_offset(record, kvh, 0, k_off);
            const uint4 k_sc =
                live_k ? __ldg(reinterpret_cast<const uint4*>(
                             k_scale + kv::Int4G32Layout::scale_offset(record, kvh, 0, k_off)))
                       : make_uint4(0, 0, 0, 0);
            bool k_huge_lane = false;
            bool k_tiny_lane = false;
            if (live_k) {
                const half* ksc_h = reinterpret_cast<const half*>(&k_sc);
#pragma unroll
                for (int grp = 0; grp < 8; ++grp) {
                    k_huge_lane |= i4_scale_exceeds_fp16_safe(ksc_h[grp]);
                    k_tiny_lane |= i4_scale_below_safe_down(ksc_h[grp]);
                }
            }
            const bool k_huge  = __any_sync(Full, k_huge_lane);
            const bool k_mixed = k_huge && __any_sync(Full, k_tiny_lane);
            const half k_down  = __ushort_as_half(0x3000u); // 0.125h

            float s[8]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (__builtin_expect(k_mixed, false)) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q_r     = (i & 2) | c_row_lo;
                    const int local_k = c_sel + (i & 1) + ((i >> 2) << 4);
                    s[i]              = direct_i4_qk_cold_fp32(
                        q_s, k_pages, k_scale, record, kvh, off0, k0, window, q_r, local_k,
                        (i & 2) ? q_inv_hi : q_inv_lo);
                }
            } else {
                float s2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int half_k = 0; half_k < 2; ++half_k) {
                    uint4 codes[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        codes[j] =
                            __ldg(reinterpret_cast<const uint4*>(kptr + (half_k * 4 + j) * 16));
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int grp = half_k * 4 + j;
                        half sc       = reinterpret_cast<const half*>(&k_sc)[grp];
                        if (__builtin_expect(k_huge, false)) sc = __hmul(sc, k_down);
                        {
                            const int c = grp * 2;
                            uint4 lo, hi16;
                            kv::direct_dequant16_i4(make_uint2(codes[j].x, codes[j].y), sc, lo,
                                                    hi16);
                            const uint4 a0 = *reinterpret_cast<const uint4*>(qrow + c * 16);
                            const uint4 a1 = *reinterpret_cast<const uint4*>(qrow + c * 16 + 8);
                            volta_qpn_mma(s, a0.x, a0.y, lo.x, lo.y);
                            volta_qpn_mma(s2, a0.z, a0.w, lo.z, lo.w);
                            volta_qpn_mma(s, a1.x, a1.y, hi16.x, hi16.y);
                            volta_qpn_mma(s2, a1.z, a1.w, hi16.z, hi16.w);
                        }
                        {
                            const int c = grp * 2 + 1;
                            uint4 lo, hi16;
                            kv::direct_dequant16_i4(make_uint2(codes[j].z, codes[j].w), sc, lo,
                                                    hi16);
                            const uint4 a0 = *reinterpret_cast<const uint4*>(qrow + c * 16);
                            const uint4 a1 = *reinterpret_cast<const uint4*>(qrow + c * 16 + 8);
                            volta_qpn_mma(s, a0.x, a0.y, lo.x, lo.y);
                            volta_qpn_mma(s2, a0.z, a0.w, lo.z, lo.w);
                            volta_qpn_mma(s, a1.x, a1.y, hi16.x, hi16.y);
                            volta_qpn_mma(s2, a1.z, a1.w, hi16.z, hi16.w);
                        }
                    }
                }
                const float k_mult_lo = q_inv_lo * (k_huge ? 4.0f : 0.5f);
                const float k_mult_hi = q_inv_hi * (k_huge ? 4.0f : 0.5f);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    s[i] = (s[i] + s2[i]) * ((i & 2) ? k_mult_hi : k_mult_lo);
            }

            const bool masked = k0 + kDirectKeys - 1 > warp_min;
            direct_softmax_step(s, o, m_lo, m_hi, l_lo, l_hi, masked, k0 + c_sel, pos_lo, pos_hi);
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int row = (i & 2) | c_row_lo;
                const int col = c_sel + ((i >> 2) << 4);
                *reinterpret_cast<half2*>(p_w + row * kDirectPStride + col) =
                    __floats2half2_rn(s[i], s[i + 1]);
            }
            __syncwarp();
            uint4 pa[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) pa[j] = *reinterpret_cast<const uint4*>(prow + j * 8);
            __syncwarp();

            bool warp_mixed_v = false;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int key_pos = k0 + ks * 4 + (lane & 3);
                const int v_off   = off0 + ks * 4 + (lane & 3);
                const bool live_v = key_pos <= max_pos && key_pos < window;
                const unsigned a0 = (ks & 1) ? pa[ks >> 1].z : pa[ks >> 1].x;
                const unsigned a1 = (ks & 1) ? pa[ks >> 1].w : pa[ks >> 1].y;
#pragma unroll
                for (int cp = 0; cp < 2; ++cp) {
                    const int dim = v_dim + cp * 128;
                    const uint2 vc = __ldg(reinterpret_cast<const uint2*>(
                        v_pages + kv::Int4G32Layout::code_offset(record, kvh, dim, v_off)));
                    half vsc =
                        live_v ? v_scale[kv::Int4G32Layout::scale_offset(record, kvh, dim >> 5, v_off)]
                               : __ushort_as_half(0);
                    const bool v_huge =
                        __any_sync(Full, live_v && i4_scale_exceeds_fp16_safe(vsc));
                    const bool v_mixed =
                        v_huge && __any_sync(Full, live_v && i4_scale_below_safe_down(vsc));
                    if (__builtin_expect(v_mixed, false)) {
                        warp_mixed_v = true;
#pragma unroll
                        for (int c4 = 0; c4 < 4; ++c4) {
                            const int cb = cp * 4 + c4;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int p_r = (i & 2) | c_row_lo;
                                const int odim =
                                    (cb >> 2) * 128 + (qp + 4 * (i >> 2)) * 16 + (cb & 3) * 4 +
                                    (((lane >> 1) & 1) << 1) + (i & 1);
                                o[cb][i] = direct_i4_pv_cold_fp32(
                                    p_w, v_pages, v_scale, record, kvh, off0, k0, max_pos, window,
                                    ks * 4, ks * 4 + 4, p_r, odim, o[cb][i]);
                            }
                        }
                    } else {
                        if (__builtin_expect(v_huge, false)) {
                            vsc = __hmul(vsc, k_down);
#pragma unroll
                            for (int c4 = 0; c4 < 4; ++c4)
#pragma unroll
                                for (int i = 0; i < 8; ++i) o[cp * 4 + c4][i] *= 0.125f;
                        }
                        uint4 lo, hi16;
                        kv::direct_dequant16_i4(vc, vsc, lo, hi16);
                        direct_mma_row_row(o[cp * 4 + 0], a0, a1, lo.x, lo.y);
                        direct_mma_row_row(o[cp * 4 + 1], a0, a1, lo.z, lo.w);
                        direct_mma_row_row(o[cp * 4 + 2], a0, a1, hi16.x, hi16.y);
                        direct_mma_row_row(o[cp * 4 + 3], a0, a1, hi16.z, hi16.w);
                        if (__builtin_expect(v_huge, false)) {
#pragma unroll
                            for (int c4 = 0; c4 < 4; ++c4)
#pragma unroll
                                for (int i = 0; i < 8; ++i) o[cp * 4 + c4][i] *= 8.0f;
                        }
                    }
                }
            }
            if (__builtin_expect(warp_mixed_v, false)) __syncwarp();
        }
        l_lo = direct_sum3(l_lo);
        l_hi = direct_sum3(l_hi);
    }

    direct_write_partials<Geometry>(o, m_lo, m_hi, l_lo, l_hi, kvh, split, 0, rows, tokens, lane,
                                    partial_acc, partial_m, partial_l);
}

template <typename Geometry, int Tiles, bool MultiBatch, bool Masked>
__global__ void __launch_bounds__(Tiles * 32, kStagedI4MinBlocks<Tiles>)
    causal_attention_staged_i4_kernel(
        const half* __restrict__ q_prepared, const float* __restrict__ q_inv_scales,
        const std::int32_t* __restrict__ pos, const std::uint8_t* __restrict__ k_pages,
        const std::uint8_t* __restrict__ v_pages, const __half* __restrict__ k_scale,
        const __half* __restrict__ v_scale, const std::int64_t* __restrict__ block_tables,
        const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
        std::int32_t table_stride, int tokens, std::int32_t logical_capacity,
        CausalKvPartition partition, float* __restrict__ partial_acc, float* __restrict__ partial_m,
        float* __restrict__ partial_l) {
    constexpr int D         = kCausalHeadDim;
    constexpr int G         = Geometry::GroupSize;
    constexpr int Warps     = Tiles;
    constexpr float kNegInf = -INFINITY;
    constexpr unsigned Full = 0xffffffffu;

    extern __shared__ __align__(16) unsigned char staged_smem[];
    half* q_s  = reinterpret_cast<half*>(staged_smem);
    half* kv_s = q_s + Tiles * 8 * kDirectQStride;
    half* p_s  = kv_s + kDirectKeys * kStagedKeyStride;

    CausalProducerSplit assignment{MultiBatch ? static_cast<int>(blockIdx.z) : 0,
                                   static_cast<int>(blockIdx.y),
                                   {0, -1, 0}};
    if constexpr (MultiBatch) {
        assignment = causal_producer_split<MultiBatch, Masked, false>(
            partition, pos, valid_columns, tokens, logical_capacity);
        if (assignment.batch < 0) return;
    }

    const int kvh   = static_cast<int>(blockIdx.x);
    const int batch = MultiBatch ? assignment.batch : 0;
    const int split = MultiBatch ? assignment.split : static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int rows  = tokens * G;
    const int row0  = warp * 8;

    int valid_tokens = tokens;
    if constexpr (Masked) {
        const int vc = valid_columns[batch];
        valid_tokens = vc <= 0 ? 0 : (vc < tokens ? vc : tokens);
    }
    if (valid_tokens == 0) return;

    pos += static_cast<std::int64_t>(batch) * tokens;
    q_prepared += static_cast<std::int64_t>(batch) * tokens * Geometry::QHeads * D;
    q_inv_scales += static_cast<std::int64_t>(batch) * tokens * Geometry::QHeads;
    if constexpr (MultiBatch) {
        const std::int64_t stat_row =
            static_cast<std::int64_t>(assignment.slots.offset) * Geometry::QHeads * tokens;
        partial_acc += stat_row * D;
        partial_m += stat_row;
        partial_l += stat_row;
    }

    int window = assignment.slots.window;
    int active = assignment.slots.count;
    if (active < 0) {
        const int first_pos = pos[0];
        const int last_pos  = pos[valid_tokens - 1];
        if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) return;
        window = last_pos + 1;
        active = partition.active(window);
    }
    if (split >= active) return;

    const int logical_tiles = common::div_up(window, kDirectKeys);
    const int begin         = (split * logical_tiles / active) * kDirectKeys;
    const int end           = min(((split + 1) * logical_tiles / active) * kDirectKeys, window);

    const std::int64_t* block_table =
        block_tables +
        static_cast<std::int64_t>(table_rows == nullptr ? 0 : table_rows[batch]) * table_stride;

    const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qp       = (lane >> 2) & 3;
    const int hi       = (lane >> 4) & 1;
    const int c_row_lo = (hi << 2) | (lane & 1);
    const int row_lo   = row0 + c_row_lo;
    const int row_hi   = row_lo + 2;
    const int pos_lo     = row_lo < valid_tokens * G ? pos[row_lo / G] : -1;
    const int pos_hi     = row_hi < valid_tokens * G ? pos[row_hi / G] : -1;
    const float q_inv_lo = row_lo < rows
                               ? q_inv_scales[(row_lo / G) * Geometry::QHeads + kvh * G + row_lo % G]
                               : 1.0f;
    const float q_inv_hi = row_hi < rows
                               ? q_inv_scales[(row_hi / G) * Geometry::QHeads + kvh * G + row_hi % G]
                               : 1.0f;

    float o[8][8];
#pragma unroll
    for (int cb = 0; cb < 8; ++cb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[cb][i] = 0.0f;
    }
    float m_lo = kNegInf, m_hi = kNegInf, l_lo = 0.0f, l_hi = 0.0f;

    if (begin < end) {
        direct_fill_q_rows<Geometry>(q_prepared, q_s, kvh, row0, rows, lane);

        int warp_min =
            lane < 8 ? (row0 + lane < valid_tokens * G ? pos[(row0 + lane) / G] : -1) : 0x7fffffff;
        int max_pos = lane < valid_tokens ? pos[lane] : -1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            warp_min = min(warp_min, __shfl_xor_sync(Full, warp_min, off));
            max_pos  = max(max_pos, __shfl_xor_sync(Full, max_pos, off));
        }

        const int b_sel  = qp * 4 + (lane & 3) + hi * 16;
        const int c_sel  = qp * 4 + (((lane >> 1) & 1) << 1);
        const int v_c0   = (qp + 4 * hi) * 2;
        const half* qrow = q_s + (row0 + r) * kDirectQStride;
        half* p_w        = p_s + row0 * kDirectPStride;
        const half* prow = p_w + r * kDirectPStride;
        const half* krow = kv_s + b_sel * kStagedKeyStride;

        // Precompute loop-invariant swizzled 16-byte chunk offsets for V reads (ks parity 0/1).
        int v_off_lo[2][2], v_off_hi[2][2];
#pragma unroll
        for (int par = 0; par < 2; ++par) {
            const int vrow_id = (par << 2) | (lane & 3);
#pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                v_off_lo[par][cp] = staged_kv_chunk(vrow_id, v_c0 + cp * 16) * 8;
                v_off_hi[par][cp] = staged_kv_chunk(vrow_id, v_c0 + cp * 16 + 1) * 8;
            }
        }

        // Full 32-element INT4 groups: 32 keys * 8 groups = 256 groups of 16B (uint4) + 1 FP16 scale.
        constexpr int kGroups = kDirectKeys * kv::kInt4Groups;
        constexpr int kMine   = (kGroups + Warps * 32 - 1) / (Warps * 32);
        uint4 codes[kMine];
        half code_scale[kMine];

        auto fetch = [&](const std::uint8_t* pages, const __half* scales, std::int64_t record,
                         int off0) {
#pragma unroll
            for (int j = 0; j < kMine; ++j) {
                const int g = tid + j * Warps * 32;
                if (g < kGroups) {
                    const int key = g >> 3;
                    const int grp = g & 7;
                    codes[j]      = __ldg(reinterpret_cast<const uint4*>(
                        pages + kv::Int4G32Layout::code_offset(record, kvh, grp * 32, off0 + key)));
                    code_scale[j] =
                        scales[kv::Int4G32Layout::scale_offset(record, kvh, grp, off0 + key)];
                }
            }
        };
        auto commit = [&](int k0, bool mask_v, bool scale_down) -> unsigned {
            unsigned flags = 0u;
#pragma unroll
            for (int j = 0; j < kMine; ++j) {
                const int g = tid + j * Warps * 32;
                if (g < kGroups) {
                    const int key   = g >> 3;
                    const int grp   = g & 7;
                    half sc         = code_scale[j];
                    const bool live = mask_v ? (k0 + key <= max_pos && k0 + key < window)
                                             : (k0 + key < window);
                    if (!live) {
                        sc = __ushort_as_half(0);
                    } else if (scale_down) {
                        sc = __hmul(sc, __ushort_as_half(0x3000u));
                    } else {
                        if (__builtin_expect(i4_scale_exceeds_fp16_safe(sc), false)) flags |= 1u;
                        if (__builtin_expect(i4_scale_below_safe_down(sc), false)) flags |= 2u;
                    }
                    half* row_dst = kv_s + key * kStagedKeyStride;
                    uint4 lo0, hi0, lo1, hi16_1;
                    kv::direct_dequant16_i4(make_uint2(codes[j].x, codes[j].y), sc, lo0, hi0);
                    kv::direct_dequant16_i4(make_uint2(codes[j].z, codes[j].w), sc, lo1, hi16_1);
                    const int cbase = grp * 4;
                    *reinterpret_cast<uint4*>(row_dst + staged_kv_chunk(key, cbase + 0) * 8) = lo0;
                    *reinterpret_cast<uint4*>(row_dst + staged_kv_chunk(key, cbase + 1) * 8) = hi0;
                    *reinterpret_cast<uint4*>(row_dst + staged_kv_chunk(key, cbase + 2) * 8) = lo1;
                    *reinterpret_cast<uint4*>(row_dst + staged_kv_chunk(key, cbase + 3) * 8) = hi16_1;
                }
            }
            return flags;
        };

        fetch(k_pages, k_scale, block_table[begin >> kv::kPageShift], begin & kv::kPageMask);
        for (int k0 = begin; k0 < end; k0 += kDirectKeys) {
            const std::int64_t record = block_table[k0 >> kv::kPageShift];
            const int off0            = k0 & kv::kPageMask;

            const unsigned k_flags = commit(k0, false, false);
            const bool k_huge      = __syncthreads_or(k_flags & 1u) != 0;
            const bool k_mixed     = k_huge && (__syncthreads_or(k_flags & 2u) != 0);
            if (__builtin_expect(k_huge && !k_mixed, false)) {
                commit(k0, false, true);
                __syncthreads();
            }
            fetch(v_pages, v_scale, record, off0);

            float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (__builtin_expect(k_mixed, false)) {
                const half* q_w = q_s + warp * 8 * kDirectQStride;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q_r     = (i & 2) | c_row_lo;
                    const int local_k = c_sel + (i & 1) + ((i >> 2) << 4);
                    s[i]              = direct_i4_qk_cold_fp32(
                        q_w, k_pages, k_scale, record, kvh, off0, k0, window, q_r, local_k,
                        (i & 2) ? q_inv_hi : q_inv_lo);
                }
            } else {
                float s2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint4 lo =
                        *reinterpret_cast<const uint4*>(krow + staged_kv_chunk(b_sel, c * 2) * 8);
                    const uint4 hi16 = *reinterpret_cast<const uint4*>(
                        krow + staged_kv_chunk(b_sel, c * 2 + 1) * 8);
                    const uint4 a0 = *reinterpret_cast<const uint4*>(qrow + c * 16);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(qrow + c * 16 + 8);
                    volta_qpn_mma(s, a0.x, a0.y, lo.x, lo.y);
                    volta_qpn_mma(s2, a0.z, a0.w, lo.z, lo.w);
                    volta_qpn_mma(s, a1.x, a1.y, hi16.x, hi16.y);
                    volta_qpn_mma(s2, a1.z, a1.w, hi16.z, hi16.w);
                }
                const float k_mult_lo = q_inv_lo * (k_huge ? 4.0f : 0.5f);
                const float k_mult_hi = q_inv_hi * (k_huge ? 4.0f : 0.5f);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    s[i] = (s[i] + s2[i]) * ((i & 2) ? k_mult_hi : k_mult_lo);
            }

            const bool masked = k0 + kDirectKeys - 1 > warp_min;
            direct_softmax_step(s, o, m_lo, m_hi, l_lo, l_hi, masked, k0 + c_sel, pos_lo, pos_hi);
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int row = (i & 2) | c_row_lo;
                const int col = c_sel + ((i >> 2) << 4);
                *reinterpret_cast<half2*>(p_w + row * kDirectPStride + col) =
                    __floats2half2_rn(s[i], s[i + 1]);
            }
            __syncthreads();
            uint4 pa[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) pa[j] = *reinterpret_cast<const uint4*>(prow + j * 8);

            const unsigned v_flags = commit(k0, true, false);
            const bool v_huge      = __syncthreads_or(v_flags & 1u) != 0;
            const bool v_mixed     = v_huge && (__syncthreads_or(v_flags & 2u) != 0);
            if (__builtin_expect(v_huge && !v_mixed, false)) {
                commit(k0, true, true);
                __syncthreads();
#pragma unroll
                for (int cb = 0; cb < 8; ++cb)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[cb][i] *= 0.125f;
            }
            if (k0 + kDirectKeys < end) {
                const int next = k0 + kDirectKeys;
                fetch(k_pages, k_scale, block_table[next >> kv::kPageShift],
                      next & kv::kPageMask);
            }

            if (__builtin_expect(v_mixed, false)) {
#pragma unroll
                for (int cb = 0; cb < 8; ++cb) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int p_r = (i & 2) | c_row_lo;
                        const int odim =
                            (cb >> 2) * 128 + (qp + 4 * (i >> 2)) * 16 + (cb & 3) * 4 +
                            (((lane >> 1) & 1) << 1) + (i & 1);
                        o[cb][i] = direct_i4_pv_cold_fp32(p_w, v_pages, v_scale, record, kvh, off0,
                                                          k0, max_pos, window, 0, kDirectKeys, p_r,
                                                          odim, o[cb][i]);
                    }
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const half* vrow  = kv_s + (ks * 4 + (lane & 3)) * kStagedKeyStride;
                    const int par     = ks & 1;
                    const unsigned a0 = par ? pa[ks >> 1].z : pa[ks >> 1].x;
                    const unsigned a1 = par ? pa[ks >> 1].w : pa[ks >> 1].y;
#pragma unroll
                    for (int cp = 0; cp < 2; ++cp) {
                        const uint4 lo = *reinterpret_cast<const uint4*>(vrow + v_off_lo[par][cp]);
                        const uint4 hi16 =
                            *reinterpret_cast<const uint4*>(vrow + v_off_hi[par][cp]);
                        direct_mma_row_row(o[cp * 4 + 0], a0, a1, lo.x, lo.y);
                        direct_mma_row_row(o[cp * 4 + 1], a0, a1, lo.z, lo.w);
                        direct_mma_row_row(o[cp * 4 + 2], a0, a1, hi16.x, hi16.y);
                        direct_mma_row_row(o[cp * 4 + 3], a0, a1, hi16.z, hi16.w);
                    }
                }
                if (__builtin_expect(v_huge, false)) {
#pragma unroll
                    for (int cb = 0; cb < 8; ++cb)
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[cb][i] *= 8.0f;
                }
            }
            __syncthreads();
        }
        l_lo = direct_sum3(l_lo);
        l_hi = direct_sum3(l_hi);
    }

    direct_write_partials<Geometry>(o, m_lo, m_hi, l_lo, l_hi, kvh, split, row0, rows, tokens, lane,
                                    partial_acc, partial_m, partial_l);
}

template <class Geometry>
__device__ __forceinline__ float volta_i4_merge_half_statistics(
    const float* partial_m, const float* partial_l, int q_head, int token, int tokens, int splits,
    float* weights, float* warp_sums, float* scalars) {
    static_assert(CausalKvPartition::kMaxSplits <= 256);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto index   = causal_stat_index<Geometry>(q_head, token, tid, tokens);
    const float m      = tid < splits ? partial_m[index] : -CUDART_INF_F;
    const float warp_m = common::warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = common::warp_max(tid < 8 ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? partial_l[index] : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? expf((m - maximum) * 2.0f) : 0.0f;
    const float denominator = common::block_reduce_sum<256>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

// Half-natural log-sum-exp split-K merge + inverse RHT (256 threads/block, 1 block per (q_head, token)).
template <typename Geometry, bool MultiBatch, bool Masked>
__global__ __launch_bounds__(256) void volta_i4_merge_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, std::int32_t tokens, std::int32_t batch_size,
    std::int32_t logical_capacity, CausalKvPartition partition, __nv_bfloat16* __restrict__ out) {
    const int q_head      = static_cast<int>(blockIdx.x);
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid = static_cast<int>(threadIdx.x);
    if (q_head >= Geometry::QHeads || token >= tokens) return;
    if constexpr (MultiBatch) {
        if (batch >= batch_size) return;
    }
    int output_column = token;
    if constexpr (MultiBatch) output_column += batch * tokens;
    const int live_columns = Masked ? valid_columns[batch] : tokens;
    if constexpr (Masked) {
        if (token >= live_columns) {
            out[causal_q_index<Geometry>(q_head, tid, output_column)] = __float2bfloat16(0.0f);
            return;
        }
    }

    const auto slots =
        causal_merge_splits<MultiBatch, Masked>(partition, positions, valid_columns, tokens,
                                                live_columns, batch, batch_size, logical_capacity);
    if constexpr (MultiBatch) {
        const auto stat = static_cast<std::int64_t>(slots.offset) * Geometry::QHeads * tokens;
        partial_acc += stat * Geometry::kHeadDim;
        partial_m += stat;
        partial_l += stat;
    }
    const int active_splits = slots.count < 0 ? partition.active(slots.window) : slots.count;

    __shared__ float weights[256], warp_sums[8], scalars[2], normalized[256];
    const float head_l = volta_i4_merge_half_statistics<Geometry>(
        partial_m, partial_l, q_head, token, tokens, active_splits, weights, warp_sums, scalars);

    float numerator = 0.0f;
    for (int split = 0; split < active_splits; ++split) {
        if (weights[split] != 0.0f) {
            numerator +=
                partial_acc[causal_partial_index<Geometry>(q_head, tid, token, split, tokens)] *
                weights[split];
        }
    }
    normalized[tid] = (head_l > 0.0f && isfinite(head_l)) ? (numerator / head_l) : 0.0f;
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        float vals[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] = normalized[lane + 32 * r];
        kv::rht_d256_inverse_inplace(vals, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            out[causal_q_index<Geometry>(q_head, lane + 32 * r, output_column)] =
                __float2bfloat16_rn(vals[r]);
        }
    }
}

template <class Kernel>
void ensure_smem_for_context(Kernel kernel, int bytes, bool max_carveout) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    if (attr.maxDynamicSharedSizeBytes < bytes) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    }
    if (max_carveout) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }
}

template <typename Geometry>
void launch_geometry(const CausalAttentionOperands& p, Int4KvReadView cache,
                     CausalKvPartition partition, CausalPartialView partial, half* prepared_q,
                     cudaStream_t stream) {
    validate_quantized_causal_operands<Geometry>(p, cache);

    const std::size_t q_bytes =
        (volta_direct_i4_q_half_bytes(Geometry::QHeads, p.width, p.batch) + 255u) &
        ~std::size_t(255u);
    auto* q_inv_scales =
        reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(prepared_q) + q_bytes);

    causal_attention_direct_prepare_q_rht_kernel<Geometry>
        <<<static_cast<unsigned>(p.batch * p.width * Geometry::QHeads), 32, 0, stream>>>(
            p.q, cache.valid_columns, prepared_q, q_inv_scales, p.width, p.scale);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid(Geometry::KVHeads, partition.capacity, p.batch);
    const dim3 merge_grid(Geometry::QHeads, 1, p.batch * p.width);
    const int tiles   = (p.width * Geometry::GroupSize + 7) / 8;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        if (tiles == 1) {
            constexpr auto kernel =
                causal_attention_direct_i4_kernel<Geometry, MultiBatch, Masked>;
            const int smem = static_cast<int>(direct_i4_smem_bytes(1));
            ensure_smem_for_context(kernel, smem, false);
            kernel<<<grid, 32, smem, stream>>>(
                prepared_q, q_inv_scales, p.positions, cache.keys, cache.values, cache.key_scales,
                cache.value_scales, cache.tables, cache.valid_columns, cache.table_rows,
                cache.table_stride, p.width, p.visible_capacity, partition, partial.acc,
                partial.maximum, partial.sum);
        } else {
            switch (tiles) {
#define NINFER_LAUNCH_STAGED_I4(TILES)                                                             \
    case TILES: {                                                                                  \
        constexpr auto kernel =                                                                    \
            causal_attention_staged_i4_kernel<Geometry, TILES, MultiBatch, Masked>;                \
        const int smem = static_cast<int>(staged_i4_smem_bytes(TILES));                            \
        ensure_smem_for_context(kernel, smem, true);                                               \
        kernel<<<grid, TILES * 32, smem, stream>>>(                                                \
            prepared_q, q_inv_scales, p.positions, cache.keys, cache.values, cache.key_scales,     \
            cache.value_scales, cache.tables, cache.valid_columns, cache.table_rows,               \
            cache.table_stride, p.width, p.visible_capacity, partition, partial.acc,               \
            partial.maximum, partial.sum);                                                         \
    } break
                NINFER_LAUNCH_STAGED_I4(2);
                NINFER_LAUNCH_STAGED_I4(3);
                NINFER_LAUNCH_STAGED_I4(4);
                NINFER_LAUNCH_STAGED_I4(5);
                NINFER_LAUNCH_STAGED_I4(6);
                NINFER_LAUNCH_STAGED_I4(7);
                NINFER_LAUNCH_STAGED_I4(8);
#undef NINFER_LAUNCH_STAGED_I4
            default:
                throw std::invalid_argument("Volta direct INT4 attention: unsupported tile count");
            }
        }
        CUDA_CHECK(cudaGetLastError());
        volta_i4_merge_kernel<Geometry, MultiBatch, Masked><<<merge_grid, 256, 0, stream>>>(
            partial.acc, partial.maximum, partial.sum, p.positions, cache.valid_columns, p.width,
            p.batch, p.visible_capacity, partition, p.out);
        CUDA_CHECK(cudaGetLastError());
    };
    if (p.batch == 1) {
        if (cache.valid_columns)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    } else {
        if (cache.valid_columns)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    }
}

#endif

} // namespace

void volta_direct_i4_attention(const CausalAttentionOperands& p, Int4KvReadView cache,
                               CausalKvPartition partition, CausalPartialView partial,
                               half* prepared_q, cudaStream_t stream) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    if (p.query_heads == 24)
        launch_geometry<CausalD256H24Kv4>(p, cache, partition, partial, prepared_q, stream);
    else if (p.query_heads == 16)
        launch_geometry<CausalD256H16Kv2>(p, cache, partition, partial, prepared_q, stream);
    else
        throw std::invalid_argument("Volta direct INT4 attention: unsupported query head count");
#else
    (void)p;
    (void)cache;
    (void)partition;
    (void)partial;
    (void)prepared_q;
    (void)stream;
    throw std::runtime_error("Volta direct INT4 attention requires V100 (sm_70)");
#endif
}

} // namespace ninfer::ops::detail
