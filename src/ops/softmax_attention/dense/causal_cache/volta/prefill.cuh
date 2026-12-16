#pragma once
// Native Volta MMA fragment math adapted from ninfer-all; see third_party/volta/NOTICE.
#include "core/device.h"
#include "ops/kv_cache/kernels/hadamard.cuh"
#include "ops/kv_cache/v100/rht_int4.cuh"
#include "ops/softmax_attention/kernels/causal/operands.h"
#include <cmath>
#include <cstdint>

// Eight warps own 128 grouped query rows (16 rows x 256 dims per warp via 2x2
// HMMA tiles) and share 64 gathered K/V rows overlayed in 96 KB shared memory.
// P stays purely in registers via warp shuffles; Q/K/V use conflict-free XOR
// swizzles with STS.128 stores and full double-buffered register prefetch.
namespace ninfer::ops::detail::volta_prefill {
constexpr int kCausalHeadDim = 256;
constexpr int kWarps         = 8;
constexpr int kRows          = kWarps * 16;
constexpr int kBc            = 64;
constexpr int kThreads       = kWarps * 32;
constexpr int kSharedBytes   = (kRows * kCausalHeadDim + kBc * kCausalHeadDim) * 2;
static_assert(kSharedBytes == 96 * 1024);

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint4 lds128(std::uint32_t addr) {
    uint4 r;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "r"(addr));
    return r;
}

__device__ __forceinline__ uint2 lds64(std::uint32_t addr) {
    uint2 r;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(addr));
    return r;
}

__device__ __forceinline__ void sts128(std::uint32_t addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ int swiz_k8(int r, int col8) {
    return col8 ^ ((r & 3) | ((r >> 1) & 4));
}

template <bool RowB>
__device__ __forceinline__ void hmma(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                     unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (RowB) {
        asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
              "+f"(c[7])
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
        return;
    } else {
        asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
              "+f"(c[7])
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
        return;
    }
#endif
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
}

template <bool UseRht = false>
__global__ __launch_bounds__(kThreads, 1) void prefill_kernel(
    CausalAttentionOperands p, const half* __restrict__ keys, const half* __restrict__ values,
    const int* __restrict__ valid_columns, int* __restrict__ exceptional) {
    constexpr int D       = kCausalHeadDim;
    constexpr int group   = 6;
    constexpr int heads   = 24;
    constexpr int kvheads = 4;
    constexpr float Log2E = 1.4426950408889634074f;

    const auto* positions = p.positions;
    const int tokens      = p.width;
    const float scale     = p.scale;
    const float scale_l2  = scale * Log2E;

    extern __shared__ __align__(16) unsigned char shared[];
    half* qs_h                  = reinterpret_cast<half*>(shared);
    const std::uint32_t qs_base = smem_u32(shared);
    const std::uint32_t ks_base = qs_base + kRows * D * 2; // +64 KB, 32 KB overlay for K and V

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head = static_cast<int>(blockIdx.y);
    // Schedule the longest causal rows first; positions still determine every mask.
    const int row0  = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * kRows;
    const int valid = valid_columns ? valid_columns[0] : p.width;
    const int rows  = tokens * group;

    const auto q_index = [&](int row, int d) {
        return (std::int64_t(row / group) * heads + head * group + row % group) * D + d;
    };
    const auto pos_for = [&](int r) {
        return (r < rows && r / group < valid) ? positions[r / group] : -1;
    };

    // Each warp stages its own 16 query rows into XOR-swizzled FP16 shared memory.
    for (int i = 0; i < 16; ++i) {
        const int r     = warp * 16 + i;
        const int row   = row0 + r;
        const bool live = row < rows && row / group < valid;
        float q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            q[j] = live ? __bfloat162float(p.q[q_index(row, lane + 32 * j)]) : 0.f;
        if constexpr (UseRht) {
            kv::rht_d256_forward_inplace(q, lane);
        } else {
            kv::normalized_hadamard_d256_inplace(q, lane);
        }
        bool unsafe = false;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsafe |= !isfinite(q[j]) || fabsf(q[j]) > 65504.f;
            const int col8 = (lane >> 3) + 4 * j;
            qs_h[r * D + swiz_k8(r & 7, col8) * 8 + (lane & 7)] = __float2half_rn(q[j]);
        }
        if (__any_sync(0xffffffffu, unsafe) && lane == 0) atomicExch(exceptional, 1);
    }

    int window = 0;
    for (int t = row0 / group; t <= min(row0 + kRows - 1, rows - 1) / group; ++t)
        if (t < valid) window = max(window, positions[t] + 1);
    window = min(window, p.visible_capacity);

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int base_row = row0 + warp * 16 + lane_row;

    int min_pos, max_pos;
    {
        const int pa0 = pos_for(base_row);
        const int pb0 = pos_for(base_row + 2);
        const int pa1 = pos_for(base_row + 8);
        const int pb1 = pos_for(base_row + 10);
        min_pos       = min(min(pa0, pb0), min(pa1, pb1));
        max_pos       = max(max(pa0, pb0), max(pa1, pb1));
#pragma unroll
        for (int step = 16; step; step >>= 1) {
            min_pos = min(min_pos, __shfl_xor_sync(0xffffffffu, min_pos, step));
            max_pos = max(max_pos, __shfl_xor_sync(0xffffffffu, max_pos, step));
        }
    }

    const std::uint32_t qr0_base   = qs_base + (warp * 16 + a_row) * D * 2;
    const std::uint32_t q_swiz_xor = static_cast<std::uint32_t>((a_row & 3) | ((a_row >> 1) & 4)) * 16u;
    const int k_local              = qp * 8 + t + 4 * h;
    const std::uint32_t k0_base    = ks_base + k_local * D * 2;
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16u;

    const int v_sub               = (2 * qp + h) ^ (t & 1);
    const int v_flip              = (t & 2) ? 8 : 0;
    const std::uint32_t v_base_ev = ks_base + (t * D + (v_sub + v_flip) * 4) * 2;
    const std::uint32_t v_base_od = ks_base + (t * D + (v_sub + (8 - v_flip)) * 4) * 2;

    float m_a[2] = {-INFINITY, -INFINITY};
    float m_b[2] = {-INFINITY, -INFINITY};
    float l_a[2] = {0.f, 0.f};
    float l_b[2] = {0.f, 0.f};
    float acc[2][8][8];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[m][n][i] = 0.f;

    const int load_r               = tid >> 3;
    const int load_c               = tid & 7;
    const std::int64_t kv_stride_h = std::int64_t(kvheads) * D;

    const auto load_half = [&](const half* base, int k0, int it, uint4 (&dst)[4]) {
        const int r      = it * 32 + load_r;
        const int k      = k0 + r;
        const bool live  = k < window;
        const uint4* ptr = reinterpret_cast<const uint4*>(
            base + head * D + std::int64_t(live ? k : 0) * kv_stride_h);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[i] = live ? __ldg(ptr + i * 8 + load_c) : make_uint4(0, 0, 0, 0);
    };
    const auto store_k_half = [&](int it, const uint4 (&src)[4]) {
        const int r                 = it * 32 + load_r;
        const std::uint32_t row_adr = ks_base + r * D * 2;
        const std::uint32_t sw      = static_cast<std::uint32_t>((r & 3) | ((r >> 1) & 4)) * 16u;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            sts128(row_adr + ((static_cast<std::uint32_t>(i * 8 + load_c) * 16u) ^ sw), src[i]);
    };
    const auto store_v_half = [&](int it, const uint4 (&src)[4]) {
        const int r                 = it * 32 + load_r;
        const std::uint32_t row_adr = ks_base + r * D * 2;
        const std::uint32_t sw_u4   = (r & 2) ? 64u : 0u;
        const bool odd_r            = (r & 1) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t c0 = static_cast<std::uint32_t>(i * 8 + load_c) * 16u;
            const uint4 v          = src[i];
            const uint4 vs         = odd_r ? make_uint4(v.z, v.w, v.x, v.y) : v;
            sts128(row_adr + (c0 ^ sw_u4), vs);
        }
    };

    uint4 buf0[4], buf1[4];
    if (window > 0) {
        load_half(keys, 0, 0, buf0);
        load_half(keys, 0, 1, buf1);
    }

    for (int k0 = 0; k0 < window; k0 += kBc) {
        store_k_half(0, buf0);
        store_k_half(1, buf1);
        __syncthreads();
        load_half(values, k0, 0, buf0);
        load_half(values, k0, 1, buf1);

        unsigned p_reg[2][2][4];
        if (max_pos >= k0) {
            float s[2][2][8];
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int pi = 0; pi < 2; ++pi)
#pragma unroll
                    for (int i = 0; i < 8; ++i) s[m][pi][i] = 0.f;

            // S = Q K^T: constant-stride addressing over sub=0..7, b=0..3 (+0/+128/+256/+384).
#pragma unroll 2
            for (int sub = 0; sub < 8; ++sub) {
                const std::uint32_t q_off = (static_cast<std::uint32_t>(sub) * 16u) ^ q_swiz_xor;
                const std::uint32_t k_off = (static_cast<std::uint32_t>(sub) * 16u) ^ k_swiz_xor;
                const std::uint32_t qa0   = qr0_base + q_off;
                const std::uint32_t qa1   = qr0_base + 8 * D * 2 + q_off;
                const std::uint32_t ka0   = k0_base + k_off;
                const std::uint32_t ka1   = k0_base + 32 * D * 2 + k_off;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const std::uint32_t d = static_cast<std::uint32_t>(b) * 128u;
                    const uint4 q0        = lds128(qa0 + d);
                    const uint4 q1        = lds128(qa1 + d);
                    const uint4 k0v       = lds128(ka0 + d);
                    const uint4 k1v       = lds128(ka1 + d);
                    hmma<false>(s[0][0], q0.x, q0.y, k0v.x, k0v.y);
                    hmma<false>(s[1][0], q1.x, q1.y, k0v.x, k0v.y);
                    hmma<false>(s[0][1], q0.x, q0.y, k1v.x, k1v.y);
                    hmma<false>(s[1][1], q1.x, q1.y, k1v.x, k1v.y);

                    hmma<false>(s[0][0], q0.z, q0.w, k0v.z, k0v.w);
                    hmma<false>(s[1][0], q1.z, q1.w, k0v.z, k0v.w);
                    hmma<false>(s[0][1], q0.z, q0.w, k1v.z, k1v.w);
                    hmma<false>(s[1][1], q1.z, q1.w, k1v.z, k1v.w);
                }
            }

            const bool all_valid = (scale > 0.f) && (min_pos >= 0) &&
                                   (k0 + kBc - 1 <= min_pos) && (k0 + kBc <= window);
            if (all_valid) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float bm_a = -INFINITY, bm_b = -INFINITY;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            s[m][pi][i] *= scale_l2;
                            if (i & 2)
                                bm_b = fmaxf(bm_b, s[m][pi][i]);
                            else
                                bm_a = fmaxf(bm_a, s[m][pi][i]);
                        }
#pragma unroll
                    for (int mask = 2; mask <= 8; mask <<= 1) {
                        bm_a = fmaxf(bm_a, __shfl_xor_sync(0xffffffffu, bm_a, mask));
                        bm_b = fmaxf(bm_b, __shfl_xor_sync(0xffffffffu, bm_b, mask));
                    }
                    const float nm_a    = fmaxf(m_a[m], bm_a);
                    const float nm_b    = fmaxf(m_b[m], bm_b);
                    const float alpha_a = m_a[m] == -INFINITY ? 0.f : exp2_approx(m_a[m] - nm_a);
                    const float alpha_b = m_b[m] == -INFINITY ? 0.f : exp2_approx(m_b[m] - nm_b);
                    float bl_a = 0.f, bl_b = 0.f;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const int i      = g * 2;
                            const bool upper = (g & 1) != 0;
                            const float nm   = upper ? nm_b : nm_a;
                            const float p0   = exp2_approx(s[m][pi][i] - nm);
                            const float p1   = exp2_approx(s[m][pi][i + 1] - nm);
                            if (upper)
                                bl_b += p0 + p1;
                            else
                                bl_a += p0 + p1;
                            const half2 h2 = __floats2half2_rn(p0, p1);
                            p_reg[m][pi][g] = *reinterpret_cast<const unsigned*>(&h2);
                        }
                    }
#pragma unroll
                    for (int mask = 2; mask <= 8; mask <<= 1) {
                        bl_a += __shfl_xor_sync(0xffffffffu, bl_a, mask);
                        bl_b += __shfl_xor_sync(0xffffffffu, bl_b, mask);
                    }
                    l_a[m] = l_a[m] * alpha_a + bl_a;
                    l_b[m] = l_b[m] * alpha_b + bl_b;
                    m_a[m] = nm_a;
                    m_b[m] = nm_b;
#pragma unroll
                    for (int n = 0; n < 8; ++n)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[m][n][i] *= (i & 2) ? alpha_b : alpha_a;
                }
            } else {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int ra = base_row + m * 8;
                    const int rb = ra + 2;
                    const int pa = pos_for(ra);
                    const int pb = pos_for(rb);
                    float bm_a = -INFINITY, bm_b = -INFINITY;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int ky     = k0 + pi * 32 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                            const bool upper = (i & 2) != 0;
                            const int qabs   = upper ? pb : pa;
                            const bool keep  = qabs >= 0 && ky < window && ky <= qabs;
                            s[m][pi][i]      = keep ? s[m][pi][i] * scale_l2 : -INFINITY;
                            if (upper)
                                bm_b = fmaxf(bm_b, s[m][pi][i]);
                            else
                                bm_a = fmaxf(bm_a, s[m][pi][i]);
                        }
#pragma unroll
                    for (int mask = 2; mask <= 8; mask <<= 1) {
                        bm_a = fmaxf(bm_a, __shfl_xor_sync(0xffffffffu, bm_a, mask));
                        bm_b = fmaxf(bm_b, __shfl_xor_sync(0xffffffffu, bm_b, mask));
                    }
                    const float nm_a    = fmaxf(m_a[m], bm_a);
                    const float nm_b    = fmaxf(m_b[m], bm_b);
                    const float alpha_a = m_a[m] == -INFINITY ? 0.f : exp2_approx(m_a[m] - nm_a);
                    const float alpha_b = m_b[m] == -INFINITY ? 0.f : exp2_approx(m_b[m] - nm_b);
                    float bl_a = 0.f, bl_b = 0.f;
#pragma unroll
                    for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            const int i      = g * 2;
                            const bool upper = (g & 1) != 0;
                            const float nm   = upper ? nm_b : nm_a;
                            const float p0   = (nm > -INFINITY && s[m][pi][i] > -INFINITY)
                                                   ? exp2_approx(s[m][pi][i] - nm)
                                                   : 0.f;
                            const float p1   = (nm > -INFINITY && s[m][pi][i + 1] > -INFINITY)
                                                   ? exp2_approx(s[m][pi][i + 1] - nm)
                                                   : 0.f;
                            if (upper)
                                bl_b += p0 + p1;
                            else
                                bl_a += p0 + p1;
                            const half2 h2 = __floats2half2_rn(p0, p1);
                            p_reg[m][pi][g] = *reinterpret_cast<const unsigned*>(&h2);
                        }
                    }
#pragma unroll
                    for (int mask = 2; mask <= 8; mask <<= 1) {
                        bl_a += __shfl_xor_sync(0xffffffffu, bl_a, mask);
                        bl_b += __shfl_xor_sync(0xffffffffu, bl_b, mask);
                    }
                    l_a[m] = l_a[m] * alpha_a + bl_a;
                    l_b[m] = l_b[m] * alpha_b + bl_b;
                    m_a[m] = nm_a;
                    m_b[m] = nm_b;
#pragma unroll
                    for (int n = 0; n < 8; ++n)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[m][n][i] *= (i & 2) ? alpha_b : alpha_a;
                }
            }
        }

        __syncthreads();
        store_v_half(0, buf0);
        store_v_half(1, buf1);
        __syncthreads();
        if (k0 + kBc < window) {
            load_half(keys, k0 + kBc, 0, buf0);
            load_half(keys, k0 + kBc, 1, buf1);
        }

        if (max_pos >= k0) {
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
#pragma unroll 2
                for (int step = 0; step < 8; ++step) {
                    const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
                    const int src_y  = src_x | 2;
                    const int lo_idx = (step & 1) ? 2 : 0;
                    const int hi_idx = lo_idx + 1;

                    const unsigned x0l = __shfl_sync(0xffffffffu, p_reg[0][pi][lo_idx], src_x);
                    const unsigned x0h = __shfl_sync(0xffffffffu, p_reg[0][pi][hi_idx], src_x);
                    const unsigned y0l = __shfl_sync(0xffffffffu, p_reg[0][pi][lo_idx], src_y);
                    const unsigned y0h = __shfl_sync(0xffffffffu, p_reg[0][pi][hi_idx], src_y);
                    const unsigned p0x = (lane & 2) ? x0h : x0l;
                    const unsigned p0y = (lane & 2) ? y0h : y0l;

                    const unsigned x1l = __shfl_sync(0xffffffffu, p_reg[1][pi][lo_idx], src_x);
                    const unsigned x1h = __shfl_sync(0xffffffffu, p_reg[1][pi][hi_idx], src_x);
                    const unsigned y1l = __shfl_sync(0xffffffffu, p_reg[1][pi][lo_idx], src_y);
                    const unsigned y1h = __shfl_sync(0xffffffffu, p_reg[1][pi][hi_idx], src_y);
                    const unsigned p1x = (lane & 2) ? x1h : x1l;
                    const unsigned p1y = (lane & 2) ? y1h : y1l;

                    const std::uint32_t row_off = static_cast<std::uint32_t>((pi * 32 + 4 * step) * D * 2);
                    const std::uint32_t ve      = v_base_ev + row_off;
                    const std::uint32_t vo      = v_base_od + row_off;

                    uint2 va = lds64(ve + 0);
                    uint2 vb = lds64(vo + 0);
                    hmma<true>(acc[0][0], p0x, p0y, va.x, va.y);
                    hmma<true>(acc[1][0], p1x, p1y, va.x, va.y);
                    va = lds64(ve + 128);
                    hmma<true>(acc[0][1], p0x, p0y, vb.x, vb.y);
                    hmma<true>(acc[1][1], p1x, p1y, vb.x, vb.y);
                    vb = lds64(vo + 128);
                    hmma<true>(acc[0][2], p0x, p0y, va.x, va.y);
                    hmma<true>(acc[1][2], p1x, p1y, va.x, va.y);
                    va = lds64(ve + 256);
                    hmma<true>(acc[0][3], p0x, p0y, vb.x, vb.y);
                    hmma<true>(acc[1][3], p1x, p1y, vb.x, vb.y);
                    vb = lds64(vo + 256);
                    hmma<true>(acc[0][4], p0x, p0y, va.x, va.y);
                    hmma<true>(acc[1][4], p1x, p1y, va.x, va.y);
                    va = lds64(ve + 384);
                    hmma<true>(acc[0][5], p0x, p0y, vb.x, vb.y);
                    hmma<true>(acc[1][5], p1x, p1y, vb.x, vb.y);
                    vb = lds64(vo + 384);
                    hmma<true>(acc[0][6], p0x, p0y, va.x, va.y);
                    hmma<true>(acc[1][6], p1x, p1y, va.x, va.y);
                    hmma<true>(acc[0][7], p0x, p0y, vb.x, vb.y);
                    hmma<true>(acc[1][7], p1x, p1y, vb.x, vb.y);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const float inv_a = l_a[m] > 0.f ? 1.f / l_a[m] : 0.f;
        const float inv_b = l_b[m] > 0.f ? 1.f / l_b[m] : 0.f;
        const int ra      = base_row + m * 8;
        const int rb      = ra + 2;
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int row = (i & 2) ? rb : ra;
                if (row >= rows) continue;
                const int d     = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                const float inv = (i & 2) ? inv_b : inv_a;
                const auto dst_idx = q_index(row, d);
                p.out[dst_idx]     = __float2bfloat16_rn(acc[m][n][i] * inv);
                p.out[dst_idx + 1] = __float2bfloat16_rn(acc[m][n][i + 1] * inv);
            }
    }
}

template <bool UseRht = false>
inline void launch(CausalAttentionOperands p, const half* keys, const half* values,
                   const int* valid_columns, int* exceptional, cudaStream_t stream) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, prefill_kernel<UseRht>));
    if (attr.maxDynamicSharedSizeBytes < kSharedBytes) {
        CUDA_CHECK(cudaFuncSetAttribute(prefill_kernel<UseRht>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    }
    prefill_kernel<UseRht><<<dim3((p.width * 6 + kRows - 1) / kRows, 4), kThreads, kSharedBytes,
                             stream>>>(p, keys, values, valid_columns, exceptional);
}
} // namespace ninfer::ops::detail::volta_prefill
