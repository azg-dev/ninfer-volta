#include "ops/linear_attention/gated_delta_net/recurrence/v100/chunk64.h"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net::v100 {
namespace {

constexpr float kNormEps = 1.0e-6F;

__device__ __forceinline__ int lower_block_id(int rb, int cb) { return (rb * (rb + 1)) / 2 + cb; }

__device__ __forceinline__ int block_row(int blk) {
    return (blk >= 6) ? 3 : (blk >= 3) ? 2 : (blk >= 1) ? 1 : 0;
}

__device__ __forceinline__ int block_col(int blk) {
    const int rb = block_row(blk);
    return blk - ((rb * (rb + 1)) >> 1);
}

__device__ __forceinline__ int swiz_d128(int row, int col) { return col ^ ((row & 7) << 3); }

// 8-half (16-byte, uint4) bank swizzle for kt_h: zero conflicts on Phase 4 LDS.128 reads.
__device__ __forceinline__ int swiz_t64(int row, int col) {
    return col ^ (((row & 7) ^ ((row >> 3) & 7)) << 3);
}

__device__ __forceinline__ int swiz_v32(int row, int col4) { return col4 ^ ((row >> 1) & 1); }

__device__ __forceinline__ void hmma_rc(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                        unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
          "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void hmma_rr(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                        unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
          "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void pow2_norm(float max_abs, float& scale, float& inv_scale,
                                          bool& ok) {
    if (!isfinite(max_abs)) {
        scale     = 1.f;
        inv_scale = 1.f;
        ok        = false;
        return;
    }
    if (max_abs == 0.f) {
        scale     = 1.f;
        inv_scale = 1.f;
        ok        = true;
        return;
    }
    const int exp = static_cast<int>((__float_as_uint(max_abs) >> 23) & 0xffu) - 127;
    if (exp < -120 || exp > 120) {
        scale     = 1.f;
        inv_scale = 1.f;
        ok        = false;
        return;
    }
    const int shift = max(-120, min(120, 8 - exp));
    scale           = __uint_as_float(static_cast<unsigned>(127 + shift) << 23);
    inv_scale       = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    ok              = true;
}

__device__ __forceinline__ float pow2_part(float inv) {
    return __uint_as_float(__float_as_uint(inv) & 0x7f800000U);
}

__device__ __forceinline__ float mantissa_part(float inv) {
    return __uint_as_float((__float_as_uint(inv) & 0x007fffffU) | 0x3f800000U);
}

// ============================================================================
// Kernel 1: Deduplicated Q/K-head BT=64 Prepare (43.6 KiB SMEM -> 2 CTAs/SM!)
// ============================================================================

struct HeadInvScratch {
    float g_prefix[kChunkSize64]; //    256 B
    float beta[kChunkSize64];     //    256 B
    float L[kLowerBlocks64][256]; // 10,240 B
    float T[kLowerBlocks64][256]; // 10,240 B
    float tmp[2][256];            //  2,048 B
    std::uint32_t fp32_mask;      //      4 B
    std::uint32_t pad_[3];        //     12 B -> 23,056 B
};

struct Prepare64Gram {
    __align__(16) half k_h[kChunkSize64 * kStateDim]; // [0 .. 16,383]
    __align__(16) half q_h[kChunkSize64 * kStateDim]; // [16,384 .. 32,767]
};

struct Prepare64Inv {
    HeadInvScratch head;            // [0 .. 23,055]
    float kk[kLowerBlocks64][256];  // [23,056 .. 33,295] -> zero overlap with gram.k_h!
};

struct Prepare64Shared {
    float qk[kLowerBlocks64][256]; // 10,240 B
    float q_mant[kChunkSize64];    //    256 B
    float k_mant[kChunkSize64];    //    256 B
    float chunk_q_inv, chunk_k_inv;
    std::uint32_t chunk_qk_ok;
    float w_stat[8];
    unsigned w_flag[8];
    union {
        Prepare64Gram gram; // 32,768 B
        Prepare64Inv inv;   // 33,296 B
    } u;
};

static_assert(offsetof(Prepare64Inv, kk) >= sizeof(Prepare64Gram::k_h),
              "inv.kk must not alias gram.k_h while KK^T is computed");
static_assert(sizeof(Prepare64Shared) <= 48 * 1024,
              "Prepare64Shared must fit <= 48 KiB for 2 CTAs/SM on V100");

// Exact FP32 16x16 matmul across 2 warps (64 threads, lt64 = 0..63 -> 4 elements/thread).
__device__ __forceinline__ void mm16_64t(float* C, const float* A, const float* B, int lt64,
                                         bool neg, bool accum) {
    const int r0 = lt64 >> 4; // 0..3
    const int c  = lt64 & 15;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = r0 + ri * 4;
        float s     = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s = fmaf(A[r * 16 + k], B[k * 16 + c], s);
        if (neg) s = -s;
        C[r * 16 + c] = accum ? (C[r * 16 + c] + s) : s;
    }
}

// Exact FP32 16x16 matmul across 4 warps (128 threads, lt128 = 0..127 -> 2 elements/thread).
__device__ __forceinline__ void mm16_128t(float* C, const float* A, const float* B, int lt128,
                                          bool neg, bool accum) {
    const int r0 = lt128 >> 4; // 0..7
    const int c  = lt128 & 15;
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int r = r0 + ri * 8;
        float s     = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s = fmaf(A[r * 16 + k], B[k * 16 + c], s);
        if (neg) s = -s;
        C[r * 16 + c] = accum ? (C[r * 16 + c] + s) : s;
    }
}

// Invert a 16x16 unit lower-triangular block (I + L) -> T in exact FP32 (register-resident column).
__device__ __forceinline__ void warp_invert_diag16(float* T, const float* L, int lane) {
    const int c = lane & 15;
    if (lane < 16) {
        float t_col[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = (r == c) ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v = fmaf(-L[r * 16 + j], t_col[j], v);
            t_col[r]      = v;
            T[r * 16 + c] = v;
        }
    }
}

template <bool Normalize>
__global__ __launch_bounds__(256, 2) void prepare64_kernel(
    RecurrenceOperands args, QkChunk64* __restrict__ qk_workspace,
    ControlChunk64* __restrict__ ctrl_ws, ControlFallback64* __restrict__ fb_ws, int chunk_offset,
    int chunks_in_window) {
    __shared__ Prepare64Shared sm;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qh     = int(blockIdx.x) % args.qk_heads;
    const int wc     = int(blockIdx.x) / args.qk_heads;
    const int chunk  = chunk_offset + wc;
    const int start  = chunk * kChunkSize64;
    const int length = min(kChunkSize64, args.tokens - start);
    const int group  = args.value_heads / args.qk_heads;

    auto& packet = qk_workspace[std::int64_t(qh) * chunks_in_window + wc];

    // 1. Load Q/K, optional exact pow2+mantissa normalize, emit pre-scaled swizzled FP16 q_h/k_h.
    const int lr  = tid >> 4;        // 0..15
    const int col = (tid & 15) << 3; // 0..120 step 8

    float sc_q = 256.f, inv_q = 1.f / 256.f, sc_k = 256.f, inv_k = 1.f / 256.f;
    bool ok_q = true, ok_k = true;
    if constexpr (!Normalize) {
        float mq = 0.f, mk = 0.f;
        unsigned bq = 0u, bk = 0u;
#pragma unroll 1
        for (int rb = 0; rb < 4; ++rb) {
            const int row = rb * 16 + lr;
            if (row < length) {
                const auto qo  = (std::int64_t(start + row) * args.qk_heads + qh) * kStateDim + col;
                const uint4 qp = common::load_vec<uint4>(args.q + qo);
                const uint4 kp = common::load_vec<uint4>(args.k + qo);
                const auto* qb = reinterpret_cast<const __nv_bfloat162*>(&qp);
                const auto* kb = reinterpret_cast<const __nv_bfloat162*>(&kp);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fq = __bfloat1622float2(qb[j]);
                    const float2 fk = __bfloat1622float2(kb[j]);
                    mq              = fmaxf(mq, fmaxf(fabsf(fq.x), fabsf(fq.y)));
                    mk              = fmaxf(mk, fmaxf(fabsf(fk.x), fabsf(fk.y)));
                    if (!isfinite(fq.x) || !isfinite(fq.y)) bq = 1u;
                    if (!isfinite(fk.x) || !isfinite(fk.y)) bk = 1u;
                }
            }
        }
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            mq = fmaxf(mq, __shfl_xor_sync(0xffffffffu, mq, step));
            mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, step));
            bq |= __shfl_xor_sync(0xffffffffu, bq, step);
            bk |= __shfl_xor_sync(0xffffffffu, bk, step);
        }
        if (lane == 0) {
            sm.w_stat[warp] = mq;
            sm.w_flag[warp] = bq;
        }
        __syncthreads();
        float max_q    = 0.f;
        unsigned bad_q = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            max_q = fmaxf(max_q, sm.w_stat[w]);
            bad_q |= sm.w_flag[w];
        }
        __syncthreads();
        if (lane == 0) {
            sm.w_stat[warp] = mk;
            sm.w_flag[warp] = bk;
        }
        __syncthreads();
        float max_k    = 0.f;
        unsigned bad_k = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            max_k = fmaxf(max_k, sm.w_stat[w]);
            bad_k |= sm.w_flag[w];
        }
        pow2_norm(max_q, sc_q, inv_q, ok_q);
        pow2_norm(max_k, sc_k, inv_k, ok_k);
        ok_q = ok_q && (bad_q == 0u);
        ok_k = ok_k && (bad_k == 0u);
    }

    if (tid == 0) {
        sm.chunk_q_inv = inv_q;
        sm.chunk_k_inv = inv_k;
        sm.chunk_qk_ok = (ok_q ? 1u : 0u) | (ok_k ? 2u : 0u);
    }

#pragma unroll 1
    for (int rb = 0; rb < 4; ++rb) {
        const int row = rb * 16 + lr;
        float qf[8]{}, kf[8]{};
        if (row < length) {
            const auto qo  = (std::int64_t(start + row) * args.qk_heads + qh) * kStateDim + col;
            const uint4 qp = common::load_vec<uint4>(args.q + qo);
            const uint4 kp = common::load_vec<uint4>(args.k + qo);
            const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
            const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] = __bfloat162float(qb[i]);
                kf[i] = __bfloat162float(kb[i]);
            }
        }
        if constexpr (Normalize) {
            float qs = 0.f, ks = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs = fmaf(qf[i], qf[i], qs);
                ks = fmaf(kf[i], kf[i], ks);
            }
            qs             = common::warp_sum<16>(qs);
            ks             = common::warp_sum<16>(ks);
            const float qi = rsqrtf(qs + kNormEps);
            const float ki = rsqrtf(ks + kNormEps);
            const float pq = pow2_part(qi);
            const float pk = pow2_part(ki);
            if (col == 0) {
                sm.q_mant[row] = mantissa_part(qi);
                sm.k_mant[row] = mantissa_part(ki);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qf[i] *= pq;
                kf[i] *= pk;
            }
        } else if (col == 0) {
            sm.q_mant[row] = 1.0f;
            sm.k_mant[row] = 1.0f;
        }
        __align__(16) half2 qh2[4], kh2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qh2[j] = __floats2half2_rn(qf[j * 2] * sc_q, qf[j * 2 + 1] * sc_q);
            kh2[j] = __floats2half2_rn(kf[j * 2] * sc_k, kf[j * 2 + 1] * sc_k);
        }
        const int off  = row * kStateDim + swiz_d128(row, col);
        const uint4 qv = *reinterpret_cast<const uint4*>(qh2);
        const uint4 kv = *reinterpret_cast<const uint4*>(kh2);
        common::store_vec(sm.u.gram.k_h + off, kv);
        common::store_vec(sm.u.gram.q_h + off, qv);
        common::store_vec(packet.q_h + off, qv);
        common::store_vec(packet.k_h + off, kv);
    }
    __syncthreads();

    // 2a. Compute 10 lower-triangular QK^T blocks -> sm.qk (then u.gram.q_h is dead!).
    const int qp = (lane >> 2) & 3;
    const int h  = lane >> 4;
    const int t  = lane & 3;
    const auto compute_gram10 = [&](bool is_qk, float (*dst_blocks)[256]) {
        const bool use_hmma = (is_qk ? ok_q : ok_k) && ok_k;
        const float* ma     = is_qk ? sm.q_mant : sm.k_mant;
        for (int blk = warp; blk < kLowerBlocks64; blk += 8) {
            const int rb = block_row(blk);
            const int cb = block_col(blk);
            float* dst   = dst_blocks[blk];
            if (__builtin_expect(use_hmma, true)) {
                const int a_row = rb * 16 + (qp >> 1) * 8 + t + 4 * h;
                const int b_row = cb * 16 + (qp & 1) * 8 + t + 4 * h;
                const half* ap  = (is_qk ? sm.u.gram.q_h : sm.u.gram.k_h) + a_row * kStateDim;
                const half* bp  = sm.u.gram.k_h + b_row * kStateDim;
                float acc[8]{};
#pragma unroll 4
                for (int d = 0; d < kStateDim; d += 8) {
                    const uint4 a8 = *reinterpret_cast<const uint4*>(ap + swiz_d128(a_row, d));
                    const uint4 b8 = *reinterpret_cast<const uint4*>(bp + swiz_d128(b_row, d));
                    hmma_rc(acc, a8.x, a8.y, b8.x, b8.y);
                    hmma_rc(acc, a8.z, a8.w, b8.z, b8.w);
                }
                const float inv_a = is_qk ? inv_q : inv_k;
                const int r0      = (qp >> 1) * 8 + (lane & 1) + 4 * h;
                const int r1      = r0 + 2;
                const int c0      = (qp & 1) * 8 + (lane & 2);
                const auto emit   = [&](int r, int c, float raw) {
                    dst[r * 16 + c] =
                        ((raw * inv_a) * inv_k) * (ma[rb * 16 + r] * sm.k_mant[cb * 16 + c]);
                };
                emit(r0, c0 + 0, acc[0]);
                emit(r0, c0 + 1, acc[1]);
                emit(r1, c0 + 0, acc[2]);
                emit(r1, c0 + 1, acc[3]);
                emit(r0, c0 + 4, acc[4]);
                emit(r0, c0 + 5, acc[5]);
                emit(r1, c0 + 4, acc[6]);
                emit(r1, c0 + 5, acc[7]);
            } else {
                const __nv_bfloat16* asrc = is_qk ? args.q : args.k;
                for (int idx = lane; idx < 256; idx += 32) {
                    const int ar = rb * 16 + (idx >> 4);
                    const int br = cb * 16 + (idx & 15);
                    float sum    = 0.f;
                    if (ar < length && br < length) {
                        const auto ao = (std::int64_t(start + ar) * args.qk_heads + qh) * kStateDim;
                        const auto bo = (std::int64_t(start + br) * args.qk_heads + qh) * kStateDim;
                        for (int d = 0; d < kStateDim; ++d)
                            sum = fmaf(__bfloat162float(asrc[ao + d]),
                                       __bfloat162float(args.k[bo + d]), sum);
                    }
                    dst[idx] = sum;
                }
            }
        }
    };

    compute_gram10(true, sm.qk);
    __syncthreads();
    // 2b. Compute 10 lower-triangular KK^T blocks -> sm.u.inv.kk (zero overlap with u.gram.k_h!).
    compute_gram10(false, sm.u.inv.kk);
    __syncthreads();

    // 3. Process each value head in this Q/K group using ALL 8 warps (256 threads) cooperatively!
    auto& hs        = sm.u.inv.head;
    const int wg4   = warp >> 1; // 0..3 (4 groups of 64 threads)
    const int lt64  = tid & 63;
    const int wg2   = warp >> 2; // 0..1 (2 groups of 128 threads)
    const int lt128 = tid & 127;

    for (int head = qh * group; head < (qh + 1) * group; ++head) {
        const auto h_idx = std::int64_t(head) * chunks_in_window + wc;
        auto* control    = ctrl_ws + h_idx;
        auto* fb         = fb_ws + h_idx;

        if (warp == 0) {
            const auto off0 =
                std::int64_t(start + (lane < length ? lane : 0)) * args.value_heads + head;
            const auto off1 =
                std::int64_t(start + (lane + 32 < length ? lane + 32 : 0)) * args.value_heads +
                head;
            float g0           = lane < length ? args.g[off0] : 0.0f;
            float g1           = (lane + 32) < length ? args.g[off1] : 0.0f;
            hs.beta[lane]      = lane < length ? args.beta[off0] : 0.0f;
            hs.beta[lane + 32] = (lane + 32) < length ? args.beta[off1] : 0.0f;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, g0, off);
                const float p1 = __shfl_up_sync(0xffffffffu, g1, off);
                if (lane >= off) {
                    g0 += p0;
                    g1 += p1;
                }
            }
            const float mid  = __shfl_sync(0xffffffffu, g0, 31);
            g1 += mid;
            const float last       = __shfl_sync(0xffffffffu, g1, 31);
            hs.g_prefix[lane]      = g0;
            hs.g_prefix[lane + 32] = g1;
            const float pf0        = common::exp2_approx(g0 * common::kLog2E);
            const float pf1        = common::exp2_approx(g1 * common::kLog2E);
            control->prefix[lane]            = pf0;
            control->prefix[lane + 32]       = pf1;
            control->key_prefix[lane]        = pf0 * sm.k_mant[lane];
            control->key_prefix[lane + 32]   = pf1 * sm.k_mant[lane + 32];
            control->query_prefix[lane]      = pf0 * sm.q_mant[lane];
            control->query_prefix[lane + 32] = pf1 * sm.q_mant[lane + 32];
            control->suffix[lane] =
                common::exp2_approx((last - g0) * common::kLog2E) * sm.k_mant[lane];
            control->suffix[lane + 32] =
                common::exp2_approx((last - g1) * common::kLog2E) * sm.k_mant[lane + 32];
            if (lane == 0) {
                hs.fp32_mask   = 0u;
                control->q_inv = sm.chunk_q_inv;
                control->k_inv = sm.chunk_k_inv;
                control->qk_ok = sm.chunk_qk_ok;
            }
        }
        __syncthreads();

        // 3a. Build L and emit packed half2 mqk_h across all 8 warps.
        for (int blk = warp; blk < kLowerBlocks64; blk += 8) {
            const int rb = block_row(blk);
            const int cb = block_col(blk);
            float mv0[4], mv1[4];
            float bmax   = 0.f;
            unsigned bad = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx2  = i * 32 + lane;
                const int r     = idx2 >> 3;
                const int c0    = (idx2 & 7) << 1;
                const int e0    = r * 16 + c0;
                const int e1    = e0 + 1;
                const int r_abs = rb * 16 + r;
                const int c_ab0 = cb * 16 + c0;
                const int c_ab1 = c_ab0 + 1;
                const float gr  = hs.g_prefix[r_abs];
                const float br  = hs.beta[r_abs];
                float d0        = 0.f;
                if (r_abs > c_ab0)
                    d0 = common::exp2_approx((gr - hs.g_prefix[c_ab0]) * common::kLog2E);
                else if (r_abs == c_ab0)
                    d0 = 1.0f;
                float d1 = 0.f;
                if (r_abs > c_ab1)
                    d1 = common::exp2_approx((gr - hs.g_prefix[c_ab1]) * common::kLog2E);
                else if (r_abs == c_ab1)
                    d1 = 1.0f;
                hs.L[blk][e0] = (r_abs > c_ab0) ? (br * sm.u.inv.kk[blk][e0] * d0) : 0.f;
                hs.L[blk][e1] = (r_abs > c_ab1) ? (br * sm.u.inv.kk[blk][e1] * d1) : 0.f;
                const float m0 = (r_abs >= c_ab0) ? (sm.qk[blk][e0] * d0) : 0.f;
                const float m1 = (r_abs >= c_ab1) ? (sm.qk[blk][e1] * d1) : 0.f;
                mv0[i]         = m0;
                mv1[i]         = m1;
                bmax           = fmaxf(bmax, fmaxf(fabsf(m0), fabsf(m1)));
                if (!isfinite(m0) || !isfinite(m1)) bad = 1u;
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, step));
                bad |= __shfl_xor_sync(0xffffffffu, bad, step);
            }
            float sc, inv;
            bool ok = false;
            pow2_norm(bmax, sc, inv, ok);
            ok = ok && (bad == 0u);
            if (lane == 0) {
                control->mqk_blk_inv[blk] = (bmax == 0.f && bad == 0u) ? 0.f : inv;
                if (!ok) atomicOr(&hs.fp32_mask, 1u << blk);
            }
            if (bmax == 0.f && bad == 0u) {
                // Zero block: skipped via mqk_blk_inv == 0.f.
            } else if (__builtin_expect(ok, true)) {
                auto* dst2 = reinterpret_cast<half2*>(control->mqk_h[blk]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    dst2[i * 32 + lane] = __floats2half2_rn(mv0[i] * sc, mv1[i] * sc);
            } else {
                auto* dstf = fb->mqk_f[blk];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx2     = i * 32 + lane;
                    dstf[idx2 * 2 + 0] = mv0[i];
                    dstf[idx2 * 2 + 1] = mv1[i];
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            control->mqk_fp32_mask = hs.fp32_mask;
            hs.fp32_mask           = 0u;
        }

        // 3b. Exact FP32 4x16 block triangular inversion with ALL 8 warps (256 threads).
        if (warp < 4) {
            constexpr int kDiag[4]{0, 2, 5, 9};
            warp_invert_diag16(hs.T[kDiag[warp]], hs.L[kDiag[warp]], lane);
        }
        __syncthreads();

        // Stage 1 (4 parallel blocks, 64 threads each): M10, M21, M32, L20*T00.
        if (wg4 == 0) mm16_64t(hs.T[1], hs.L[1], hs.T[0], lt64, false, false);
        else if (wg4 == 1) mm16_64t(hs.T[4], hs.L[4], hs.T[2], lt64, false, false);
        else if (wg4 == 2) mm16_64t(hs.T[8], hs.L[8], hs.T[5], lt64, false, false);
        else mm16_64t(hs.tmp[0], hs.L[3], hs.T[0], lt64, false, false);
        __syncthreads();

        // Stage 2 (4 parallel blocks, 64 threads each): T10, T21, T32 (reg-buffered) + L31*T11.
        {
            float out[4];
            float* target     = (wg4 == 0) ? hs.T[1] : (wg4 == 1) ? hs.T[4] : hs.T[8];
            const float* diag = (wg4 == 0) ? hs.T[2] : (wg4 == 1) ? hs.T[5] : hs.T[9];
            const int r0      = lt64 >> 4;
            const int c       = lt64 & 15;
            if (wg4 < 3) {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = r0 + ri * 4;
                    float s     = 0.f;
#pragma unroll
                    for (int k = 0; k < 16; ++k) s = fmaf(diag[r * 16 + k], target[k * 16 + c], s);
                    out[ri] = -s;
                }
            } else {
                mm16_64t(hs.tmp[1], hs.L[7], hs.T[2], lt64, false, false);
            }
            __syncthreads();
            if (wg4 < 3) {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) target[(r0 + ri * 4) * 16 + c] = out[ri];
            }
        }
        __syncthreads();

        // Stage 3 (4 parallel blocks, zero idle warps!): tmp0+=L21*T10, tmp1+=L32*T21, L30*T00, L31*T10.
        if (wg4 == 0) mm16_64t(hs.tmp[0], hs.L[4], hs.T[1], lt64, false, true);
        else if (wg4 == 1) mm16_64t(hs.tmp[1], hs.L[8], hs.T[4], lt64, false, true);
        else if (wg4 == 2) mm16_64t(hs.T[6], hs.L[6], hs.T[0], lt64, false, false);
        else mm16_64t(hs.T[3], hs.L[7], hs.T[1], lt64, false, false);
        __syncthreads();

        // Stage 4: accumulate T[6] += T[3] (L31*T10), then 128T each for T20 and T31.
        hs.T[6][tid] += hs.T[3][tid];
        __syncthreads();
        if (wg2 == 0) mm16_128t(hs.T[3], hs.T[5], hs.tmp[0], lt128, true, false);
        else mm16_128t(hs.T[7], hs.T[9], hs.tmp[1], lt128, true, false);
        __syncthreads();

        // Stage 5: ALL 256 threads (1 element/thread) finish T30 = -T33*(T[6] + L32*T20).
        {
            const int r = tid >> 4;
            const int c = tid & 15;
            float s     = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) s = fmaf(hs.L[8][r * 16 + k], hs.T[3][k * 16 + c], s);
            hs.T[6][tid] += s;
            __syncthreads();
            float v = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) v = fmaf(hs.T[9][r * 16 + k], hs.T[6][k * 16 + c], v);
            __syncthreads();
            hs.T[6][tid] = -v;
        }
        __syncthreads();

        // 3c. Scale columns by beta and emit packed half2 solve_h across all 8 warps.
        const unsigned qmask = 0xffu << (lane & 24);
        for (int blk = warp; blk < kLowerBlocks64; blk += 8) {
            const int cb   = block_col(blk);
            const int c0   = (lane & 7) << 1;
            const float b0 = hs.beta[cb * 16 + c0];
            const float b1 = hs.beta[cb * 16 + c0 + 1];
            float sv0[4], sv1[4];
            float bmax    = 0.f;
            float max_rl1 = 0.f;
            unsigned bad  = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx2 = i * 32 + lane;
                const float s0 = hs.T[blk][idx2 * 2 + 0] * b0;
                const float s1 = hs.T[blk][idx2 * 2 + 1] * b1;
                sv0[i]         = s0;
                sv1[i]         = s1;
                const float a0 = fabsf(s0);
                const float a1 = fabsf(s1);
                bmax           = fmaxf(bmax, fmaxf(a0, a1));
                if (!isfinite(s0) || !isfinite(s1)) bad = 1u;
                float rl1 = a0 + a1;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) rl1 += __shfl_xor_sync(qmask, rl1, off);
                max_rl1 = fmaxf(max_rl1, rl1);
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                bmax    = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, step));
                max_rl1 = fmaxf(max_rl1, __shfl_xor_sync(0xffffffffu, max_rl1, step));
                bad |= __shfl_xor_sync(0xffffffffu, bad, step);
            }
            float sc, inv;
            bool ok = false;
            pow2_norm(bmax, sc, inv, ok);
            ok = ok && (bad == 0u) && (max_rl1 <= 16.0f);
            if (lane == 0) {
                control->solve_blk_inv[blk] = (bmax == 0.f && bad == 0u) ? 0.f : inv;
                if (!ok) atomicOr(&hs.fp32_mask, 1u << blk);
            }
            if (bmax == 0.f && bad == 0u) {
                // Zero block: skipped via solve_blk_inv == 0.f.
            } else if (__builtin_expect(ok, true)) {
                auto* dst2 = reinterpret_cast<half2*>(control->solve_h[blk]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    dst2[i * 32 + lane] = __floats2half2_rn(sv0[i] * sc, sv1[i] * sc);
            } else {
                auto* dstf = fb->solve_f[blk];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx2     = i * 32 + lane;
                    dstf[idx2 * 2 + 0] = sv0[i];
                    dstf[idx2 * 2 + 1] = sv1[i];
                }
            }
        }
        __syncthreads();
        if (tid == 0) control->solve_fp32_mask = hs.fp32_mask;
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: 8-Warp (4+4 Role-Split) BT=64 Recurrence (46 KiB SMEM -> 2 CTAs/SM)
// ============================================================================

struct Recurrence64Shared {
    union {
        __align__(16) half k_h[kChunkSize64 * kStateDim]; // 16,384 B (Phase 1)
        struct {
            __align__(16) float d_f[kChunkSize64][33];    //  8,448 B (Phase 2..4, 0 bank conflicts)
            __align__(16) uint2 x_h[kChunkSize64][8];     //  4,096 B (r_h in Ph 2, d_h in Ph 4)
        } p24;
    } s0;
    union {
        __align__(16) half q_h[kChunkSize64 * kStateDim]; // 16,384 B (Phase 1)
        __align__(16) half kt_h[kStateDim * kChunkSize64];// 16,384 B (Phase 1b..4)
    } s1;
    union {
        __align__(16) uint2 s_h[kStateDim][8];            //  8,192 B (Phase 1)
        __align__(16) float r_f[kChunkSize64][33];        //  8,448 B (Phase 1b..2, 0 bank conflicts)
        __align__(16) uint2 ds_h[kChunkSize64][8];        //  4,096 B (Phase 3..4)
    } s2;
    __align__(16) __nv_bfloat16 v_b[kChunkSize64][36];    //  4,608 B (coalesced V load / out store)
    float prefix[kChunkSize64];
    float suffix[kChunkSize64];
    float key_prefix[kChunkSize64];
    float query_prefix[kChunkSize64];
    float wmax[8];
    float wmax2[8];
    unsigned wflag[8];
    unsigned wflag2[8];
    float blk_sc[4];
    float blk_inv[4];
    unsigned blk_ok[4];
};

static_assert(sizeof(Recurrence64Shared) <= 48 * 1024, "Must fit <= 48 KiB for 2 CTAs/SM on V100");

// Sub-block 8x32 product using uint4 preloaded FP16 mat_h (contiguous in L1/L2) or cold FP32 mat_f.
__device__ __forceinline__ void accumulate_subblock_8x32(
    float (&acc)[8], const half* mat_h, const float* mat_f, float mat_inv, bool use_hmma,
    const uint2 (&x_h)[kChunkSize64][8], const float (&x_f)[kChunkSize64][33], int cb, int m_sub,
    float x_inv, int a_row, int c_row0, int c_row1, int c_col, int t, int b_col4) {
    if (__builtin_expect(use_hmma, true)) {
        const half* ap = mat_h + (m_sub * 8 + a_row) * 16;
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ap + 0));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ap + 8));
        const int br0  = cb * 16 + t;
        const uint2 b0 = x_h[br0 + 0][swiz_v32(br0 + 0, b_col4)];
        const uint2 b1 = x_h[br0 + 4][swiz_v32(br0 + 4, b_col4)];
        const uint2 b2 = x_h[br0 + 8][swiz_v32(br0 + 8, b_col4)];
        const uint2 b3 = x_h[br0 + 12][swiz_v32(br0 + 12, b_col4)];
        float sub[8]{};
        hmma_rr(sub, a0.x, a0.y, b0.x, b0.y);
        hmma_rr(sub, a0.z, a0.w, b1.x, b1.y);
        hmma_rr(sub, a1.x, a1.y, b2.x, b2.y);
        hmma_rr(sub, a1.z, a1.w, b3.x, b3.y);
        const float factor = mat_inv * x_inv;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(sub[i], factor, acc[i]);
    } else {
        const float* mp0 = mat_f + (m_sub * 8 + c_row0) * 16;
        const float* mp1 = mat_f + (m_sub * 8 + c_row1) * 16;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float m0 = __ldg(mp0 + k);
            const float m1 = __ldg(mp1 + k);
            const int br   = cb * 16 + k;
            const float d0 = x_f[br][c_col + 0];
            const float d1 = x_f[br][c_col + 1];
            const float d4 = x_f[br][c_col + 4];
            const float d5 = x_f[br][c_col + 5];
            acc[0]         = fmaf(m0, d0, acc[0]);
            acc[1]         = fmaf(m0, d1, acc[1]);
            acc[2]         = fmaf(m1, d0, acc[2]);
            acc[3]         = fmaf(m1, d1, acc[3]);
            acc[4]         = fmaf(m0, d4, acc[4]);
            acc[5]         = fmaf(m0, d5, acc[5]);
            acc[6]         = fmaf(m1, d4, acc[6]);
            acc[7]         = fmaf(m1, d5, acc[7]);
        }
    }
}

template <class StateT>
__global__ __launch_bounds__(256, 2) void recurrence64_kernel(
    RecurrenceOperands args, const QkChunk64* __restrict__ qk_workspace,
    const ControlChunk64* __restrict__ ctrl_ws, const ControlFallback64* __restrict__ fb_ws,
    int chunk_offset, int chunks_in_window, bool read_from_dest) {
    constexpr int kDV     = 32;
    constexpr int stripes = kStateDim / kDV;
    __shared__ Recurrence64Shared sm;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int h      = lane >> 4;
    const int t      = lane & 3;
    const int a_row  = t + 4 * h;
    const int c_row0 = (lane & 1) + 4 * h;
    const int c_row1 = c_row0 + 2;
    const int c_col  = qp * 8 + (lane & 2);
    const int b_col4 = 2 * qp + h;

    const int head        = int(blockIdx.x) / stripes;
    const int v0          = (int(blockIdx.x) % stripes) * kDV;
    const int qh          = head / (args.value_heads / args.qk_heads);
    const auto state_base = std::int64_t(head) * kStateDim * kStateDim;
    const auto dst_off =
        args.destination_offset ? *args.destination_offset / std::int64_t(sizeof(StateT)) : 0;
    const auto src_off = read_from_dest
                             ? dst_off
                             : (args.source_offset
                                    ? *args.source_offset / std::int64_t(sizeof(StateT))
                                    : 0);
    const auto* state_in = static_cast<const StateT*>(read_from_dest ? args.state_out : args.state_in);
    auto* state_out      = static_cast<StateT*>(args.state_out);

    // Role split: Warps 0..3 hold FP32 state[4][8]; Warps 4..7 hold balanced Q@S^T & emit output.
    float state[4][8];
    const int w_k0 = warp * 32;
    if (warp < 4) {
        float ms = 0.f;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = w_k0 + mi * 8 + c_row0;
            const int r1 = w_k0 + mi * 8 + c_row1;
            state[mi][0] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 0) * kStateDim + r0);
            state[mi][1] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 1) * kStateDim + r0);
            state[mi][2] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 0) * kStateDim + r1);
            state[mi][3] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 1) * kStateDim + r1);
            state[mi][4] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 4) * kStateDim + r0);
            state[mi][5] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 5) * kStateDim + r0);
            state[mi][6] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 4) * kStateDim + r1);
            state[mi][7] = common::load_state_scalar(
                state_in + state_base + src_off + std::int64_t(v0 + c_col + 5) * kStateDim + r1);
#pragma unroll
            for (int i = 0; i < 8; ++i) ms = fmaxf(ms, fabsf(state[mi][i]));
        }
#pragma unroll
        for (int step = 16; step > 0; step >>= 1)
            ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, step));
        if (lane == 0) sm.wmax[warp] = ms;
    }
    __syncthreads(); // Pre-loop: initial sm.wmax[0..3] ready!

    // Balanced (0+3, 1+2) pairing for Warps 4..7 (each warp processes exactly 5 blocks in Phase 4!).
    const int w_out = warp & 3;
    const int p_rb0 = w_out >> 1;      // 0, 0, 1, 1
    const int p_rb1 = 3 - p_rb0;       // 3, 3, 2, 2
    const int p_ms  = w_out & 1;       // 0, 1, 0, 1

    for (int wc = 0; wc < chunks_in_window; ++wc) {
        const int c      = chunk_offset + wc;
        const auto h_idx = std::int64_t(head) * chunks_in_window + wc;
        const auto& qk   = qk_workspace[std::int64_t(qh) * chunks_in_window + wc];
        const auto& ct   = ctrl_ws[h_idx];
        const auto& fb   = fb_ws[h_idx];

        // ---- Phase 0 (SINGLE BARRIER): Load q_h, k_h, coalesced V, control vectors + quantize state ----
        if (tid < kChunkSize64) {
            sm.prefix[tid]       = __ldg(ct.prefix + tid);
            sm.suffix[tid]       = __ldg(ct.suffix + tid);
            sm.key_prefix[tid]   = __ldg(ct.key_prefix + tid);
            sm.query_prefix[tid] = __ldg(ct.query_prefix + tid);
        }
        const float inv_q = ct.q_inv;
        const float inv_k = ct.k_inv;
        const bool ok_k   = (ct.qk_ok & 2u) != 0u;

        // Overlap state -> s_h quantization with HBM loads (sm.wmax[0..3] already ready!).
        float sc_s, inv_s;
        {
            const float max_s =
                fmaxf(fmaxf(sm.wmax[0], sm.wmax[1]), fmaxf(sm.wmax[2], sm.wmax[3]));
            bool ok_s = false;
            pow2_norm(max_s, sc_s, inv_s, ok_s);
        }

        const auto* q_src = reinterpret_cast<const uint4*>(qk.q_h);
        const auto* k_src = reinterpret_cast<const uint4*>(qk.k_h);
        auto* q_dst       = reinterpret_cast<uint4*>(sm.s1.q_h);
        auto* k_dst       = reinterpret_cast<uint4*>(sm.s0.k_h);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 256;
            q_dst[idx]    = __ldg(q_src + idx);
            k_dst[idx]    = __ldg(k_src + idx);
        }

        // 100% coalesced uint2 V load into sm.v_b (zero WAR hazard with prior chunk's Phase 4b!).
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r   = idx >> 3;
            const int col = (idx & 7) << 2;
            const int tok = c * kChunkSize64 + r;
            const uint2 vr =
                (tok < args.tokens)
                    ? __ldg(reinterpret_cast<const uint2*>(
                          args.v + (std::int64_t(tok) * args.value_heads + head) * kStateDim + v0 +
                          col))
                    : make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&sm.v_b[r][col]) = vr;
        }

        if (warp < 4) {
            const int sub = (lane & 2) >> 1;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = w_k0 + mi * 8 + c_row0;
                const int r1 = w_k0 + mi * 8 + c_row1;
                reinterpret_cast<half2*>(&sm.s2.s_h[r0][swiz_v32(r0, qp * 2 + 0)])[sub] =
                    __floats2half2_rn(state[mi][0] * sc_s, state[mi][1] * sc_s);
                reinterpret_cast<half2*>(&sm.s2.s_h[r1][swiz_v32(r1, qp * 2 + 0)])[sub] =
                    __floats2half2_rn(state[mi][2] * sc_s, state[mi][3] * sc_s);
                reinterpret_cast<half2*>(&sm.s2.s_h[r0][swiz_v32(r0, qp * 2 + 1)])[sub] =
                    __floats2half2_rn(state[mi][4] * sc_s, state[mi][5] * sc_s);
                reinterpret_cast<half2*>(&sm.s2.s_h[r1][swiz_v32(r1, qp * 2 + 1)])[sub] =
                    __floats2half2_rn(state[mi][6] * sc_s, state[mi][7] * sc_s);
            }
        }
        __syncthreads(); // #1: q_h, k_h, s_h, v_b ready

        // ---- Phase 1: Concurrent K@S^T (warps 0..3) and balanced Q@S^T (warps 4..7) ----
        float acc_qh[2][8]{};
        {
            const bool is_q    = warp >= 4;
            const half* a_base = is_q ? sm.s1.q_h : sm.s0.k_h;
            const int r_a0     = (is_q ? (p_rb0 * 16 + p_ms * 8) : (warp * 16)) + a_row;
            const int r_a1     = (is_q ? (p_rb1 * 16 + p_ms * 8) : (warp * 16 + 8)) + a_row;
            const half* ap0    = a_base + r_a0 * kStateDim;
            const half* ap1    = a_base + r_a1 * kStateDim;
#pragma unroll 2
            for (int k = 0; k < kStateDim; k += 8) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(ap0 + swiz_d128(r_a0, k));
                const uint4 a1 = *reinterpret_cast<const uint4*>(ap1 + swiz_d128(r_a1, k));
                const int br0  = k + t;
                const int br1  = k + 4 + t;
                const uint2 b0 = sm.s2.s_h[br0][swiz_v32(br0, b_col4)];
                const uint2 b1 = sm.s2.s_h[br1][swiz_v32(br1, b_col4)];
                hmma_rr(acc_qh[0], a0.x, a0.y, b0.x, b0.y);
                hmma_rr(acc_qh[1], a1.x, a1.y, b0.x, b0.y);
                hmma_rr(acc_qh[0], a0.z, a0.w, b1.x, b1.y);
                hmma_rr(acc_qh[1], a1.z, a1.w, b1.x, b1.y);
            }
            const float inv_a = is_q ? inv_q : inv_k;
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_qh[m][i] = (acc_qh[m][i] * inv_a) * inv_s;
        }
        __syncthreads(); // #2: q_h (s1) and s_h (s2) dead!

        // ---- Phase 1b: Bank-conflict-free transpose k_h -> kt_h AND R = V(SMEM) - kp*(K@S^T) ----
#pragma unroll 1
        for (int u = 0; u < 2; ++u) {
            const int mt     = tid + u * 256;
            const int tr     = (mt >> 5) << 2;
            const int td     = (mt & 31) << 2;
            const int k_base = td & ~7;
            const int k_sub  = td & 4;
            const uint2 r0   = *reinterpret_cast<const uint2*>(sm.s0.k_h + (tr + 0) * kStateDim +
                                                             (swiz_d128(tr + 0, k_base) | k_sub));
            const uint2 r1   = *reinterpret_cast<const uint2*>(sm.s0.k_h + (tr + 1) * kStateDim +
                                                             (swiz_d128(tr + 1, k_base) | k_sub));
            const uint2 r2   = *reinterpret_cast<const uint2*>(sm.s0.k_h + (tr + 2) * kStateDim +
                                                             (swiz_d128(tr + 2, k_base) | k_sub));
            const uint2 r3   = *reinterpret_cast<const uint2*>(sm.s0.k_h + (tr + 3) * kStateDim +
                                                             (swiz_d128(tr + 3, k_base) | k_sub));
            const unsigned c0_01 = __byte_perm(r0.x, r1.x, 0x5410);
            const unsigned c0_23 = __byte_perm(r2.x, r3.x, 0x5410);
            const unsigned c1_01 = __byte_perm(r0.x, r1.x, 0x7632);
            const unsigned c1_23 = __byte_perm(r2.x, r3.x, 0x7632);
            const unsigned c2_01 = __byte_perm(r0.y, r1.y, 0x5410);
            const unsigned c2_23 = __byte_perm(r2.y, r3.y, 0x5410);
            const unsigned c3_01 = __byte_perm(r0.y, r1.y, 0x7632);
            const unsigned c3_23 = __byte_perm(r2.y, r3.y, 0x7632);
            *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 0) * kChunkSize64 + swiz_t64(td + 0, tr)) =
                make_uint2(c0_01, c0_23);
            *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 1) * kChunkSize64 + swiz_t64(td + 1, tr)) =
                make_uint2(c1_01, c1_23);
            *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 2) * kChunkSize64 + swiz_t64(td + 2, tr)) =
                make_uint2(c2_01, c2_23);
            *reinterpret_cast<uint2*>(sm.s1.kt_h + (td + 3) * kChunkSize64 + swiz_t64(td + 3, tr)) =
                make_uint2(c3_01, c3_23);
        }

        if (warp < 4) {
            const int rb  = warp;
            float rmax    = 0.f;
            unsigned rbad = 0u;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r0    = rb * 16 + m * 8 + c_row0;
                const int r1    = rb * 16 + m * 8 + c_row1;
                const float kp0 = sm.key_prefix[r0];
                const float kp1 = sm.key_prefix[r1];
                const float2 v00 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r0][c_col]));
                const float2 v04 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r0][c_col + 4]));
                const float2 v10 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r1][c_col]));
                const float2 v14 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&sm.v_b[r1][c_col + 4]));
                const float rv[8]{
                    v00.x - kp0 * acc_qh[m][0], v00.y - kp0 * acc_qh[m][1],
                    v10.x - kp1 * acc_qh[m][2], v10.y - kp1 * acc_qh[m][3],
                    v04.x - kp0 * acc_qh[m][4], v04.y - kp0 * acc_qh[m][5],
                    v14.x - kp1 * acc_qh[m][6], v14.y - kp1 * acc_qh[m][7]};
                sm.s2.r_f[r0][c_col + 0] = rv[0];
                sm.s2.r_f[r0][c_col + 1] = rv[1];
                sm.s2.r_f[r1][c_col + 0] = rv[2];
                sm.s2.r_f[r1][c_col + 1] = rv[3];
                sm.s2.r_f[r0][c_col + 4] = rv[4];
                sm.s2.r_f[r0][c_col + 5] = rv[5];
                sm.s2.r_f[r1][c_col + 4] = rv[6];
                sm.s2.r_f[r1][c_col + 5] = rv[7];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    rmax = fmaxf(rmax, fabsf(rv[i]));
                    if (!isfinite(rv[i])) rbad = 1u;
                }
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, step));
                rbad |= __shfl_xor_sync(0xffffffffu, rbad, step);
            }
            if (lane == 0) {
                float sc, inv;
                bool ok = false;
                pow2_norm(rmax, sc, inv, ok);
                sm.blk_sc[rb]  = sc;
                sm.blk_inv[rb] = inv;
                sm.blk_ok[rb]  = (ok && rbad == 0u) ? 1u : 0u;
            }
        }
        __syncthreads(); // #3: k_h (s0) dead, kt_h (s1) & r_f (s2) & blk_sc ready!

        // ---- Phase 2: Quantize r_f -> x_h, then Delta = solve @ R -> d_f ----
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx  = tid + u * 256;
            const int r    = idx >> 3;
            const int col4 = idx & 7;
            const float sc = sm.blk_sc[r >> 4];
            const half2 h0 = __floats2half2_rn(sm.s2.r_f[r][col4 * 4 + 0] * sc,
                                               sm.s2.r_f[r][col4 * 4 + 1] * sc);
            const half2 h1 = __floats2half2_rn(sm.s2.r_f[r][col4 * 4 + 2] * sc,
                                               sm.s2.r_f[r][col4 * 4 + 3] * sc);
            sm.s0.p24.x_h[r][swiz_v32(r, col4)] = make_uint2(
                *reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
        }
        __syncthreads(); // #4: r_h ready

        {
            const int rb               = warp >> 1;
            const int m_sub            = warp & 1;
            float d_acc[8]{};
            const std::uint32_t s_mask = ct.solve_fp32_mask;
            for (int cb = 0; cb <= rb; ++cb) {
                const int blk       = lower_block_id(rb, cb);
                const float m_inv   = ct.solve_blk_inv[blk];
                const bool fp32_blk = ((s_mask >> blk) & 1u) != 0u;
                if (m_inv == 0.f && !fp32_blk) continue;
                const bool use_hmma = (!fp32_blk) && (sm.blk_ok[cb] != 0u);
                accumulate_subblock_8x32(d_acc, ct.solve_h[blk], fb.solve_f[blk], m_inv, use_hmma,
                                         sm.s0.p24.x_h, sm.s2.r_f, cb, m_sub, sm.blk_inv[cb], a_row,
                                         c_row0, c_row1, c_col, t, b_col4);
            }
            const int r0                 = warp * 8 + c_row0;
            const int r1                 = warp * 8 + c_row1;
            sm.s0.p24.d_f[r0][c_col + 0] = d_acc[0];
            sm.s0.p24.d_f[r0][c_col + 1] = d_acc[1];
            sm.s0.p24.d_f[r1][c_col + 0] = d_acc[2];
            sm.s0.p24.d_f[r1][c_col + 1] = d_acc[3];
            sm.s0.p24.d_f[r0][c_col + 4] = d_acc[4];
            sm.s0.p24.d_f[r0][c_col + 5] = d_acc[5];
            sm.s0.p24.d_f[r1][c_col + 4] = d_acc[6];
            sm.s0.p24.d_f[r1][c_col + 5] = d_acc[7];

            const float sf0 = sm.suffix[r0];
            const float sf1 = sm.suffix[r1];
            float mds = 0.f, md = 0.f;
            unsigned dbad = 0u, dsbad = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float sf  = (i & 2) ? sf1 : sf0;
                const float dv  = d_acc[i];
                const float dsv = dv * sf;
                md              = fmaxf(md, fabsf(dv));
                mds             = fmaxf(mds, fabsf(dsv));
                if (!isfinite(dv)) dbad = 1u;
                if (!isfinite(dsv)) dsbad = 1u;
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                md  = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, step));
                mds = fmaxf(mds, __shfl_xor_sync(0xffffffffu, mds, step));
                dbad |= __shfl_xor_sync(0xffffffffu, dbad, step);
                dsbad |= __shfl_xor_sync(0xffffffffu, dsbad, step);
            }
            if (lane == 0) {
                sm.wmax[warp]   = mds;
                sm.wmax2[warp]  = md;
                sm.wflag[warp]  = dbad;
                sm.wflag2[warp] = dsbad;
            }
        }
        __syncthreads(); // #5: d_f & warp stats ready; r_f (s2) and r_h (s0.p24.x_h) dead!

        // ---- Phase 3: Stage ds_h & d_h + sm.blk_{inv,ok} ----
        float max_ds    = 0.f;
        unsigned bad_ds = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            max_ds = fmaxf(max_ds, sm.wmax[w]);
            bad_ds |= sm.wflag2[w];
        }
        float sc_ds, inv_ds;
        bool ok_ds = false;
        pow2_norm(max_ds, sc_ds, inv_ds, ok_ds);
        ok_ds = ok_ds && (bad_ds == 0u);

        if (tid < 4) {
            float sc, inv;
            bool ok = false;
            pow2_norm(fmaxf(sm.wmax2[2 * tid], sm.wmax2[2 * tid + 1]), sc, inv, ok);
            sm.blk_sc[tid]  = sc;
            sm.blk_inv[tid] = inv;
            sm.blk_ok[tid]  = (ok && ((sm.wflag[2 * tid] | sm.wflag[2 * tid + 1]) == 0u)) ? 1u : 0u;
        }
        float dsc_u[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int b = (tid >> 7) + u * 2;
            float sc, inv;
            bool ok = false;
            pow2_norm(fmaxf(sm.wmax2[2 * b], sm.wmax2[2 * b + 1]), sc, inv, ok);
            dsc_u[u] = sc;
        }

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx     = tid + u * 256;
            const int r       = idx >> 3;
            const int col4    = idx & 7;
            const int c4      = col4 * 4;
            const float sf    = sm.suffix[r];
            const float d0    = sm.s0.p24.d_f[r][c4 + 0];
            const float d1    = sm.s0.p24.d_f[r][c4 + 1];
            const float d2    = sm.s0.p24.d_f[r][c4 + 2];
            const float d3    = sm.s0.p24.d_f[r][c4 + 3];
            const half2 ds0   = __floats2half2_rn((d0 * sf) * sc_ds, (d1 * sf) * sc_ds);
            const half2 ds1   = __floats2half2_rn((d2 * sf) * sc_ds, (d3 * sf) * sc_ds);
            const int sw      = swiz_v32(r, col4);
            sm.s2.ds_h[r][sw] = make_uint2(*reinterpret_cast<const unsigned*>(&ds0),
                                           *reinterpret_cast<const unsigned*>(&ds1));
            const float dsc   = dsc_u[u];
            const half2 dh0   = __floats2half2_rn(d0 * dsc, d1 * dsc);
            const half2 dh1   = __floats2half2_rn(d2 * dsc, d3 * dsc);
            sm.s0.p24.x_h[r][sw] = make_uint2(*reinterpret_cast<const unsigned*>(&dh0),
                                              *reinterpret_cast<const unsigned*>(&dh1));
        }
        __syncthreads(); // #6: ds_h, d_h & sm.blk_{inv,ok} ready; sm.v_b & sm.wmax[0..3] dead!

        // ---- Phase 4: TRUE 4+4 BALANCED ROLE-SPLIT (Warps 0..3 State+max || Warps 4..7 Output->SMEM) ----
        if (warp < 4) {
            const float decay = sm.prefix[kChunkSize64 - 1];
            float ms          = 0.f;
            if (__builtin_expect(ok_k && ok_ds, true)) {
                float upd[4][8]{};
#pragma unroll 2
                for (int k = 0; k < kChunkSize64; k += 8) {
                    const int br0  = k + t;
                    const int br1  = k + 4 + t;
                    const uint2 b0 = sm.s2.ds_h[br0][swiz_v32(br0, b_col4)];
                    const uint2 b1 = sm.s2.ds_h[br1][swiz_v32(br1, b_col4)];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int kr   = w_k0 + mi * 8 + a_row;
                        const uint4 a8 = *reinterpret_cast<const uint4*>(
                            sm.s1.kt_h + kr * kChunkSize64 + swiz_t64(kr, k));
                        hmma_rr(upd[mi], a8.x, a8.y, b0.x, b0.y);
                        hmma_rr(upd[mi], a8.z, a8.w, b1.x, b1.y);
                    }
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float sv =
                            fmaf(state[mi][i], decay, (upd[mi][i] * inv_k) * inv_ds);
                        state[mi][i] = sv;
                        ms           = fmaxf(ms, fabsf(sv));
                    }
            } else {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r0 = w_k0 + mi * 8 + c_row0;
                    const int r1 = w_k0 + mi * 8 + c_row1;
                    float u[8]{};
                    for (int k = 0; k < kChunkSize64; ++k) {
                        const int tok = c * kChunkSize64 + k;
                        if (tok >= args.tokens) break;
                        const float sf = sm.suffix[k];
                        float kr0, kr1;
                        if (ok_k) {
                            kr0 = __half2float(sm.s1.kt_h[r0 * kChunkSize64 + swiz_t64(r0, k)]) *
                                  inv_k;
                            kr1 = __half2float(sm.s1.kt_h[r1 * kChunkSize64 + swiz_t64(r1, k)]) *
                                  inv_k;
                        } else {
                            const auto ko = (std::int64_t(tok) * args.qk_heads + qh) * kStateDim;
                            kr0           = __bfloat162float(args.k[ko + r0]);
                            kr1           = __bfloat162float(args.k[ko + r1]);
                        }
                        const float ds0 = sm.s0.p24.d_f[k][c_col + 0] * sf;
                        const float ds1 = sm.s0.p24.d_f[k][c_col + 1] * sf;
                        const float ds4 = sm.s0.p24.d_f[k][c_col + 4] * sf;
                        const float ds5 = sm.s0.p24.d_f[k][c_col + 5] * sf;
                        u[0]            = fmaf(kr0, ds0, u[0]);
                        u[1]            = fmaf(kr0, ds1, u[1]);
                        u[2]            = fmaf(kr1, ds0, u[2]);
                        u[3]            = fmaf(kr1, ds1, u[3]);
                        u[4]            = fmaf(kr0, ds4, u[4]);
                        u[5]            = fmaf(kr0, ds5, u[5]);
                        u[6]            = fmaf(kr1, ds4, u[6]);
                        u[7]            = fmaf(kr1, ds5, u[7]);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float sv = fmaf(state[mi][i], decay, u[i]);
                        state[mi][i]   = sv;
                        ms             = fmaxf(ms, fabsf(sv));
                    }
                }
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1)
                ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, step));
            if (lane == 0) sm.wmax[warp] = ms;
        } else {
            const std::uint32_t m_mask = ct.mqk_fp32_mask;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int rb = (m == 0) ? p_rb0 : p_rb1;
                float o_acc[8]{};
                for (int cb = 0; cb <= rb; ++cb) {
                    const int blk       = lower_block_id(rb, cb);
                    const float m_inv   = ct.mqk_blk_inv[blk];
                    const bool fp32_blk = ((m_mask >> blk) & 1u) != 0u;
                    if (m_inv == 0.f && !fp32_blk) continue;
                    const bool use_hmma = (!fp32_blk) && (sm.blk_ok[cb] != 0u);
                    accumulate_subblock_8x32(o_acc, ct.mqk_h[blk], fb.mqk_f[blk], m_inv, use_hmma,
                                             sm.s0.p24.x_h, sm.s0.p24.d_f, cb, p_ms, sm.blk_inv[cb],
                                             a_row, c_row0, c_row1, c_col, t, b_col4);
                }
                const int r0    = rb * 16 + p_ms * 8 + c_row0;
                const int r1    = rb * 16 + p_ms * 8 + c_row1;
                const float qp0 = sm.query_prefix[r0];
                const float qp1 = sm.query_prefix[r1];
                *reinterpret_cast<__nv_bfloat162*>(&sm.v_b[r0][c_col + 0]) = common::bf16x2_rn(
                    (qp0 * acc_qh[m][0] + o_acc[0]) * args.scale,
                    (qp0 * acc_qh[m][1] + o_acc[1]) * args.scale);
                *reinterpret_cast<__nv_bfloat162*>(&sm.v_b[r0][c_col + 4]) = common::bf16x2_rn(
                    (qp0 * acc_qh[m][4] + o_acc[4]) * args.scale,
                    (qp0 * acc_qh[m][5] + o_acc[5]) * args.scale);
                *reinterpret_cast<__nv_bfloat162*>(&sm.v_b[r1][c_col + 0]) = common::bf16x2_rn(
                    (qp1 * acc_qh[m][2] + o_acc[2]) * args.scale,
                    (qp1 * acc_qh[m][3] + o_acc[3]) * args.scale);
                *reinterpret_cast<__nv_bfloat162*>(&sm.v_b[r1][c_col + 4]) = common::bf16x2_rn(
                    (qp1 * acc_qh[m][6] + o_acc[6]) * args.scale,
                    (qp1 * acc_qh[m][7] + o_acc[7]) * args.scale);
            }
        }
        __syncthreads(); // #7 (6th loop barrier): sm.v_b output & next sm.wmax[0..3] ready!

        // 100% coalesced uint2 output flush (same (r, col) per thread as next chunk's V load -> 0 WAR!).
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + u * 256;
            const int r   = idx >> 3;
            const int col = (idx & 7) << 2;
            const int tok = c * kChunkSize64 + r;
            if (tok < args.tokens) {
                common::store_vec(args.out +
                                      (std::int64_t(tok) * args.value_heads + head) * kStateDim +
                                      v0 + col,
                                  *reinterpret_cast<const uint2*>(&sm.v_b[r][col]));
            }
        }
    }

    if (warp < 4) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = w_k0 + mi * 8 + c_row0;
            const int r1 = w_k0 + mi * 8 + c_row1;
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 0) * kStateDim + r0,
                state[mi][0]);
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 1) * kStateDim + r0,
                state[mi][1]);
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 0) * kStateDim + r1,
                state[mi][2]);
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 1) * kStateDim + r1,
                state[mi][3]);
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 4) * kStateDim + r0,
                state[mi][4]);
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 5) * kStateDim + r0,
                state[mi][5]);
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 4) * kStateDim + r1,
                state[mi][6]);
            common::store_state_scalar(
                state_out + state_base + dst_off + std::int64_t(v0 + c_col + 5) * kStateDim + r1,
                state[mi][7]);
        }
    }
}

void ensure_chunk64_carveout() {
    static const bool configured = []() {
        (void)cudaFuncSetAttribute(prepare64_kernel<false>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(prepare64_kernel<true>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(recurrence64_kernel<float>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(recurrence64_kernel<__nv_bfloat16>,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)configured;
}

} // namespace

void launch_chunk64(const RecurrenceOperands& args, QkChunk64* qk, ControlChunk64* control,
                    ControlFallback64* fallback, bool normalize_qk, cudaStream_t stream) {
    ensure_chunk64_carveout();
    const int total_chunks = chunk64_count(args.tokens);
    const int rec_blocks   = args.value_heads * (kStateDim / 32);

    for (int chunk_off = 0; chunk_off < total_chunks; chunk_off += kMaxWindowChunks64) {
        const int win_chunks = std::min(kMaxWindowChunks64, total_chunks - chunk_off);
        const int prep_grid  = args.qk_heads * win_chunks;
        if (normalize_qk) {
            prepare64_kernel<true>
                <<<prep_grid, 256, 0, stream>>>(args, qk, control, fallback, chunk_off, win_chunks);
        } else {
            prepare64_kernel<false>
                <<<prep_grid, 256, 0, stream>>>(args, qk, control, fallback, chunk_off, win_chunks);
        }
        CUDA_CHECK(cudaGetLastError());

        const bool read_dest = (chunk_off > 0);
        if (args.state_dtype == DType::BF16) {
            recurrence64_kernel<__nv_bfloat16><<<rec_blocks, 256, 0, stream>>>(
                args, qk, control, fallback, chunk_off, win_chunks, read_dest);
        } else {
            recurrence64_kernel<float><<<rec_blocks, 256, 0, stream>>>(
                args, qk, control, fallback, chunk_off, win_chunks, read_dest);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail::gated_delta_net::v100
