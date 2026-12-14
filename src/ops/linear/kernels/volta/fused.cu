#include "ninfer/ops/volta_fused.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/kernels/volta/prepared_qpn.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/projected_conv.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <variant>

namespace ninfer::ops {
namespace {

using namespace detail;

template <int Count>
struct GmSegmentedOutput {
    __nv_bfloat16* d0 = nullptr;
    __nv_bfloat16* d1 = nullptr;
    __nv_bfloat16* d2 = nullptr;
    __nv_bfloat16* d3 = nullptr;
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        if (row < r0) {
            d0[std::int64_t(token) * r0 + row] = common::bf16_rn(value);
            return;
        }
        row -= r0;
        if constexpr (Count >= 2) {
            if (row < r1) {
                d1[std::int64_t(token) * r1 + row] = common::bf16_rn(value);
                return;
            }
            row -= r1;
        }
        if constexpr (Count >= 3) {
            if (row < r2) {
                d2[std::int64_t(token) * r2 + row] = common::bf16_rn(value);
                return;
            }
            row -= r2;
        }
        if constexpr (Count >= 4) {
            if (row < r3) {
                d3[std::int64_t(token) * r3 + row] = common::bf16_rn(value);
            }
        }
    }
};

template <int Tiles>
struct GmHalfOutput {
    half* gm;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int group        = row >> 4;
        const int khalf        = (row >> 3) & 1;
        const int sub          = row & 7;
        const int tile         = token >> 3;
        const int r            = token & 7;
        const std::int64_t idx = (((std::int64_t(group) * Tiles + tile) * 2 + khalf) * 8 + r) * 8 +
                                 sub;
        gm[idx] = __float2half_rn(__bfloat162float(common::bf16_rn(value)));
    }

    __device__ __forceinline__ void store_zero(int row, int token) const {
        const int group        = row >> 4;
        const int khalf        = (row >> 3) & 1;
        const int sub          = row & 7;
        const int tile         = token >> 3;
        const int r            = token & 7;
        const std::int64_t idx = (((std::int64_t(group) * Tiles + tile) * 2 + khalf) * 8 + r) * 8 +
                                 sub;
        gm[idx] = __ushort_as_half(0);
    }
};

struct GmSwiGluPairEpilogue {
    template <class Output>
    __device__ __forceinline__ void apply_pair(const Output& output, int row, int token, float gate,
                                               float up) const {
        output.store(row, token, common::silu(gate) * up);
    }
};

template <int Tiles>
__launch_bounds__(640, 2) __global__
    void rmsnorm_offset_d5120_to_gm_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ weight,
                                           uint4* __restrict__ out_gm, int tokens, float eps) {
    constexpr int kBlock = 640;
    constexpr int kWarps = kBlock / 32;
    const int row        = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int tile       = row >> 3;
    const int r          = row & 7;
    const int group      = tid >> 1;
    const int khalf      = tid & 1;
    const std::int64_t vec =
        ((static_cast<std::int64_t>(group) * Tiles + tile) * 2 + khalf) * 8 + r;
    if (row >= tokens) {
        out_gm[vec] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint4 xv =
        __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(row) * 5120) + tid);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float sum      = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xp[j]);
        sum += xf.x * xf.x + xf.y * xf.y;
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    sum            = common::warp_reduce_sum(sum);
    __shared__ float warp_sums[kWarps];
    __shared__ float inv_shared;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float wsum = lane < kWarps ? warp_sums[lane] : 0.0f;
        wsum       = common::warp_reduce_sum(wsum);
        if (lane == 0) inv_shared = rsqrtf(wsum * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv = inv_shared;

    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 packed;
    auto* dst = reinterpret_cast<half2*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf         = __bfloat1622float2(xp[j]);
        const float2 wf         = __bfloat1622float2(wp[j]);
        const __nv_bfloat162 bf = common::bf16x2_rn(xf.x * inv * (wf.x + 1.0f),
                                                        xf.y * inv * (wf.y + 1.0f));
        dst[j]                  = __float22half2_rn(__bfloat1622float2(bf));
    }
    out_gm[vec] = packed;
}

template <int Tiles>
__launch_bounds__(256) __global__
    void sigmoid_mul_to_gm_kernel(const uint4* __restrict__ gate, const uint4* __restrict__ x,
                                  uint4* __restrict__ out_gm, int k_vecs, int tokens) {
    const int row  = static_cast<int>(blockIdx.x);
    const int tile = row >> 3;
    const int r    = row & 7;
    if (row >= tokens) {
        for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += 256) {
            const int group = v >> 1;
            const int khalf = v & 1;
            const std::int64_t dst =
                ((static_cast<std::int64_t>(group) * Tiles + tile) * 2 + khalf) * 8 + r;
            out_gm[dst] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const std::int64_t row_base = static_cast<std::int64_t>(row) * k_vecs;
    for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += 256) {
        const uint4 gv = __ldg(gate + row_base + v);
        const uint4 xv = __ldg(x + row_base + v);
        const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint4 packed;
        auto* dst = reinterpret_cast<half2*>(&packed);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf         = __bfloat1622float2(xp[j]);
            const float2 gf         = __bfloat1622float2(gp[j]);
            const __nv_bfloat162 bf = common::bf16x2_rn(xf.x * common::sigmoid(gf.x),
                                                            xf.y * common::sigmoid(gf.y));
            dst[j]                  = __float22half2_rn(__bfloat1622float2(bf));
        }
        const int group = v >> 1;
        const int khalf = v & 1;
        const std::int64_t out_idx =
            ((static_cast<std::int64_t>(group) * Tiles + tile) * 2 + khalf) * 8 + r;
        out_gm[out_idx] = packed;
    }
}

template <int Tiles>
__launch_bounds__(128) __global__
    void silu_gated_rmsnorm_d128_to_gm_kernel(const __nv_bfloat162* __restrict__ o,
                                              const __nv_bfloat162* __restrict__ weight,
                                              const __nv_bfloat162* __restrict__ z,
                                              half* __restrict__ out_gm, int heads, int tokens,
                                              float eps) {
    constexpr int kWarpsPerBlock = 4;
    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int flat_row           = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    const int total_rows         = Tiles * 8 * heads;
    if (flat_row >= total_rows) return;
    const int token = flat_row / heads;
    const int head  = flat_row - token * heads;
    const int tile  = token >> 3;
    const int r     = token & 7;

    auto write_pair = [&](int local_d, half2 val) {
        const int chan  = head * 128 + local_d;
        const int group = chan >> 4;
        const int khalf = (chan >> 3) & 1;
        const int sub   = chan & 7;
        const std::int64_t off =
            (((static_cast<std::int64_t>(group) * Tiles + tile) * 2 + khalf) * 8 + r) * 8 + sub;
        *reinterpret_cast<half2*>(out_gm + off) = val;
    };

    if (token >= tokens) {
        const half2 zero = __half2half2(__ushort_as_half(0));
        write_pair(lane * 2, zero);
        write_pair(lane * 2 + 64, zero);
        return;
    }

    const std::int64_t row_base = static_cast<std::int64_t>(flat_row) * 64;
    const float2 x0             = __bfloat1622float2(o[row_base + lane]);
    const float2 x1             = __bfloat1622float2(o[row_base + lane + 32]);
    float sum                   = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum                         = common::warp_reduce_sum(sum);
    float inv                   = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
    inv                         = __shfl_sync(common::kFullWarpMask, inv, 0);

    const float2 w0 = __bfloat1622float2(weight[lane]);
    const float2 w1 = __bfloat1622float2(weight[lane + 32]);
    const float2 z0 = __bfloat1622float2(z[row_base + lane]);
    const float2 z1 = __bfloat1622float2(z[row_base + lane + 32]);

    const __nv_bfloat162 b0 = common::bf16x2_rn(x0.x * inv * w0.x * common::silu(z0.x),
                                                    x0.y * inv * w0.y * common::silu(z0.y));
    const __nv_bfloat162 b1 = common::bf16x2_rn(x1.x * inv * w1.x * common::silu(z1.x),
                                                    x1.y * inv * w1.y * common::silu(z1.y));
    write_pair(lane * 2, __float22half2_rn(__bfloat1622float2(b0)));
    write_pair(lane * 2 + 64, __float22half2_rn(__bfloat1622float2(b1)));
}

// Single-wave pre-unpacked GDN norm + a/b control projection emitting GroupMajor FP16.
// Threads * 8 == D (640 * 8 == 5120) so aw/bw/nw are loaded ONCE per CTA across all Tile tokens,
// reducing scalar-per-token partials immediately to keep registers low (zero spills).
template <int Tiles, int Tile, int Threads>
__global__ __launch_bounds__(Threads) void gdn_norm_control_to_gm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ nw,
    const __nv_bfloat16* __restrict__ aw, const __nv_bfloat16* __restrict__ bw,
    const float* __restrict__ alog, const float* __restrict__ bias, uint4* __restrict__ out_gm,
    float* __restrict__ g, float* __restrict__ beta, int tokens, float eps) {
    constexpr int D = 5120, H = 48, Warps = Threads / 32;
    static_assert(Threads * 8 == D);
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int head  = static_cast<int>(blockIdx.x);
    const int first = static_cast<int>(blockIdx.y) * Tile;

    __shared__ float partial[3][Tile][Warps], inverse[Tile];
    const int active_tile = max(0, min(Tile, tokens - first));
    if (active_tile > 0) {
        const int base = tid * 8;
        const int4 av  = __ldcs(reinterpret_cast<const int4*>(aw + std::int64_t(head) * D + base));
        const int4 bv  = __ldcs(reinterpret_cast<const int4*>(bw + std::int64_t(head) * D + base));
        const int4 nv  = __ldg(reinterpret_cast<const int4*>(nw + base));
        const auto* ap = reinterpret_cast<const unsigned*>(&av);
        const auto* bp = reinterpret_cast<const unsigned*>(&bv);
        const auto* np = reinterpret_cast<const unsigned*>(&nv);
        float2 a_f[4], b_f[4], n_f[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            a_f[p]         = common::bf16x2_bits_to_float2(ap[p]);
            b_f[p]         = common::bf16x2_bits_to_float2(bp[p]);
            const float2 n = common::bf16x2_bits_to_float2(np[p]);
            n_f[p]         = make_float2(1.0f + n.x, 1.0f + n.y);
        }
        for (int t = 0; t < active_tile; ++t) {
            const int4 xv  = common::load_vec<int4>(x + std::int64_t(first + t) * D + base);
            const auto* xp = reinterpret_cast<const unsigned*>(&xv);
            float aa = 0.0f, bb = 0.0f, ss = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 v = common::bf16x2_bits_to_float2(xp[p]);
                const float z0 = v.x * n_f[p].x;
                const float z1 = v.y * n_f[p].y;
                aa             = fmaf(a_f[p].x, z0, aa);
                aa             = fmaf(a_f[p].y, z1, aa);
                bb             = fmaf(b_f[p].x, z0, bb);
                bb             = fmaf(b_f[p].y, z1, bb);
                ss             = fmaf(v.x, v.x, ss);
                ss             = fmaf(v.y, v.y, ss);
            }
            aa = common::warp_reduce_sum(aa);
            bb = common::warp_reduce_sum(bb);
            ss = common::warp_reduce_sum(ss);
            if (lane == 0) {
                partial[0][t][warp] = aa;
                partial[1][t][warp] = bb;
                partial[2][t][warp] = ss;
            }
        }
    }
    __syncthreads();
    if (tid < active_tile) {
        float a = 0.0f, b = 0.0f, s = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            a += partial[0][tid][w];
            b += partial[1][tid][w];
            s += partial[2][tid][w];
        }
        const float inv = rsqrtf(s * (1.0f / 5120.0f) + eps);
        inverse[tid]    = inv;
        const auto i    = std::int64_t(first + tid) * H + head;
        g[i]            = -expf(alog[head]) * common::softplus(a * inv + bias[head]);
        beta[i]         = common::sigmoid(b * inv);
    }
    __syncthreads();

    // Disjoint 8-element uint4 slices across the 48 heads (640 vectors -> 14 vectors/head),
    // parallelized across both vectors and Tile tokens (14 * Tile <= 112 threads).
    constexpr int kVecsTotal   = D / 8;                    // 640
    constexpr int kVecsPerHead = (kVecsTotal + H - 1) / H; // 14
    if (tid < kVecsPerHead * Tile) {
        const int v_local = tid % kVecsPerHead;
        const int t       = tid / kVecsPerHead;
        const int v       = head * kVecsPerHead + v_local;
        const int row     = first + t;
        if (v < kVecsTotal && row < Tiles * 8) {
            const int group = v >> 1;
            const int khalf = v & 1;
            const int tile  = row >> 3;
            const int r     = row & 7;
            const std::int64_t dst =
                ((static_cast<std::int64_t>(group) * Tiles + tile) * 2 + khalf) * 8 + r;
            if (row >= tokens) {
                out_gm[dst] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const uint4 nv  = __ldg(reinterpret_cast<const uint4*>(nw) + v);
                const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(row) * D) + v);
                const auto* np  = reinterpret_cast<const __nv_bfloat162*>(&nv);
                const auto* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float inv = inverse[t];
                uint4 packed;
                auto* hdst = reinterpret_cast<half2*>(&packed);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 n          = __bfloat1622float2(np[j]);
                    const float2 xf         = __bfloat1622float2(xp[j]);
                    const __nv_bfloat162 bf = common::bf16x2_rn(xf.x * inv * (1.0f + n.x),
                                                                    xf.y * inv * (1.0f + n.y));
                    hdst[j]                 = __float22half2_rn(__bfloat1622float2(bf));
                }
                out_gm[dst] = packed;
            }
        }
    }
}

template <int Tiles, int Warps, bool Paired, class Operands, class Output, class Epilogue>
void launch_gm_kernel(Operands p, const uint4* gm_u4, Output output, Epilogue epilogue,
                      cudaStream_t stream) {
    volta_gm_qpn<Tiles, Warps, 1, Paired>
        <<<static_cast<unsigned>((p.rows + 31) / 32), Warps * 32, 0, stream>>>(p, gm_u4, output,
                                                                               epilogue);
}

template <int Tiles, bool Paired, class Operands, class Output, class Epilogue>
void dispatch_gm_tiles(Operands p, const uint4* gm_u4, Output output, Epilogue epilogue,
                       cudaStream_t stream) {
    if constexpr (std::is_same_v<Operands, VoltaPackedFp8>) {
        if constexpr (Tiles == 1) {
            if (!Paired && p.rows == 16384 && p.k == 5120)
                launch_gm_kernel<1, 4, Paired>(p, gm_u4, output, epilogue, stream);
            else if (!Paired && p.rows <= 5120 && p.k >= 16384)
                launch_gm_kernel<1, 16, Paired>(p, gm_u4, output, epilogue, stream);
            else if (p.rows <= 34816)
                launch_gm_kernel<1, 8, Paired>(p, gm_u4, output, epilogue, stream);
            else
                launch_gm_kernel<1, 4, Paired>(p, gm_u4, output, epilogue, stream);
        } else {
            if (p.rows <= 34816)
                launch_gm_kernel<2, 8, Paired>(p, gm_u4, output, epilogue, stream);
            else
                launch_gm_kernel<2, 4, Paired>(p, gm_u4, output, epilogue, stream);
        }
    } else {
        if constexpr (Tiles == 1) {
            if (p.k >= 4096)
                launch_gm_kernel<1, 16, Paired>(p, gm_u4, output, epilogue, stream);
            else
                launch_gm_kernel<1, 8, Paired>(p, gm_u4, output, epilogue, stream);
        } else {
            launch_gm_kernel<2, 8, Paired>(p, gm_u4, output, epilogue, stream);
        }
    }
}

template <bool Paired, class Output, class Epilogue>
void launch_gm_linear(const void* gm_x, int k, int tokens, const Weight& w, Output output,
                      Epilogue epilogue, cudaStream_t stream) {
    const auto* gm_u4 = static_cast<const uint4*>(gm_x);
    if (w.qtype == QType::NVFP4) {
        VoltaPackedNvfp4 op{};
        op.codes  = static_cast<const std::uint8_t*>(w.qdata);
        op.scales = static_cast<const std::uint8_t*>(w.scales);
        op.rows   = w.n;
        op.k      = k;
        op.tokens = tokens;
        op.alpha  = 1.0f / w.weight_scale;
        if (tokens <= 8)
            dispatch_gm_tiles<1, Paired>(op, gm_u4, output, epilogue, stream);
        else
            dispatch_gm_tiles<2, Paired>(op, gm_u4, output, epilogue, stream);
    } else {
        VoltaPackedFp8 op{};
        op.codes  = static_cast<const std::uint8_t*>(w.qdata);
        op.scales = static_cast<const __nv_bfloat16*>(w.scales);
        op.rows   = w.n;
        op.k      = k;
        op.tokens = tokens;
        if (tokens <= 8)
            dispatch_gm_tiles<1, Paired>(op, gm_u4, output, epilogue, stream);
        else
            dispatch_gm_tiles<2, Paired>(op, gm_u4, output, epilogue, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ int qpn_prepack_row(std::int64_t tile, int lane) {
    return static_cast<int>(tile * 32) + ((lane >> 2) & 3) * 8 + (lane & 3) +
           ((lane & 16) ? 4 : 0);
}

// Q8 codes: [N/32 tile][K/128 block][8 16B slices][lane] (512B coalesced warp loads).
__global__ void prepack_q8_codes_kernel(const std::uint8_t* __restrict__ input,
                                        std::uint8_t* __restrict__ output, int n, int k) {
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blocks         = k / 128;
    const std::int64_t count = static_cast<std::int64_t>(n / 32) * blocks * 8 * 32;
    if (idx >= count) return;
    const int lane           = static_cast<int>(idx & 31);
    const int slice          = static_cast<int>((idx >> 5) & 7);
    const std::int64_t tb    = idx >> 8;
    const int block          = static_cast<int>(tb % blocks);
    const std::int64_t tile  = tb / blocks;
    const int row            = qpn_prepack_row(tile, lane);
    reinterpret_cast<uint4*>(output)[idx] = *reinterpret_cast<const uint4*>(
        input + static_cast<std::int64_t>(row) * k + block * 128 + slice * 16);
}

// Q8 scales: [N/32 tile][K/128 block][lane] x 4 FP16 (256B coalesced warp loads).
__global__ void prepack_q8_scales_kernel(const std::uint8_t* __restrict__ input,
                                         std::uint8_t* __restrict__ output, int n, int k) {
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blocks         = k / 128;
    const std::int64_t count = static_cast<std::int64_t>(n / 32) * blocks * 32;
    if (idx >= count) return;
    const int lane                = static_cast<int>(idx & 31);
    const std::int64_t tb         = idx >> 5;
    const int block               = static_cast<int>(tb % blocks);
    const std::int64_t tile       = tb / blocks;
    const int row                 = qpn_prepack_row(tile, lane);
    const std::int64_t row_sbytes = static_cast<std::int64_t>(k / 32) * 2;
    reinterpret_cast<uint2*>(output)[idx] = *reinterpret_cast<const uint2*>(
        input + static_cast<std::int64_t>(row) * row_sbytes + block * 8);
}

// Q4 codes: [N/32 tile][K/64 group][half(0..1)][lane] x 16B (512B coalesced warp loads).
__global__ void prepack_q4_codes_kernel(const std::uint8_t* __restrict__ input,
                                        std::uint8_t* __restrict__ output, int n,
                                        std::int64_t groups) {
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t count = static_cast<std::int64_t>(n / 32) * groups * 64;
    if (idx >= count) return;
    const int lane           = static_cast<int>(idx & 31);
    const int half_idx       = static_cast<int>((idx >> 5) & 1);
    const std::int64_t tg    = idx >> 6;
    const std::int64_t group = tg % groups;
    const std::int64_t tile  = tg / groups;
    const int row            = qpn_prepack_row(tile, lane);
    const auto* src          = reinterpret_cast<const uint4*>(
                          input + (static_cast<std::int64_t>(row) * groups + group) * 32) +
                      half_idx;
    reinterpret_cast<uint4*>(output)[idx] = *src;
}

// Q4 scales: [N/32 tile][K/64 group][lane] x 2B (64B coalesced warp loads).
__global__ void prepack_q4_scales_kernel(const std::uint16_t* __restrict__ input,
                                         std::uint16_t* __restrict__ output, int n,
                                         std::int64_t groups) {
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t count = static_cast<std::int64_t>(n / 32) * groups * 32;
    if (idx >= count) return;
    const int lane           = static_cast<int>(idx & 31);
    const std::int64_t tg    = idx >> 5;
    const std::int64_t group = tg % groups;
    const std::int64_t tile  = tg / groups;
    output[idx] = input[static_cast<std::int64_t>(qpn_prepack_row(tile, lane)) * groups + group];
}

__global__ void prepack_fp8_codes_chunk_kernel(const uint4* __restrict__ src,
                                               uint4* __restrict__ dst, int row_begin,
                                               int chunk_rows, int k_groups) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * 256 + static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t total = static_cast<std::int64_t>(chunk_rows) * k_groups;
    if (idx >= total) return;
    const int local_row = static_cast<int>(idx / k_groups);
    const int group     = static_cast<int>(idx % k_groups);
    const int tile      = local_row >> 5;
    const int r32       = local_row & 31;
    const int lane      = ((r32 >> 3) * 4) + (r32 & 3) + (((r32 & 7) >> 2) << 4);
    const std::int64_t src_off = static_cast<std::int64_t>(row_begin + local_row) * k_groups + group;
    const std::int64_t dst_off = (static_cast<std::int64_t>(tile) * k_groups + group) * 32 + lane;
    dst[dst_off]               = __ldg(src + src_off);
}

struct ScopedTempCudaBuffer {
    void* ptr = nullptr;
    explicit ScopedTempCudaBuffer(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&ptr, bytes)); }
    ~ScopedTempCudaBuffer() {
        if (ptr) (void)cudaFree(ptr);
    }
    ScopedTempCudaBuffer(const ScopedTempCudaBuffer&)            = delete;
    ScopedTempCudaBuffer& operator=(const ScopedTempCudaBuffer&) = delete;
};

} // namespace

void volta_prepack_q8_qpn(Weight& weight, CudaExecutionView execution) {
    if (weight.qtype != QType::Q8_G32_FP16)
        throw std::invalid_argument("volta_prepack_q8_qpn: expected Q8_G32_FP16 weight");
    if (weight.layout == QuantLayout::VoltaQpn) return;
    const int n = weight.n, k = weight.k;
    if (weight.layout != QuantLayout::RowSplit || n <= 0 || k <= 0 || n % 32 != 0 || k % 128 != 0 ||
        weight.padded_shape[1] != k || weight.qdata == nullptr || weight.scales == nullptr)
        throw std::invalid_argument("volta_prepack_q8_qpn: requires aligned N%32 K%128 RowSplit");

    const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    const std::size_t scale_bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 32) * 2;
    const cudaStream_t stream     = execution.stream();
    ScopedTempCudaBuffer scratch(code_bytes);

    const std::int64_t code_items = static_cast<std::int64_t>(n / 32) * (k / 128) * 8 * 32;
    prepack_q8_codes_kernel<<<static_cast<unsigned>((code_items + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(weight.qdata), static_cast<std::uint8_t*>(scratch.ptr), n,
        k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.qdata), scratch.ptr, code_bytes,
                               cudaMemcpyDeviceToDevice, stream));

    const std::int64_t scale_items = static_cast<std::int64_t>(n / 32) * (k / 128) * 32;
    prepack_q8_scales_kernel<<<static_cast<unsigned>((scale_items + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(weight.scales), static_cast<std::uint8_t*>(scratch.ptr), n,
        k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.scales), scratch.ptr, scale_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    weight.layout = QuantLayout::VoltaQpn;
}

void volta_prepack_q4_qpn(Weight& weight, CudaExecutionView execution) {
    if (weight.qtype != QType::Q4_G64_FP16)
        throw std::invalid_argument("volta_prepack_q4_qpn: expected Q4_G64_FP16 weight");
    if (weight.layout == QuantLayout::VoltaQpn) return;
    const int n = weight.n, k = weight.k;
    if (weight.layout != QuantLayout::RowSplit || n <= 0 || k <= 0 || n % 32 != 0 || k % 64 != 0 ||
        weight.padded_shape[1] != k || weight.qdata == nullptr || weight.scales == nullptr)
        throw std::invalid_argument("volta_prepack_q4_qpn: requires aligned N%32 K%64 RowSplit");

    const std::int64_t groups     = k / 64;
    const std::int64_t items      = static_cast<std::int64_t>(n / 32) * groups * 32;
    const std::size_t code_bytes  = static_cast<std::size_t>(items) * 32;
    const std::size_t scale_bytes = static_cast<std::size_t>(items) * 2;
    const cudaStream_t stream     = execution.stream();
    ScopedTempCudaBuffer scratch(code_bytes);

    prepack_q4_codes_kernel<<<static_cast<unsigned>((items * 2 + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(weight.qdata), static_cast<std::uint8_t*>(scratch.ptr), n,
        groups);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.qdata), scratch.ptr, code_bytes,
                               cudaMemcpyDeviceToDevice, stream));

    prepack_q4_scales_kernel<<<static_cast<unsigned>((items + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint16_t*>(weight.scales),
        static_cast<std::uint16_t*>(scratch.ptr), n, groups);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.scales), scratch.ptr, scale_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    weight.layout = QuantLayout::VoltaQpn;
}

void volta_prepack_fp8_qpn(Weight& weight, CudaExecutionView execution) {
    if (weight.qtype != QType::FP8_E4M3FN_ROW_BF16)
        throw std::invalid_argument("volta_prepack_fp8_qpn: expected FP8_E4M3FN_ROW_BF16 weight");
    if (weight.layout == QuantLayout::VoltaQpn) return;
    const int n = weight.n, k = weight.k;
    if (weight.layout != QuantLayout::RowScale || n <= 0 || k <= 0 || (n % 32) != 0 ||
        (k % 128) != 0 || weight.qdata == nullptr || weight.scales == nullptr)
        throw std::invalid_argument("volta_prepack_fp8_qpn: requires aligned N%32 K%128 RowScale");

    // Prepack in <= 128 MiB row-tile chunks (always multiples of 32 rows) to bound peak scratch.
    constexpr std::size_t kMaxScratchBytes = std::size_t{128} << 20;
    const int k_groups                     = k / 16;
    const int max_tiles                    = std::max(1, static_cast<int>(kMaxScratchBytes / (32ULL * k)));
    const int chunk_cap_rows               = std::min(n, max_tiles * 32);
    const std::size_t scratch_bytes        = static_cast<std::size_t>(chunk_cap_rows) * k;
    const cudaStream_t stream              = execution.stream();
    ScopedTempCudaBuffer scratch(scratch_bytes);

    auto* codes_bytes = const_cast<std::uint8_t*>(static_cast<const std::uint8_t*>(weight.qdata));
    const auto* src_u4 = reinterpret_cast<const uint4*>(codes_bytes);
    auto* dst_u4       = static_cast<uint4*>(scratch.ptr);
    for (int row0 = 0; row0 < n; row0 += chunk_cap_rows) {
        const int chunk_rows     = std::min(chunk_cap_rows, n - row0);
        const std::int64_t items = static_cast<std::int64_t>(chunk_rows) * k_groups;
        prepack_fp8_codes_chunk_kernel<<<static_cast<unsigned>((items + 255) / 256), 256, 0,
                                         stream>>>(src_u4, dst_u4, row0, chunk_rows, k_groups);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(codes_bytes + static_cast<std::size_t>(row0) * k, scratch.ptr,
                                   static_cast<std::size_t>(chunk_rows) * k,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    weight.layout = QuantLayout::VoltaQpn;
}

namespace {

template <int Tiles>
__global__ __launch_bounds__(256) void stage_bf16_to_gm_kernel(
    const __nv_bfloat16* __restrict__ x, uint4* __restrict__ out_gm, int k, int tokens,
    int total_vecs) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= total_vecs) return;
    // idx layout: ((group * Tiles + tile) * 2 + khalf) * 8 + r
    const int r       = idx & 7;
    const int khalf   = (idx >> 3) & 1;
    const int gt      = idx >> 4;
    const int tile    = (Tiles == 1) ? 0 : (gt & 1);
    const int group   = (Tiles == 1) ? gt : (gt >> 1);
    const int token   = tile * 8 + r;
    if (token >= tokens) {
        out_gm[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const int kbase = group * 16 + khalf * 8;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
        x + static_cast<std::int64_t>(token) * k + kbase));
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    uint4 packed;
    auto* dst = reinterpret_cast<half2*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fv = __bfloat1622float2(pairs[j]);
        dst[j]          = __floats2half2_rn(fv.x, fv.y);
    }
    out_gm[idx] = packed;
}

struct StageScratchEntry {
    void* ptr            = nullptr;
    std::size_t capacity = 0;
};

struct StageKey {
    int device;
    cudaStream_t stream;
    bool operator==(const StageKey&) const = default;
};

struct StageKeyHash {
    std::size_t operator()(const StageKey& key) const noexcept {
        return std::hash<int>{}(key.device) ^
               (std::hash<std::uintptr_t>{}(reinterpret_cast<std::uintptr_t>(key.stream)) << 1);
    }
};

void* get_stage_scratch(cudaStream_t stream, std::size_t bytes) {
    constexpr std::size_t kMaxStageBytes = std::size_t{32768} * 16 * sizeof(half); // 1 MiB
    if (bytes > kMaxStageBytes) return nullptr;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    static std::mutex mutex;
    static std::unordered_map<StageKey, StageScratchEntry, StageKeyHash> buffers;
    const std::lock_guard<std::mutex> lock(mutex);
    auto& entry = buffers[{device, stream}];
    if (entry.ptr && entry.capacity >= bytes) return entry.ptr;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool exchanged       = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    if (!exchanged) (void)cudaGetLastError();
    if (!entry.ptr) {
        if (cudaMalloc(&entry.ptr, kMaxStageBytes) != cudaSuccess) {
            (void)cudaGetLastError();
            entry.ptr      = nullptr;
            entry.capacity = 0;
        } else {
            entry.capacity = kMaxStageBytes;
        }
    }
    if (exchanged) (void)cudaThreadExchangeStreamCaptureMode(&mode);
    return entry.ptr;
}

} // namespace

const void* volta_stage_bf16_to_gm(const void* bf16_x, std::int32_t k, std::int32_t tokens,
                                   cudaStream_t stream) {
    if (!bf16_x || k <= 0 || (k & 15) != 0 || tokens < 1 || tokens > kVoltaGmMaxTokens)
        return nullptr;
    const std::size_t bytes = volta_gm_buffer_bytes(k, tokens);
    void* scratch           = get_stage_scratch(stream, bytes);
    if (!scratch) return nullptr;
    const int tiles      = tokens <= 8 ? 1 : 2;
    const int total_vecs = (k / 16) * tiles * 16;
    const unsigned grid  = static_cast<unsigned>((total_vecs + 255) / 256);
    if (tiles == 1) {
        stage_bf16_to_gm_kernel<1><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(bf16_x), static_cast<uint4*>(scratch), k, tokens,
            total_vecs);
    } else {
        stage_bf16_to_gm_kernel<2><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(bf16_x), static_cast<uint4*>(scratch), k, tokens,
            total_vecs);
    }
    CUDA_CHECK(cudaGetLastError());
    return scratch;
}

void volta_rmsnorm_offset_to_gm(const Tensor& x, const Tensor& weight, float eps, void* out_gm,
                                CudaExecutionView execution) {
    const int tokens = x.ne[1];
    auto* dst        = static_cast<uint4*>(out_gm);
    if (tokens <= 8) {
        rmsnorm_offset_d5120_to_gm_kernel<1><<<8, 640, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data), dst, tokens, eps);
    } else {
        rmsnorm_offset_d5120_to_gm_kernel<2><<<16, 640, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data), dst, tokens, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void volta_sigmoid_mul_to_gm(const Tensor& gate, const Tensor& x, void* out_gm,
                             CudaExecutionView execution) {
    const int k_vecs = static_cast<int>(x.ne[0] * x.ne[1]) / 8;
    const int tokens = x.ne[2];
    auto* dst        = static_cast<uint4*>(out_gm);
    if (tokens <= 8) {
        sigmoid_mul_to_gm_kernel<1><<<8, 256, 0, execution.stream()>>>(
            static_cast<const uint4*>(gate.data), static_cast<const uint4*>(x.data), dst, k_vecs,
            tokens);
    } else {
        sigmoid_mul_to_gm_kernel<2><<<16, 256, 0, execution.stream()>>>(
            static_cast<const uint4*>(gate.data), static_cast<const uint4*>(x.data), dst, k_vecs,
            tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void volta_silu_gated_rmsnorm_to_gm(const Tensor& o, const Tensor& weight, const Tensor& z,
                                    float eps, void* out_gm, CudaExecutionView execution) {
    const int heads  = o.ne[1];
    const int tokens = o.ne[2];
    auto* dst        = static_cast<half*>(out_gm);
    if (tokens <= 8) {
        const unsigned blocks = static_cast<unsigned>((8 * heads + 3) / 4);
        silu_gated_rmsnorm_d128_to_gm_kernel<1><<<blocks, 128, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat162*>(o.data),
            static_cast<const __nv_bfloat162*>(weight.data),
            static_cast<const __nv_bfloat162*>(z.data), dst, heads, tokens, eps);
    } else {
        const unsigned blocks = static_cast<unsigned>((16 * heads + 3) / 4);
        silu_gated_rmsnorm_d128_to_gm_kernel<2><<<blocks, 128, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat162*>(o.data),
            static_cast<const __nv_bfloat162*>(weight.data),
            static_cast<const __nv_bfloat162*>(z.data), dst, heads, tokens, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void volta_gdn_norm_control_to_gm(const Tensor& residual, const Tensor& norm_weight, float eps,
                                  const ProjectionWeights& control, const Tensor& a_log,
                                  const Tensor& dt_bias, void* out_gm, Tensor& g, Tensor& beta,
                                  CudaExecutionView execution) {
    const __nv_bfloat16* aw = nullptr;
    const __nv_bfloat16* bw = nullptr;
    if (const auto* single = std::get_if<SingleProjectionWeight>(&control)) {
        aw = static_cast<const __nv_bfloat16*>(single->weight.qdata);
        bw = aw + std::int64_t(48) * 5120;
    } else {
        const auto& pair = std::get<PairedProjectionWeights>(control);
        aw               = static_cast<const __nv_bfloat16*>(pair.first.weight.qdata);
        bw               = static_cast<const __nv_bfloat16*>(pair.second.weight.qdata);
    }
    const int tokens = residual.ne[1];
    auto* dst        = static_cast<uint4*>(out_gm);
    if (tokens <= 8) {
        gdn_norm_control_to_gm_kernel<1, 4, 640><<<dim3(48, 2), 640, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(norm_weight.data), aw, bw,
            static_cast<const float*>(a_log.data), static_cast<const float*>(dt_bias.data), dst,
            static_cast<float*>(g.data), static_cast<float*>(beta.data), tokens, eps);
    } else {
        gdn_norm_control_to_gm_kernel<2, 8, 640><<<dim3(48, 2), 640, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(norm_weight.data), aw, bw,
            static_cast<const float*>(a_log.data), static_cast<const float*>(dt_bias.data), dst,
            static_cast<float*>(g.data), static_cast<float*>(beta.data), tokens, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void volta_linear_gm_projection(const void* gm_x, std::int32_t k, std::int32_t tokens,
                                const Weight& w, std::span<const Tensor> outputs,
                                CudaExecutionView execution) {
    auto dispatch = [&]<int Count>() {
        GmSegmentedOutput<Count> out;
        out.d0 = static_cast<__nv_bfloat16*>(outputs[0].data);
        out.r0 = outputs[0].ne[0];
        if constexpr (Count >= 2) {
            out.d1 = static_cast<__nv_bfloat16*>(outputs[1].data);
            out.r1 = outputs[1].ne[0];
        }
        if constexpr (Count >= 3) {
            out.d2 = static_cast<__nv_bfloat16*>(outputs[2].data);
            out.r2 = outputs[2].ne[0];
        }
        if constexpr (Count >= 4) {
            out.d3 = static_cast<__nv_bfloat16*>(outputs[3].data);
            out.r3 = outputs[3].ne[0];
        }
        launch_gm_linear<false>(gm_x, k, tokens, w, out, LinearIdentityEpilogue{},
                                execution.stream());
    };
    switch (outputs.size()) {
    case 1:
        return dispatch.template operator()<1>();
    case 2:
        return dispatch.template operator()<2>();
    case 3:
        return dispatch.template operator()<3>();
    case 4:
        return dispatch.template operator()<4>();
    default:
        throw std::invalid_argument("Volta GM projection requires 1..4 outputs");
    }
}

void volta_linear_gm_swiglu_to_gm(const void* gm_x, std::int32_t k, std::int32_t tokens,
                                  const Weight& w, void* out_gm, CudaExecutionView execution) {
    auto* dst = static_cast<half*>(out_gm);
    if (tokens <= 8) {
        launch_gm_linear<true>(gm_x, k, tokens, w, GmHalfOutput<1>{dst}, GmSwiGluPairEpilogue{},
                               execution.stream());
    } else {
        launch_gm_linear<true>(gm_x, k, tokens, w, GmHalfOutput<2>{dst}, GmSwiGluPairEpilogue{},
                               execution.stream());
    }
}

void volta_linear_gm_add(const void* gm_x, std::int32_t k, std::int32_t tokens, const Weight& w,
                         Tensor& residual, CudaExecutionView execution) {
    auto* data = static_cast<__nv_bfloat16*>(residual.data);
    launch_gm_linear<false>(gm_x, k, tokens, w, LinearBf16Output{data, w.n},
                            LinearResidualAddEpilogue{{data, w.n}}, execution.stream());
}

void volta_gdn_gm_input_proj_conv_record(const void* gm_x, std::int32_t k, std::int32_t width,
                                         std::int32_t batch, const Weight& qkvz,
                                         const Tensor& conv_weight, ConstStateFieldView source,
                                         const Tensor& valid_columns, Tensor& conv_record,
                                         GdnConvOutputs out, CudaExecutionView execution) {
    const std::int32_t columns = width * batch;
    const std::int32_t conv_ch = conv_record.ne[0];
    const std::int32_t val_ch  = out.z.ne[0];
    const Tensor outputs[]{conv_record.view({conv_ch, columns}), out.z.view({val_ch, columns})};
    volta_linear_gm_projection(gm_x, k, columns, qkvz, outputs, execution);
    if (batch == 1 && conv_ch == 10240) {
        launch_gdn_projected_conv_parallel_record(conv_record, conv_weight, source, valid_columns,
                                                  out.query, out.key, out.value,
                                                  gdn_input::ProjectedConvKernel::TokenParallel,
                                                  execution.stream());
    } else {
        launch_gdn_projected_conv_record(conv_record, conv_weight, source, valid_columns, out.query,
                                         out.key, out.value, execution.stream());
    }
}

void volta_gdn_gm_input_proj_conv_update(const void* gm_x, std::int32_t k, std::int32_t width,
                                         std::int32_t batch, const Weight& qkvz,
                                         const Tensor& conv_weight, ConstStateFieldView source,
                                         StateFieldView destination, const Tensor& valid_columns,
                                         GdnConvOutputs out, MemoryArena& workspace,
                                         CudaExecutionView execution) {
    auto scope                 = workspace.scope();
    const std::int32_t columns = width * batch;
    const std::int32_t conv_ch = conv_weight.ne[0];
    const std::int32_t val_ch  = out.z.ne[0];
    Tensor projected           = workspace.alloc(DType::BF16, {conv_ch, columns});
    const Tensor outputs[]{projected, out.z.view({val_ch, columns})};
    volta_linear_gm_projection(gm_x, k, columns, qkvz, outputs, execution);
    const Tensor proj_3d = projected.view({conv_ch, width, batch});
    const gdn_input::HistoryDestination dest{
        destination.records.storage.data,
        static_cast<const std::int64_t*>(destination.records.byte_offsets.data), nullptr,
        destination.field.tensor.region.offset, 0};
    if (batch == 1 && conv_ch == 10240) {
        launch_gdn_projected_conv_parallel_snapshot(proj_3d, conv_weight, source, valid_columns,
                                                    dest, out.query, out.key, out.value,
                                                    gdn_input::ProjectedConvKernel::TokenParallel,
                                                    execution.stream());
    } else {
        launch_gdn_projected_conv_snapshot(proj_3d, conv_weight, source, valid_columns, dest,
                                           out.query, out.key, out.value, execution.stream());
    }
}

} // namespace ninfer::ops
