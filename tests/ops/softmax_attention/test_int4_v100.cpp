#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "core/state_image.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/softmax_attention.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {

constexpr int kD = 256;

// Matches src/ops/kv_cache/v100/rht_int4.cuh (balanced seed-0 256-bit sign mask).
inline bool rht_sign_is_neg(int idx) {
    static constexpr std::uint32_t kWords[8] = {
        0x118f27dcu, 0x5a659875u, 0xae402ecfu, 0xc530a031u,
        0xbbda055du, 0x4522933fu, 0x8b31b697u, 0xe338e9b7u,
    };
    return ((kWords[idx >> 5] >> (idx & 31)) & 1u) != 0u;
}

void cpu_rht_forward(const float* in, double* out) {
    for (int d = 0; d < kD; ++d) {
        out[d] = rht_sign_is_neg(d) ? -static_cast<double>(in[d]) : static_cast<double>(in[d]);
    }
    for (int stride = 1; stride < kD; stride <<= 1) {
        for (int i = 0; i < kD; i += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const double a = out[i + j];
                const double b = out[i + j + stride];
                out[i + j]          = a + b;
                out[i + j + stride] = a - b;
            }
        }
    }
    for (int d = 0; d < kD; ++d) out[d] *= 0.0625;
}

void cpu_rht_inverse(const double* in, double* out) {
    for (int d = 0; d < kD; ++d) out[d] = in[d];
    for (int stride = 1; stride < kD; stride <<= 1) {
        for (int i = 0; i < kD; i += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const double a = out[i + j];
                const double b = out[i + j + stride];
                out[i + j]          = a + b;
                out[i + j + stride] = a - b;
            }
        }
    }
    for (int d = 0; d < kD; ++d) {
        double v = out[d] * 0.0625;
        if (rht_sign_is_neg(d)) v = -v;
        out[d] = v;
    }
}

void cpu_quantize_i4_g32(const float* in_bf16_f32, std::uint8_t* codes_128, __half* scales_8,
                         double* dequant_rot_256) {
    double rot[kD];
    cpu_rht_forward(in_bf16_f32, rot);
    std::memset(codes_128, 0, 128);
    for (int g = 0; g < 8; ++g) {
        float absmax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            absmax = std::max(absmax, std::fabs(static_cast<float>(rot[g * 32 + i])));
        }
        const float raw = absmax > 0.0f ? std::min(absmax / 7.0f, 65504.0f) : 0.0f;
        const __half sh = __float2half_rn(raw);
        const float sf  = __half2float(sh);
        scales_8[g]     = sh;
        const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        for (int w = 0; w < 4; ++w) {
            for (int j = 0; j < 4; ++j) {
                const int d_lo = g * 32 + w * 8 + j;
                const int d_hi = d_lo + 4;
                auto q_u = [&](float x) -> int {
                    if (inv == 0.0f) return 8;
                    int q = static_cast<int>(std::nearbyint(x * inv));
                    q     = std::max(-7, std::min(7, q));
                    return q + 8;
                };
                const int u_lo = q_u(static_cast<float>(rot[d_lo]));
                const int u_hi = q_u(static_cast<float>(rot[d_hi]));
                codes_128[g * 16 + w * 4 + j] = static_cast<std::uint8_t>(u_lo | (u_hi << 4));
                dequant_rot_256[d_lo]         = static_cast<double>(u_lo - 8) * static_cast<double>(sf);
                dequant_rot_256[d_hi]         = static_cast<double>(u_hi - 8) * static_cast<double>(sf);
            }
        }
    }
}

struct OwnedArena {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    MemoryArena arena;

    OwnedArena(Device dev, std::size_t nbytes)
        : ptr(alloc_raw(nbytes)), bytes(nbytes), arena(MemorySpan{ptr, nbytes, dev}) {}
    ~OwnedArena() {
        if (ptr) cudaFree(ptr);
    }
    OwnedArena(const OwnedArena&)            = delete;
    OwnedArena& operator=(const OwnedArena&) = delete;

    static void* alloc_raw(std::size_t nbytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, nbytes));
        return p;
    }
};

struct Int4PagedCacheHarness {
    Device device;
    int kv_heads;
    int max_pages;
    int max_rows;
    KVPageLayout page_layout;
    OwnedArena owned;
    MemorySpan storage_buf;
    Tensor page_table_dev;
    std::vector<std::int64_t> page_table_host;

    static KVPageLayout make_layout(int kvh) {
        const auto storage = paged_kv_storage_layout(KvCacheStorage::Int4Group32, kD);
        KVPageGeometry geom;
        geom.page_tokens = kPagedKVPageSize;
        geom.planes.push_back({storage.key.data_dtype, storage.key.data_leading_extent, kvh});
        geom.planes.push_back({storage.value.data_dtype, storage.value.data_leading_extent, kvh});
        geom.planes.push_back({storage.key.scale_dtype, storage.key.scale_leading_extent, kvh});
        geom.planes.push_back({storage.value.scale_dtype, storage.value.scale_leading_extent, kvh});
        return plan_kv_page_layout(geom);
    }

    Int4PagedCacheHarness(Device dev, int kvh, int pages, int rows)
        : device(dev), kv_heads(kvh), max_pages(pages), max_rows(rows),
          page_layout(make_layout(kvh)),
          owned(dev, static_cast<std::size_t>(pages) * rows * page_layout.page_bytes +
                         16 * 1024 * 1024) {
        const std::size_t total_pages = static_cast<std::size_t>(pages) * rows;
        storage_buf =
            owned.arena.alloc_bytes(total_pages * page_layout.page_bytes, page_layout.alignment);
        CUDA_CHECK(cudaMemset(storage_buf.data, 0, total_pages * page_layout.page_bytes));
        page_table_dev = owned.arena.alloc(DType::I64, {pages, rows});
        page_table_host.resize(total_pages);
        // Scramble physical page order with a stride coprime to `pages` so every logical page is unique.
        int stride = 7;
        while (std::gcd(stride, pages) != 1) ++stride;
        for (int r = 0; r < rows; ++r) {
            for (int p = 0; p < pages; ++p) {
                const int phys = r * pages + ((p * stride + 3) % pages);
                page_table_host[r * pages + p] =
                    static_cast<std::int64_t>(phys) * page_layout.page_bytes;
            }
        }
        CUDA_CHECK(cudaMemcpy(page_table_dev.data, page_table_host.data(),
                              page_table_host.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
    }

    PagedKVBatchLayerView batch_view() const {
        PagedRecordView records{storage_buf, page_table_dev,
                                static_cast<std::uint32_t>(kPagedKVPageSize)};
        return PagedKVBatchLayerView{
            .k_pages       = {records, page_layout.planes[0]},
            .v_pages       = {records, page_layout.planes[1]},
            .k_scale_pages = {records, page_layout.planes[2]},
            .v_scale_pages = {records, page_layout.planes[3]},
            .head_dim      = kD,
            .num_kv_heads  = kv_heads,
            .storage       = KvCacheStorage::Int4Group32,
        };
    }

    ConstPagedKVLayerView single_row_view(int row) const {
        auto b = batch_view();
        b.k_pages.records.page_offsets       = page_table_dev.slice(1, row, 1).reshape({max_pages});
        b.v_pages.records.page_offsets       = b.k_pages.records.page_offsets;
        b.k_scale_pages.records.page_offsets = b.k_pages.records.page_offsets;
        b.v_scale_pages.records.page_offsets = b.k_pages.records.page_offsets;
        return ConstPagedKVLayerView{PagedKVLayerView{
            .k_pages       = b.k_pages,
            .v_pages       = b.v_pages,
            .k_scale_pages = b.k_scale_pages,
            .v_scale_pages = b.v_scale_pages,
            .head_dim      = b.head_dim,
            .num_kv_heads  = b.num_kv_heads,
            .storage       = b.storage,
        }};
    }
};

struct CpuOracleRow {
    int kv_heads;
    std::vector<std::vector<double>> k_rot; // [pos][kvh * 256]
    std::vector<std::vector<double>> v_rot; // [pos][kvh * 256]

    explicit CpuOracleRow(int kvh, int cap) : kv_heads(kvh), k_rot(cap), v_rot(cap) {}

    void write_token(int pos, const std::vector<__nv_bfloat16>& k_bf,
                     const std::vector<__nv_bfloat16>& v_bf, int tok_idx,
                     std::vector<std::uint8_t>* out_k_codes = nullptr,
                     std::vector<__half>* out_k_scales      = nullptr) {
        k_rot[pos].resize(kv_heads * kD);
        v_rot[pos].resize(kv_heads * kD);
        for (int h = 0; h < kv_heads; ++h) {
            float kf[kD], vf[kD];
            for (int d = 0; d < kD; ++d) {
                kf[d] = __bfloat162float(k_bf[(tok_idx * kv_heads + h) * kD + d]);
                vf[d] = __bfloat162float(v_bf[(tok_idx * kv_heads + h) * kD + d]);
            }
            std::uint8_t kc[128], vc[128];
            __half ks[8], vs[8];
            cpu_quantize_i4_g32(kf, kc, ks, &k_rot[pos][h * kD]);
            cpu_quantize_i4_g32(vf, vc, vs, &v_rot[pos][h * kD]);
            if (out_k_codes && h == 0) out_k_codes->assign(kc, kc + 128);
            if (out_k_scales && h == 0) out_k_scales->assign(ks, ks + 8);
        }
    }

    void attention(const std::vector<__nv_bfloat16>& q_bf, int tok_idx, int pos, int q_heads,
                   float scale, std::vector<float>& out_f32) const {
        const int group = q_heads / kv_heads;
        out_f32.resize(q_heads * kD);
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / group;
            float qf[kD];
            for (int d = 0; d < kD; ++d)
                qf[d] = __bfloat162float(q_bf[(tok_idx * q_heads + qh) * kD + d]);
            double q_rot[kD];
            cpu_rht_forward(qf, q_rot);

            std::vector<double> scores(pos + 1);
            double mx = -INFINITY;
            for (int k = 0; k <= pos; ++k) {
                double dot = 0.0;
                const double* kr = &k_rot[k][kvh * kD];
                for (int d = 0; d < kD; ++d) dot += q_rot[d] * kr[d];
                scores[k] = dot * static_cast<double>(scale);
                mx        = std::max(mx, scores[k]);
            }
            double sum = 0.0;
            double acc[kD] = {};
            for (int k = 0; k <= pos; ++k) {
                const double w = std::exp(scores[k] - mx);
                sum += w;
                const double* vr = &v_rot[k][kvh * kD];
                for (int d = 0; d < kD; ++d) acc[d] += w * vr[d];
            }
            for (int d = 0; d < kD; ++d) acc[d] /= sum;
            double final_out[kD];
            cpu_rht_inverse(acc, final_out);
            for (int d = 0; d < kD; ++d) out_f32[qh * kD + d] = static_cast<float>(final_out[d]);
        }
    }
};

void check_close(const char* label, const std::vector<__nv_bfloat16>& got_bf,
                 const std::vector<float>& ref, double max_abs_tol, double rel_l2_tol) {
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double g = __bfloat162float(got_bf[i]);
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            throw std::runtime_error(std::string(label) + ": non-finite value at idx " +
                                     std::to_string(i));
        }
        const double e = std::fabs(g - r);
        max_abs        = std::max(max_abs, e);
        num += e * e;
        den += r * r;
    }
    const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    std::printf("  [%s] max_abs=%.5f rel_l2=%.5f\n", label, max_abs, rel_l2);
    if (!std::isfinite(max_abs) || !std::isfinite(rel_l2) || max_abs > max_abs_tol ||
        rel_l2 > rel_l2_tol) {
        throw std::runtime_error(std::string(label) + ": tolerance exceeded");
    }
}

std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, std::size_t n, float stddev = 0.8f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<__nv_bfloat16> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(dist(rng));
    return out;
}

void run_single_seq_suite(const DeviceContext& ctx, int q_heads, int kv_heads) {
    const Device dev       = ctx.device();
    const int sms          = ctx.multiprocessor_count();
    const cudaStream_t stream = ctx.stream();
    const auto exec        = ctx.execution_view();
    const float scale      = 1.0f / std::sqrt(static_cast<float>(kD));
    const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
    const ContextBucket bucket = ContextBucket::K2;
    const int max_pages        = 32; // 2048 tokens
    Int4PagedCacheHarness cache(dev, kv_heads, max_pages, 1);
    CpuOracleRow oracle(kv_heads, 2048);
    std::mt19937 rng(q_heads == 24 ? 1337u : 4242u);

    const std::size_t ws_bytes = causal_softmax_attention_workspace_capacity_bytes(
        geom, KvCacheStorage::Int4Group32, ContextBucketRange{bucket}, 1, 1, 1024, sms);
    OwnedArena owned_ws(dev, ws_bytes + 64 * 1024 * 1024);
    MemoryArena& workspace = owned_ws.arena;

    auto run_step = [&](const char* name, int pos0, int width, bool verify_codes = false) {
        auto q_h = rand_bf16(rng, static_cast<std::size_t>(width) * q_heads * kD);
        auto k_h = rand_bf16(rng, static_cast<std::size_t>(width) * kv_heads * kD);
        auto v_h = rand_bf16(rng, static_cast<std::size_t>(width) * kv_heads * kD);
        std::vector<std::int32_t> pos_h(width);
        for (int w = 0; w < width; ++w) pos_h[w] = pos0 + w;

        std::vector<std::uint8_t> exp_k_codes;
        std::vector<__half> exp_k_scales;
        for (int w = 0; w < width; ++w) {
            oracle.write_token(pos_h[w], k_h, v_h, w,
                               (verify_codes && w == 0) ? &exp_k_codes : nullptr,
                               (verify_codes && w == 0) ? &exp_k_scales : nullptr);
        }

        auto scope = workspace.scope();
        Tensor q_d = workspace.alloc(DType::BF16, {kD, q_heads, width, 1});
        Tensor k_d = workspace.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor v_d = workspace.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor p_d = workspace.alloc(DType::I32, {width, 1});
        Tensor r_d = workspace.alloc(DType::I32, {1});
        Tensor o_d = workspace.alloc(DType::BF16, {kD, q_heads, width, 1});
        const std::int32_t row0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));

        causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale, cache.batch_view(),
                                 bucket, workspace, o_d, exec);
        std::vector<__nv_bfloat16> o_h(q_h.size());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (verify_codes) {
            const int pg     = pos0 >> 6;
            const int pg_off = pos0 & 63;
            const std::int64_t rec = cache.page_table_host[pg];
            std::vector<std::uint8_t> got_codes(128);
            std::vector<__half> got_scales(8);
            const auto* k_base = static_cast<const std::uint8_t*>(cache.batch_view().k_pages.data());
            const auto* ks_base = static_cast<const __half*>(cache.batch_view().k_scale_pages.data());
            CUDA_CHECK(cudaMemcpy(got_codes.data(), k_base + rec + pg_off * 128, 128,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_scales.data(), ks_base + rec / 2 + pg_off * 8, 16,
                                  cudaMemcpyDeviceToHost));
            int cdiff = 0, sdiff = 0;
            for (int i = 0; i < 128; ++i)
                if (got_codes[i] != exp_k_codes[i]) ++cdiff;
            for (int i = 0; i < 8; ++i)
                if (__half_as_ushort(got_scales[i]) != __half_as_ushort(exp_k_scales[i])) ++sdiff;
            std::printf("  [%s write bit-exact] code_diff=%d scale_diff=%d\n", name, cdiff, sdiff);
            if (cdiff != 0 || sdiff != 0)
                throw std::runtime_error("GPU write_i4 did not match CPU oracle bit-for-bit!");
        }

        // Check first, middle, and last token of every chunk against FP64 CPU oracle.
        std::vector<int> check_toks = {0};
        if (width > 2) check_toks.push_back(width / 2);
        if (width > 1) check_toks.push_back(width - 1);
        std::vector<__nv_bfloat16> got_sub;
        std::vector<float> ref_sub;
        for (int t : check_toks) {
            std::vector<float> ref_t;
            oracle.attention(q_h, t, pos_h[t], q_heads, scale, ref_t);
            ref_sub.insert(ref_sub.end(), ref_t.begin(), ref_t.end());
            const std::size_t off = static_cast<std::size_t>(t) * q_heads * kD;
            got_sub.insert(got_sub.end(), o_h.begin() + off, o_h.begin() + off + q_heads * kD);
        }
        check_close(name, got_sub, ref_sub, 0.015, 0.005);
    };

    const std::string pfx = q_heads == 24 ? "H24Kv4" : "H16Kv2";
    run_step((pfx + " prefill_1024").c_str(), 0, 1024, /*verify_codes=*/true);
    run_step((pfx + " prefill_133").c_str(), 1024, 133, /*verify_codes=*/true);
    for (int p = 1157; p <= 1162; ++p)
        run_step((pfx + " decode_w1_" + std::to_string(p)).c_str(), p, 1);
    run_step((pfx + " verify_w2").c_str(), 1163, 2);
    run_step((pfx + " verify_w3").c_str(), 1165, 3);
    run_step((pfx + " verify_w5").c_str(), 1168, 5);
    run_step((pfx + " verify_w7").c_str(), 1173, 7);
    run_step((pfx + " verify_w8").c_str(), 1180, 8);
    // Speculative rollback: overwrite [1182..1186] after [1180..1187]!
    run_step((pfx + " rollback_w5").c_str(), 1182, 5);
    run_step((pfx + " post_rollback_w1").c_str(), 1187, 1);

    // Cached attention (W=1 and W=32) reading already-written positions.
    {
        for (int cw : {1, 32}) {
            auto q_h = rand_bf16(rng, static_cast<std::size_t>(cw) * q_heads * kD);
            std::vector<std::int32_t> pos_h(cw);
            for (int w = 0; w < cw; ++w) pos_h[w] = 900 + w * 3;
            auto scope = workspace.scope();
            Tensor q_d = workspace.alloc(DType::BF16, {kD, q_heads, cw, 1});
            Tensor p_d = workspace.alloc(DType::I32, {cw});
            Tensor o_d = workspace.alloc(DType::BF16, {kD, q_heads, cw, 1});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
            causal_softmax_attention_cached(q_d, p_d, geom, scale, cache.single_row_view(0), bucket,
                                            workspace, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q_h.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref_0;
            oracle.attention(q_h, cw - 1, pos_h[cw - 1], q_heads, scale, ref_0);
            const std::size_t off = static_cast<std::size_t>(cw - 1) * q_heads * kD;
            std::vector<__nv_bfloat16> got_0(o_h.begin() + off, o_h.begin() + off + q_heads * kD);
            check_close((pfx + " cached_w" + std::to_string(cw)).c_str(), got_0, ref_0, 0.015, 0.005);
        }
    }
}

void run_multibatch_and_ragged_suite(const DeviceContext& ctx) {
    const Device dev          = ctx.device();
    const int sms             = ctx.multiprocessor_count();
    const cudaStream_t stream = ctx.stream();
    const auto exec           = ctx.execution_view();
    constexpr int q_heads = 24, kv_heads = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
    const ContextBucket bucket = ContextBucket::K2;
    Int4PagedCacheHarness cache(dev, kv_heads, 32, 2);
    CpuOracleRow oracle0(kv_heads, 2048), oracle1(kv_heads, 2048);
    std::mt19937 rng(9001u);

    const std::size_t ws_bytes = std::max(
        causal_softmax_attention_workspace_capacity_bytes(
            geom, KvCacheStorage::Int4Group32, ContextBucketRange{bucket}, 2, 1, 16, sms),
        causal_softmax_attention_ragged_workspace_capacity_bytes(
            geom, KvCacheStorage::Int4Group32, ContextBucketRange{bucket}, 1, 1024, 1, 2, sms));
    OwnedArena owned_ws(dev, ws_bytes + 64 * 1024 * 1024);
    MemoryArena& workspace = owned_ws.arena;

    // Populate row 0 (520 tokens) and row 1 (95 tokens) via ragged causal_softmax_attention!
    {
        const int len0 = 520, len1 = 95, total = len0 + len1;
        auto q_h = rand_bf16(rng, static_cast<std::size_t>(total) * q_heads * kD);
        auto k_h = rand_bf16(rng, static_cast<std::size_t>(total) * kv_heads * kD);
        auto v_h = rand_bf16(rng, static_cast<std::size_t>(total) * kv_heads * kD);
        std::vector<std::int32_t> pos_h(total), tok2seq_h(total);
        for (int i = 0; i < len0; ++i) {
            pos_h[i]     = i;
            tok2seq_h[i] = 0;
            oracle0.write_token(i, k_h, v_h, i);
        }
        for (int i = 0; i < len1; ++i) {
            pos_h[len0 + i]     = i;
            tok2seq_h[len0 + i] = 1;
            oracle1.write_token(i, k_h, v_h, len0 + i);
        }
        const std::vector<std::int32_t> cu_h  = {0, len0, total};
        const std::vector<std::int32_t> sl_h  = {len0, len1};
        const std::vector<std::int32_t> row_h = {0, 1};

        auto scope = workspace.scope();
        Tensor q_d   = workspace.alloc(DType::BF16, {kD, q_heads, total});
        Tensor k_d   = workspace.alloc(DType::BF16, {kD, kv_heads, total});
        Tensor v_d   = workspace.alloc(DType::BF16, {kD, kv_heads, total});
        Tensor p_d   = workspace.alloc(DType::I32, {total});
        Tensor cu_d  = workspace.alloc(DType::I32, {3});
        Tensor sl_d  = workspace.alloc(DType::I32, {2});
        Tensor t2s_d = workspace.alloc(DType::I32, {total});
        Tensor r_d   = workspace.alloc(DType::I32, {2});
        Tensor o_d   = workspace.alloc(DType::BF16, {kD, q_heads, total});
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(cu_d.data, cu_h.data(), cu_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sl_d.data, sl_h.data(), sl_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(t2s_d.data, tok2seq_h.data(), tok2seq_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(r_d.data, row_h.data(), row_h.size() * 4, cudaMemcpyHostToDevice, stream));

        RaggedSequenceView ragged{cu_d, sl_d, t2s_d, std::span<const std::int32_t>(cu_h)};
        causal_softmax_attention(q_d, k_d, v_d, ragged, p_d, r_d, geom, scale, cache.batch_view(),
                                 bucket, workspace, o_d, exec);
        std::vector<__nv_bfloat16> o_h(q_h.size());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> ref0, ref1;
        oracle0.attention(q_h, len0 - 1, len0 - 1, q_heads, scale, ref0);
        oracle1.attention(q_h, total - 1, len1 - 1, q_heads, scale, ref1);
        check_close("Ragged seg0(520)",
                    std::vector<__nv_bfloat16>(o_h.begin() + (len0 - 1) * q_heads * kD,
                                               o_h.begin() + len0 * q_heads * kD),
                    ref0, 0.015, 0.005);
        check_close("Ragged seg1(95)",
                    std::vector<__nv_bfloat16>(o_h.begin() + (total - 1) * q_heads * kD,
                                               o_h.begin() + total * q_heads * kD),
                    ref1, 0.015, 0.005);
    }

    // Batched B=2 decode W=1, verify W=8, AND Flash-family W=9 & W=16 (both live, AND row 1 inert!).
    int cursor0 = 520;
    int cursor1 = 95;
    for (int width : {1, 8, 9, 16}) {
        for (bool inert_row1 : {false, true}) {
            auto q_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * q_heads * kD);
            auto k_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * kv_heads * kD);
            auto v_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * kv_heads * kD);
            const int base0 = cursor0;
            const int base1 = cursor1;
            cursor0 += width;
            if (!inert_row1) cursor1 += width;
            std::vector<std::int32_t> pos_h(2 * width, -1);
            for (int w = 0; w < width; ++w) {
                pos_h[w] = base0 + w;
                oracle0.write_token(base0 + w, k_h, v_h, w);
                if (!inert_row1) {
                    pos_h[width + w] = base1 + w;
                    oracle1.write_token(base1 + w, k_h, v_h, width + w);
                }
            }
            const std::vector<std::int32_t> valid_h = {width, inert_row1 ? 0 : width};
            const std::vector<std::int32_t> rows_h  = {0, 1};

            auto scope = workspace.scope();
            Tensor q_d  = workspace.alloc(DType::BF16, {kD, q_heads, width, 2});
            Tensor k_d  = workspace.alloc(DType::BF16, {kD, kv_heads, width, 2});
            Tensor v_d  = workspace.alloc(DType::BF16, {kD, kv_heads, width, 2});
            Tensor p_d  = workspace.alloc(DType::I32, {width, 2});
            Tensor vc_d = workspace.alloc(DType::I32, {2});
            Tensor r_d  = workspace.alloc(DType::I32, {2});
            Tensor o_d  = workspace.alloc(DType::BF16, {kD, q_heads, width, 2});
            // Pre-poison output buffer so dropped batch rows / unwritten inert rows are caught.
            CUDA_CHECK(cudaMemsetAsync(o_d.data, 0x7f, q_h.size() * 2, stream));
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(vc_d.data, valid_h.data(), 8, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, rows_h.data(), 8, cudaMemcpyHostToDevice, stream));

            causal_softmax_attention(q_d, k_d, v_d, p_d, vc_d, r_d, geom, scale, cache.batch_view(),
                                     bucket, workspace, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q_h.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> ref0;
            oracle0.attention(q_h, width - 1, base0 + width - 1, q_heads, scale, ref0);
            const std::size_t off0 = static_cast<std::size_t>(width - 1) * q_heads * kD;
            std::string tag = "B2 W=" + std::to_string(width) + (inert_row1 ? " inert1" : " live");
            check_close((tag + " row0").c_str(),
                        std::vector<__nv_bfloat16>(o_h.begin() + off0, o_h.begin() + off0 + q_heads * kD),
                        ref0, 0.015, 0.005);
            if (!inert_row1) {
                std::vector<float> ref1;
                oracle1.attention(q_h, 2 * width - 1, base1 + width - 1, q_heads, scale, ref1);
                const std::size_t off1 = static_cast<std::size_t>(2 * width - 1) * q_heads * kD;
                check_close((tag + " row1").c_str(),
                            std::vector<__nv_bfloat16>(o_h.begin() + off1,
                                                       o_h.begin() + off1 + q_heads * kD),
                            ref1, 0.015, 0.005);
            } else {
                // Verify inert row outputs are exactly zero!
                const std::size_t off1 = static_cast<std::size_t>(width) * q_heads * kD;
                for (std::size_t i = off1; i < o_h.size(); ++i) {
                    if (__bfloat162float(o_h[i]) != 0.0f)
                        throw std::runtime_error(tag + ": inert row output not zero");
                }
            }
        }
    }
}

struct QsaInt4Harness {
    Device device;
    int max_pages;
    int max_rows;
    KVPageLayout page_layout;
    OwnedArena owned;
    MemorySpan storage_buf;
    Tensor page_table_dev;
    std::vector<std::int64_t> page_table_host;
    StateImageLayout tail_layout;
    StateField raw_field;
    StateField rope_field;
    MemorySpan tail_buf;
    Tensor tail_offsets_dev;
    std::unique_ptr<StateImageStorage> tail_storage;

    static KVPageLayout make_layout() {
        const auto storage = paged_kv_storage_layout(KvCacheStorage::Int4Group32, kD);
        KVPageGeometry geom;
        geom.page_tokens = 64;
        geom.planes.push_back({storage.key.data_dtype, storage.key.data_leading_extent, 2, 256, 1});
        geom.planes.push_back(
            {storage.value.data_dtype, storage.value.data_leading_extent, 2, 256, 1});
        geom.planes.push_back(
            {storage.key.scale_dtype, storage.key.scale_leading_extent, 2, 256, 1});
        geom.planes.push_back(
            {storage.value.scale_dtype, storage.value.scale_leading_extent, 2, 256, 1});
        geom.planes.push_back({DType::BF16, 128, 1, 256, 4});
        return plan_kv_page_layout(geom);
    }

    QsaInt4Harness(Device dev, int pages, int rows)
        : device(dev), max_pages(pages), max_rows(rows), page_layout(make_layout()),
          owned(dev, static_cast<std::size_t>(pages) * rows * page_layout.page_bytes +
                         16 * 1024 * 1024) {
        const std::size_t total_pages = static_cast<std::size_t>(pages) * rows;
        storage_buf =
            owned.arena.alloc_bytes(total_pages * page_layout.page_bytes, page_layout.alignment);
        CUDA_CHECK(cudaMemset(storage_buf.data, 0, total_pages * page_layout.page_bytes));
        page_table_dev = owned.arena.alloc(DType::I64, {pages, rows});
        page_table_host.resize(total_pages);
        for (int r = 0; r < rows; ++r) {
            for (int p = 0; p < pages; ++p) {
                const int phys = r * pages + ((p * 5 + 1) % pages);
                page_table_host[r * pages + p] =
                    static_cast<std::int64_t>(phys) * page_layout.page_bytes;
            }
        }
        CUDA_CHECK(cudaMemcpy(page_table_dev.data, page_table_host.data(),
                              page_table_host.size() * sizeof(std::int64_t),
                              cudaMemcpyHostToDevice));
        StateImageBuilder sib;
        raw_field   = sib.add(DType::BF16, {128, 3}, 1, "raw_keys");
        rope_field  = sib.add(DType::I32, {3}, 1, "first_rope");
        tail_layout = sib.finish();
        tail_buf =
            owned.arena.alloc_bytes(static_cast<std::size_t>(rows) * tail_layout.image_bytes,
                                    tail_layout.alignment);
        CUDA_CHECK(cudaMemset(tail_buf.data, 0,
                              static_cast<std::size_t>(rows) * tail_layout.image_bytes));
        tail_offsets_dev = owned.arena.alloc(DType::I64, {rows});
        std::vector<std::int64_t> toff(rows);
        for (int r = 0; r < rows; ++r)
            toff[r] = static_cast<std::int64_t>(r) * tail_layout.image_bytes;
        CUDA_CHECK(cudaMemcpy(tail_offsets_dev.data, toff.data(),
                              toff.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
        tail_storage = std::make_unique<StateImageStorage>(tail_buf, tail_layout);
    }

    QsaCacheView cache_view() const {
        PagedRecordView records{storage_buf, page_table_dev, 64u};
        return {
            .main =
                {
                    .k_pages       = {records, page_layout.planes[0]},
                    .v_pages       = {records, page_layout.planes[1]},
                    .k_scale_pages = {records, page_layout.planes[2]},
                    .v_scale_pages = {records, page_layout.planes[3]},
                    .head_dim      = kD,
                    .num_kv_heads  = 2,
                    .storage       = KvCacheStorage::Int4Group32,
                },
            .index = {.keys = {records, page_layout.planes[4]}},
        };
    }

    QsaTailStateView tail_view() const {
        return {tail_storage->field(raw_field, tail_offsets_dev, 0),
                tail_storage->field(rope_field, tail_offsets_dev, 0)};
    }

    QsaTailStateView tail_row_view(int row) const {
        auto off = tail_offsets_dev.slice(0, row, 1);
        return {tail_storage->field(raw_field, off, 0), tail_storage->field(rope_field, off, 0)};
    }
};

void cpu_qsa_norm_rope(const __nv_bfloat16* in, const __nv_bfloat16* w, int pos, float eps,
                       float theta, float* out) {
    double sum = 0.0;
    for (int d = 0; d < kD; ++d) {
        const double x = __bfloat162float(in[d]);
        sum += x * x;
    }
    const double inv = 1.0 / std::sqrt(sum / kD + static_cast<double>(eps));
    for (int d = 0; d < kD; ++d) {
        out[d] = static_cast<float>(__bfloat162float(in[d]) * inv * (1.0 + __bfloat162float(w[d])));
    }
    for (int i = 0; i < 32; ++i) {
        const double freq = std::pow(static_cast<double>(theta), -double(i) / 32.0);
        const double ang  = static_cast<double>(pos) * freq;
        const double s = std::sin(ang), c = std::cos(ang);
        const double x0 = out[i], x1 = out[i + 32];
        out[i]      = static_cast<float>(x0 * c - x1 * s);
        out[i + 32] = static_cast<float>(x1 * c + x0 * s);
    }
}

void cpu_qsa_sparse_attn(const std::vector<std::vector<double>>& k_rot,
                         const std::vector<std::vector<double>>& v_rot,
                         const std::vector<__nv_bfloat16>& q_bf,
                         const std::vector<__nv_bfloat16>& g_bf, int q_tok_idx, int pos,
                         const int* block_ids, int block_count, std::vector<float>& out_f32) {
    constexpr int q_heads = 16, kv_heads = 2, group = 8;
    const double scale = 1.0 / 16.0;
    std::vector<int> attended;
    attended.reserve(block_count * 4 + 4);
    for (int i = 0; i < block_count; ++i) {
        const int base = block_ids[i] * 4;
        for (int j = 0; j < 4; ++j) attended.push_back(base + j);
    }
    const int tail_base = ((pos + 1) / 4) * 4;
    for (int j = tail_base; j <= pos; ++j) attended.push_back(j);

    out_f32.resize(q_heads * kD);
    for (int qh = 0; qh < q_heads; ++qh) {
        const int kvh = qh / group;
        float qf[kD];
        for (int d = 0; d < kD; ++d)
            qf[d] = __bfloat162float(q_bf[(q_tok_idx * q_heads + qh) * kD + d]);
        double q_rot[kD];
        cpu_rht_forward(qf, q_rot);

        std::vector<double> scores(attended.size());
        double mx = -INFINITY;
        for (std::size_t idx = 0; idx < attended.size(); ++idx) {
            const int kpos   = attended[idx];
            const double* kr = &k_rot[kpos][kvh * kD];
            double dot       = 0.0;
            for (int d = 0; d < kD; ++d) dot += q_rot[d] * kr[d];
            scores[idx] = dot * scale;
            mx          = std::max(mx, scores[idx]);
        }
        double sum     = 0.0;
        double acc[kD] = {};
        for (std::size_t idx = 0; idx < attended.size(); ++idx) {
            const double w   = std::exp(scores[idx] - mx);
            sum += w;
            const double* vr = &v_rot[attended[idx]][kvh * kD];
            for (int d = 0; d < kD; ++d) acc[d] += w * vr[d];
        }
        for (int d = 0; d < kD; ++d) acc[d] /= sum;
        double unrot[kD];
        cpu_rht_inverse(acc, unrot);
        for (int d = 0; d < kD; ++d) {
            const double gv = __bfloat162float(g_bf[(q_tok_idx * q_heads + qh) * kD + d]);
            const double sg = 1.0 / (1.0 + std::exp(-gv));
            out_f32[qh * kD + d] = static_cast<float>(unrot[d] * sg);
        }
    }
}

void run_qsa_int4_suite(const DeviceContext& ctx) {
    std::printf("Running V100 QSA RHT+INT4 suite (Q=16, KV=2, D=256)...\n");
    const Device dev          = ctx.device();
    const int sms             = ctx.multiprocessor_count();
    const cudaStream_t stream = ctx.stream();
    const auto exec           = ctx.execution_view();
    constexpr int q_heads = 16, kv_heads = 2;
    constexpr int max_pages = 48; // 3072 tokens per row
    QsaInt4Harness harness(dev, max_pages, 2);
    std::vector<std::vector<double>> k_rot0(3072), v_rot0(3072);
    std::vector<std::vector<double>> k_rot1(3072), v_rot1(3072);
    std::mt19937 rng(20261210u);

    const std::size_t ws_bytes = std::max(
        qsa_sparse_gqa_workspace_capacity_bytes(
            KvCacheStorage::Int4Group32, q_heads, kv_heads,
            ContextBucketRange{ContextBucket::K2, ContextBucket::K16}, 2, 1, 600, sms),
        qsa_sparse_gqa_ragged_workspace_capacity_bytes(
            KvCacheStorage::Int4Group32, q_heads, kv_heads,
            ContextBucketRange{ContextBucket::K2, ContextBucket::K16}, 1, 600, 1, 2, sms));
    OwnedArena owned_ws(dev, ws_bytes + 96 * 1024 * 1024);
    MemoryArena& ws = owned_ws.arena;

    // Shared norm weights.
    auto wq_h  = rand_bf16(rng, kD, 0.2f);
    auto wk_h  = rand_bf16(rng, kD, 0.2f);
    auto wiq_h = rand_bf16(rng, 128, 0.2f);
    auto wik_h = rand_bf16(rng, 128, 0.2f);
    Tensor wq_d  = ws.alloc(DType::BF16, {kD});
    Tensor wk_d  = ws.alloc(DType::BF16, {kD});
    Tensor wiq_d = ws.alloc(DType::BF16, {128});
    Tensor wik_d = ws.alloc(DType::BF16, {128});
    CUDA_CHECK(cudaMemcpy(wq_d.data, wq_h.data(), kD * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wk_d.data, wk_h.data(), kD * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wiq_d.data, wiq_h.data(), 128 * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wik_d.data, wik_h.data(), 128 * 2, cudaMemcpyHostToDevice));

    QsaPrepareParameters prep_params{};
    prep_params.kv.key_norm       = wk_d;
    prep_params.kv.index_key_norm = wik_d;
    prep_params.query_norm        = wq_d;
    prep_params.index_query_norm  = wiq_d;

    // Helper: populate row `row` at positions [pos0, pos0 + count) using qsa_prepare_update (or kv_update).
    auto prepare_tokens = [&](int row, int pos0, int count, bool kv_only, bool verify_codes,
                              std::vector<__nv_bfloat16>* out_q = nullptr) {
        auto pq_h  = rand_bf16(rng, static_cast<std::size_t>(count) * q_heads * kD);
        auto pk_h  = rand_bf16(rng, static_cast<std::size_t>(count) * kv_heads * kD);
        auto pv_h  = rand_bf16(rng, static_cast<std::size_t>(count) * kv_heads * kD);
        auto piq_h = rand_bf16(rng, static_cast<std::size_t>(count) * 4 * 128);
        auto pik_h = rand_bf16(rng, static_cast<std::size_t>(count) * 128);
        std::vector<std::int32_t> pos_h(count);
        for (int i = 0; i < count; ++i) pos_h[i] = pos0 + i;

        auto& k_rot = (row == 0) ? k_rot0 : k_rot1;
        auto& v_rot = (row == 0) ? v_rot0 : v_rot1;
        std::vector<std::uint8_t> exp_kc;
        std::vector<__half> exp_ks;
        for (int t = 0; t < count; ++t) {
            const int p = pos0 + t;
            k_rot[p].resize(kv_heads * kD);
            v_rot[p].resize(kv_heads * kD);
            for (int h = 0; h < kv_heads; ++h) {
                float kf[kD], vf[kD];
                cpu_qsa_norm_rope(&pk_h[(t * kv_heads + h) * kD], wk_h.data(), p,
                                  prep_params.kv.rms_epsilon, prep_params.kv.rope_theta, kf);
                for (int d = 0; d < kD; ++d)
                    vf[d] = __bfloat162float(pv_h[(t * kv_heads + h) * kD + d]);
                std::uint8_t kc[128], vc[128];
                __half ks[8], vs[8];
                cpu_quantize_i4_g32(kf, kc, ks, &k_rot[p][h * kD]);
                cpu_quantize_i4_g32(vf, vc, vs, &v_rot[p][h * kD]);
                if (verify_codes && t == 0 && h == 0) {
                    exp_kc.assign(kc, kc + 128);
                    exp_ks.assign(ks, ks + 8);
                }
            }
        }

        auto scope   = ws.scope();
        Tensor pq_d  = ws.alloc(DType::BF16, {kD, q_heads, count, 1});
        Tensor pk_d  = ws.alloc(DType::BF16, {kD, kv_heads, count, 1});
        Tensor pv_d  = ws.alloc(DType::BF16, {kD, kv_heads, count, 1});
        Tensor piq_d = ws.alloc(DType::BF16, {128, 4, count, 1});
        Tensor pik_d = ws.alloc(DType::BF16, {128, count, 1, 1});
        Tensor p_d   = ws.alloc(DType::I32, {count, 1});
        Tensor ro_d  = ws.alloc(DType::I32, {count, 1, 1, 1});
        Tensor vc_d  = ws.alloc(DType::I32, {1});
        Tensor tr_d  = ws.alloc(DType::I32, {1});
        Tensor oq_d  = ws.alloc(DType::BF16, {kD, q_heads, count, 1});
        Tensor oiq_d = ws.alloc(DType::BF16, {128, 4, count, 1});
        CUDA_CHECK(cudaMemcpyAsync(pq_d.data, pq_h.data(), pq_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pk_d.data, pk_h.data(), pk_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pv_d.data, pv_h.data(), pv_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(piq_d.data, piq_h.data(), piq_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pik_d.data, pik_h.data(), pik_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), count * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ro_d.data, pos_h.data(), count * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &count, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(tr_d.data, &row, 4, cudaMemcpyHostToDevice, stream));

        QsaBatchView batch{p_d, vc_d, tr_d};
        auto row_tail = harness.tail_row_view(row);
        if (kv_only) {
            qsa_prepare_kv_update({pk_d, pv_d, pik_d}, prep_params.kv, batch, ro_d, row_tail,
                                  harness.cache_view(), row_tail, exec);
        } else {
            qsa_prepare_update({pq_d, pk_d, pv_d, piq_d, pik_d}, prep_params, batch, ro_d, row_tail,
                               harness.cache_view(), row_tail, oq_d, oiq_d, exec);
        }
        if (out_q && !kv_only) {
            out_q->resize(pq_h.size());
            CUDA_CHECK(cudaMemcpyAsync(out_q->data(), oq_d.data, pq_h.size() * 2,
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (verify_codes) {
            const int pg     = pos0 >> 6;
            const int pg_off = pos0 & 63;
            const auto rec   = harness.page_table_host[row * max_pages + pg];
            std::vector<std::uint8_t> got_c(128);
            std::vector<__half> got_s(8);
            const auto cv = harness.cache_view();
            CUDA_CHECK(cudaMemcpy(got_c.data(),
                                  static_cast<const std::uint8_t*>(cv.main.k_pages.data()) + rec +
                                      pg_off * cv.main.k_pages.row_stride_bytes(),
                                  128, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_s.data(),
                                  static_cast<const std::uint8_t*>(cv.main.k_scale_pages.data()) +
                                      rec + pg_off * cv.main.k_scale_pages.row_stride_bytes(),
                                  16, cudaMemcpyDeviceToHost));
            int cdiff = 0, sdiff = 0;
            for (int i = 0; i < 128; ++i)
                if (got_c[i] != exp_kc[i]) ++cdiff;
            for (int i = 0; i < 8; ++i)
                if (__half_as_ushort(got_s[i]) != __half_as_ushort(exp_ks[i])) ++sdiff;
            std::printf("  [QSA prepare_i4 code/scale diff] code_diff=%d scale_diff=%d\n", cdiff,
                        sdiff);
            // Allow <=2 LSB code tie differences from FMA/sin-cos precision in norm+RoPE.
            if (cdiff > 4 || sdiff > 1)
                throw std::runtime_error("QSA prepare_i4 codes diverged from CPU oracle!");
        }
    };

    // Populate 2200 tokens on row 0 (exercises full-prefix <=2048 AND sparse >2048!)
    prepare_tokens(0, 0, 1024, false, /*verify_codes=*/true);
    prepare_tokens(0, 1024, 1024, false, false);
    prepare_tokens(0, 2048, 152, /*kv_only=*/true, false);

    // Helper: run qsa_sparse_gqa on row 0 with explicit selections and check against FP64 oracle.
    auto check_sparse = [&](const char* label, ContextBucket bucket,
                            const std::vector<std::int32_t>& pos_h,
                            const std::vector<std::vector<std::int32_t>>& sel_blocks) {
        const int T = static_cast<int>(pos_h.size());
        auto q_h    = rand_bf16(rng, static_cast<std::size_t>(T) * q_heads * kD);
        auto g_h    = rand_bf16(rng, static_cast<std::size_t>(T) * q_heads * kD);
        std::vector<std::int32_t> bids_h(static_cast<std::size_t>(T) * 512, 0);
        std::vector<std::int32_t> bcnt_h(T, 0);
        for (int t = 0; t < T; ++t) {
            bcnt_h[t] = static_cast<std::int32_t>(sel_blocks[t].size());
            for (int i = 0; i < bcnt_h[t]; ++i) bids_h[t * 512 + i] = sel_blocks[t][i];
        }
        auto scope  = ws.scope();
        Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
        Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
        Tensor p_d  = ws.alloc(DType::I32, {T, 1});
        Tensor vc_d = ws.alloc(DType::I32, {1});
        Tensor tr_d = ws.alloc(DType::I32, {1});
        Tensor bi_d = ws.alloc(DType::I32, {512, T, 1});
        Tensor bc_d = ws.alloc(DType::I32, {T, 1});
        Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
        const std::int32_t row0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(g_d.data, g_h.data(), g_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), T * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &T, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(tr_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids_h.data(), bids_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bc_d.data, bcnt_h.data(), T * 4, cudaMemcpyHostToDevice, stream));

        qsa_sparse_gqa(q_d, g_d, harness.cache_view().main, {p_d, vc_d, tr_d}, {bi_d, bc_d}, bucket,
                       ws, o_d, exec);
        std::vector<__nv_bfloat16> o_h(q_h.size());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> sample_ts = {0};
        if (T > 2) sample_ts.push_back(T / 2);
        if (T > 1) sample_ts.push_back(T - 1);
        std::vector<__nv_bfloat16> got_sub;
        std::vector<float> ref_sub;
        for (int t : sample_ts) {
            std::vector<float> ref_t;
            cpu_qsa_sparse_attn(k_rot0, v_rot0, q_h, g_h, t, pos_h[t], &bids_h[t * 512], bcnt_h[t],
                                ref_t);
            ref_sub.insert(ref_sub.end(), ref_t.begin(), ref_t.end());
            const std::size_t off = static_cast<std::size_t>(t) * q_heads * kD;
            got_sub.insert(got_sub.end(), o_h.begin() + off, o_h.begin() + off + q_heads * kD);
        }
        check_close(label, got_sub, ref_sub, 0.015, 0.005);
    };

    auto make_all_blocks = [](int pos) {
        const int c = (pos + 1) / 4;
        std::vector<std::int32_t> b(c);
        for (int i = 0; i < c; ++i) b[i] = i;
        return b;
    };
    auto make_sparse_blocks = [&](int pos, int count, int stride_seed) {
        const int total_b = (pos + 1) / 4;
        std::vector<std::int32_t> all(total_b);
        for (int i = 0; i < total_b; ++i) all[i] = i;
        std::mt19937 r2(stride_seed);
        std::shuffle(all.begin(), all.end(), r2);
        all.resize(std::min(count, total_b));
        return all;
    };

    // 1. FullPrefix (N=64, W=4, K2, T=64)
    {
        std::vector<std::int32_t> pos_h(64);
        std::vector<std::vector<std::int32_t>> sel(64);
        for (int t = 0; t < 64; ++t) {
            pos_h[t] = 500 + t;
            sel[t]   = make_all_blocks(pos_h[t]);
        }
        check_sparse("QSA FullPrefix T=64 K2", ContextBucket::K2, pos_h, sel);
    }
    // 2. Compact W=1 decode (K2 direct + K16 split-K Block merge >16 splits!)
    {
        check_sparse("QSA Compact W=1 K2", ContextBucket::K2, {999}, {make_all_blocks(999)});
        check_sparse("QSA Compact W=1 K16 sparse", ContextBucket::K16, {2199},
                     {make_sparse_blocks(2199, 512, 11)});
    }
    // 3. Compact W=4 MTP verify (K16 Warp4 merge)
    {
        std::vector<std::int32_t> pos_h{2196, 2197, 2198, 2199};
        std::vector<std::vector<std::int32_t>> sel;
        for (int t = 0; t < 4; ++t) sel.push_back(make_sparse_blocks(pos_h[t], 512, 20 + t));
        check_sparse("QSA Compact W=4 MTP K16", ContextBucket::K16, pos_h, sel);
    }
    // 4. Compact N=64/W=2 (T=64, K16 multi-warp CTA reduction)
    {
        std::vector<std::int32_t> pos_h(64);
        std::vector<std::vector<std::int32_t>> sel(64);
        for (int t = 0; t < 64; ++t) {
            pos_h[t] = 2100 + t;
            sel[t]   = make_sparse_blocks(pos_h[t], 256, 100 + t);
        }
        check_sparse("QSA Compact N=64/W=2 T=64 K16", ContextBucket::K16, pos_h, sel);
    }
    // 5. BlockUnion (T=512, K16): mix of Dense (first 16 tokens), Sparse (next 480), & high-union!
    {
        std::vector<std::int32_t> pos_h(512);
        std::vector<std::vector<std::int32_t>> sel(512);
        for (int t = 0; t < 512; ++t) {
            pos_h[t] = 1680 + t;
            if (t < 32) {
                sel[t] = make_all_blocks(pos_h[t]); // Dense union tiles (<=2048 & all blocks)
            } else {
                // Sparse union tiles (shared base blocks + per-query variation)
                sel[t] = make_sparse_blocks(pos_h[t], 200, 500 + (t / 8));
            }
        }
        check_sparse("QSA BlockUnion T=512 K16", ContextBucket::K16, pos_h, sel);
    }
    // 6. Ragged 2-segment qsa_prepare_update + qsa_sparse_gqa!
    {
        const int len0 = 128, len1 = 64, total = len0 + len1;
        auto pq_h  = rand_bf16(rng, static_cast<std::size_t>(total) * q_heads * kD);
        auto pk_h  = rand_bf16(rng, static_cast<std::size_t>(total) * kv_heads * kD);
        auto pv_h  = rand_bf16(rng, static_cast<std::size_t>(total) * kv_heads * kD);
        auto piq_h = rand_bf16(rng, static_cast<std::size_t>(total) * 4 * 128);
        auto pik_h = rand_bf16(rng, static_cast<std::size_t>(total) * 128);
        auto g_h   = rand_bf16(rng, static_cast<std::size_t>(total) * q_heads * kD);
        std::vector<std::int32_t> pos_h(total), t2s_h(total);
        for (int i = 0; i < len0; ++i) {
            pos_h[i] = 2200 + i;
            t2s_h[i] = 0;
            k_rot0[pos_h[i]].resize(kv_heads * kD);
            v_rot0[pos_h[i]].resize(kv_heads * kD);
            for (int h = 0; h < kv_heads; ++h) {
                float kf[kD], vf[kD];
                cpu_qsa_norm_rope(&pk_h[(i * kv_heads + h) * kD], wk_h.data(), pos_h[i],
                                  prep_params.kv.rms_epsilon, prep_params.kv.rope_theta, kf);
                for (int d = 0; d < kD; ++d)
                    vf[d] = __bfloat162float(pv_h[(i * kv_heads + h) * kD + d]);
                std::uint8_t kc[128], vc[128];
                __half ks[8], vs[8];
                cpu_quantize_i4_g32(kf, kc, ks, &k_rot0[pos_h[i]][h * kD]);
                cpu_quantize_i4_g32(vf, vc, vs, &v_rot0[pos_h[i]][h * kD]);
            }
        }
        for (int i = 0; i < len1; ++i) {
            pos_h[len0 + i] = i;
            t2s_h[len0 + i] = 1;
            k_rot1[i].resize(kv_heads * kD);
            v_rot1[i].resize(kv_heads * kD);
            for (int h = 0; h < kv_heads; ++h) {
                float kf[kD], vf[kD];
                cpu_qsa_norm_rope(&pk_h[((len0 + i) * kv_heads + h) * kD], wk_h.data(), i,
                                  prep_params.kv.rms_epsilon, prep_params.kv.rope_theta, kf);
                for (int d = 0; d < kD; ++d)
                    vf[d] = __bfloat162float(pv_h[((len0 + i) * kv_heads + h) * kD + d]);
                std::uint8_t kc[128], vc[128];
                __half ks[8], vs[8];
                cpu_quantize_i4_g32(kf, kc, ks, &k_rot1[i][h * kD]);
                cpu_quantize_i4_g32(vf, vc, vs, &v_rot1[i][h * kD]);
            }
        }
        const std::vector<std::int32_t> cu_h{0, len0, total}, sl_h{len0, len1}, tr_h{0, 1};
        std::vector<std::int32_t> bids_h(static_cast<std::size_t>(total) * 512, 0), bcnt_h(total, 0);
        for (int i = 0; i < len0; ++i) {
            auto b    = make_sparse_blocks(pos_h[i], 128, 700 + i);
            bcnt_h[i] = static_cast<std::int32_t>(b.size());
            for (int j = 0; j < bcnt_h[i]; ++j) bids_h[i * 512 + j] = b[j];
        }
        for (int i = 0; i < len1; ++i) {
            auto b           = make_all_blocks(pos_h[len0 + i]);
            bcnt_h[len0 + i] = static_cast<std::int32_t>(b.size());
            for (int j = 0; j < bcnt_h[len0 + i]; ++j) bids_h[(len0 + i) * 512 + j] = b[j];
        }

        auto scope   = ws.scope();
        Tensor pq_d  = ws.alloc(DType::BF16, {kD, q_heads, total, 1});
        Tensor pk_d  = ws.alloc(DType::BF16, {kD, kv_heads, total, 1});
        Tensor pv_d  = ws.alloc(DType::BF16, {kD, kv_heads, total, 1});
        Tensor piq_d = ws.alloc(DType::BF16, {128, 4, total, 1});
        Tensor pik_d = ws.alloc(DType::BF16, {128, total, 1, 1});
        Tensor g_d   = ws.alloc(DType::BF16, {kD, q_heads, total});
        Tensor oq_d  = ws.alloc(DType::BF16, {kD, q_heads, total, 1});
        Tensor oiq_d = ws.alloc(DType::BF16, {128, 4, total, 1});
        Tensor o_d   = ws.alloc(DType::BF16, {kD, q_heads, total});
        Tensor p_d   = ws.alloc(DType::I32, {total});
        Tensor ro_d  = ws.alloc(DType::I32, {total, 1, 1});
        Tensor cu_d  = ws.alloc(DType::I32, {3});
        Tensor sl_d  = ws.alloc(DType::I32, {2});
        Tensor t2s_d = ws.alloc(DType::I32, {total});
        Tensor tr_d  = ws.alloc(DType::I32, {2});
        Tensor bi_d  = ws.alloc(DType::I32, {512, total});
        Tensor bc_d  = ws.alloc(DType::I32, {total});
        CUDA_CHECK(cudaMemcpyAsync(pq_d.data, pq_h.data(), pq_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pk_d.data, pk_h.data(), pk_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pv_d.data, pv_h.data(), pv_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(piq_d.data, piq_h.data(), piq_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pik_d.data, pik_h.data(), pik_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(g_d.data, g_h.data(), g_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), total * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ro_d.data, pos_h.data(), total * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(cu_d.data, cu_h.data(), 12, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sl_d.data, sl_h.data(), 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(t2s_d.data, t2s_h.data(), total * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(tr_d.data, tr_h.data(), 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids_h.data(), bids_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bc_d.data, bcnt_h.data(), total * 4, cudaMemcpyHostToDevice, stream));

        RaggedSequenceView rseq{cu_d, sl_d, t2s_d, std::span<const std::int32_t>(cu_h)};
        QsaRaggedBatchView rbatch{rseq, p_d, tr_d};
        auto tail = harness.tail_view();
        qsa_prepare_update({pq_d, pk_d, pv_d, piq_d, pik_d}, prep_params, rbatch, ro_d, tail,
                           harness.cache_view(), tail, oq_d, oiq_d, ws, exec);
        qsa_sparse_gqa(oq_d.reshape({kD, q_heads, total}), g_d, harness.cache_view().main, rbatch,
                       {bi_d, bc_d}, ContextBucket::K16, ws, o_d, exec);

        std::vector<__nv_bfloat16> oq_h(pq_h.size()), o_h(pq_h.size());
        CUDA_CHECK(cudaMemcpyAsync(oq_h.data(), oq_d.data, oq_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> ref0, ref1;
        cpu_qsa_sparse_attn(k_rot0, v_rot0, oq_h, g_h, len0 - 1, pos_h[len0 - 1],
                            &bids_h[(len0 - 1) * 512], bcnt_h[len0 - 1], ref0);
        cpu_qsa_sparse_attn(k_rot1, v_rot1, oq_h, g_h, total - 1, pos_h[total - 1],
                            &bids_h[(total - 1) * 512], bcnt_h[total - 1], ref1);
        check_close("QSA Ragged seg0(sparse)",
                    std::vector<__nv_bfloat16>(o_h.begin() + (len0 - 1) * q_heads * kD,
                                               o_h.begin() + len0 * q_heads * kD),
                    ref0, 0.015, 0.005);
        check_close("QSA Ragged seg1(dense)",
                    std::vector<__nv_bfloat16>(o_h.begin() + (total - 1) * q_heads * kD,
                                               o_h.begin() + total * q_heads * kD),
                    ref1, 0.015, 0.005);
    }
    // 7. Batched B=2 W=4 with inert row 1 (valid_columns = {4, 0})
    {
        constexpr int T = 4, B = 2;
        auto q_h = rand_bf16(rng, static_cast<std::size_t>(T * B) * q_heads * kD);
        auto g_h = rand_bf16(rng, static_cast<std::size_t>(T * B) * q_heads * kD);
        std::vector<std::int32_t> pos_h{2196, 2197, 2198, 2199, 0, 0, 0, 0};
        std::vector<std::int32_t> vc_h{4, 0}, tr_h{0, 1};
        std::vector<std::int32_t> bids_h(static_cast<std::size_t>(T * B) * 512, 0),
            bcnt_h(T * B, 0);
        for (int t = 0; t < T; ++t) {
            auto b    = make_sparse_blocks(pos_h[t], 256, 900 + t);
            bcnt_h[t] = static_cast<std::int32_t>(b.size());
            for (int j = 0; j < bcnt_h[t]; ++j) bids_h[t * 512 + j] = b[j];
        }
        auto scope  = ws.scope();
        Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, T, B});
        Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, T, B});
        Tensor p_d  = ws.alloc(DType::I32, {T, B});
        Tensor vc_d = ws.alloc(DType::I32, {B});
        Tensor tr_d = ws.alloc(DType::I32, {B});
        Tensor bi_d = ws.alloc(DType::I32, {512, T, B});
        Tensor bc_d = ws.alloc(DType::I32, {T, B});
        Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, T, B});
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(g_d.data, g_h.data(), g_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(vc_d.data, vc_h.data(), 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(tr_d.data, tr_h.data(), 8, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids_h.data(), bids_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bc_d.data, bcnt_h.data(), bcnt_h.size() * 4, cudaMemcpyHostToDevice, stream));
        qsa_sparse_gqa(q_d, g_d, harness.cache_view().main, {p_d, vc_d, tr_d}, {bi_d, bc_d},
                       ContextBucket::K16, ws, o_d, exec);
        std::vector<__nv_bfloat16> o_h(q_h.size());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> ref0;
        cpu_qsa_sparse_attn(k_rot0, v_rot0, q_h, g_h, T - 1, pos_h[T - 1],
                            &bids_h[(T - 1) * 512], bcnt_h[T - 1], ref0);
        const std::size_t off0 = static_cast<std::size_t>(T - 1) * q_heads * kD;
        check_close("QSA B2 W=4 inert1 row0",
                    std::vector<__nv_bfloat16>(o_h.begin() + off0, o_h.begin() + off0 + q_heads * kD),
                    ref0, 0.015, 0.005);
        for (std::size_t i = static_cast<std::size_t>(T) * q_heads * kD; i < o_h.size(); ++i) {
            if (__bfloat162float(o_h[i]) != 0.0f)
                throw std::runtime_error("QSA B2 inert row output not zero");
        }
    }
}

void run_hardening_regression_suite(const DeviceContext& ctx) {
    const Device dev          = ctx.device();
    const int sms             = ctx.multiprocessor_count();
    const cudaStream_t stream = ctx.stream();
    const auto exec           = ctx.execution_view();
    const float scale         = 1.0f / std::sqrt(static_cast<float>(kD));
    std::printf("\n=== INT4 Hardening Regression Suite (RHT overflow, bucket profile, empty write, alignment) ===\n");

    // 1. Graph profile distinctness across context buckets for Tiled INT4 (B=1, W=9: K2 vs K8).
    {
        const AttentionHeadGeometry geom{kD, 24, 4};
        const auto p_k2 = causal_softmax_attention_graph_profile(
            geom, KvCacheStorage::Int4Group32, ContextBucket::K2, 1, 9, sms, true, false);
        const auto p_k8 = causal_softmax_attention_graph_profile(
            geom, KvCacheStorage::Int4Group32, ContextBucket::K8, 1, 9, sms, true, false);
        if (p_k2 == p_k8) {
            throw std::runtime_error("INT4 Flash graph profile collided between K2 and K8 at B=1, W=9");
        }
        std::printf("  [graph-profile K2!=K8 W=9] OK\n");
    }

    // 2. Large finite RHT operands (V = 8192 * RHT_sign -> rotated coeff 131072, FP16 scale 18720 -> 7*sc > 65504)
    //    across dense direct (W=1), dense staged (W=4), dense Flash (W=9).
    {
        const int q_heads = 24, kv_heads = 4;
        const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
        Int4PagedCacheHarness cache(dev, kv_heads, 4, 1);
        const std::size_t ws_bytes = std::max<std::size_t>(
            64ull << 20,
            causal_softmax_attention_workspace_capacity_bytes(
                geom, KvCacheStorage::Int4Group32,
                ContextBucketRange{ContextBucket::K2, ContextBucket::K2}, 1, 1, 16, sms));
        OwnedArena owned_ws(dev, ws_bytes + (32ull << 20));
        MemoryArena& ws = owned_ws.arena;

        auto make_rht_aligned = [&](int count, float mag) {
            std::vector<__nv_bfloat16> buf(static_cast<std::size_t>(count) * kD);
            for (int r = 0; r < count; ++r) {
                for (int d = 0; d < kD; ++d) {
                    const float s = rht_sign_is_neg(d) ? -mag : mag;
                    buf[static_cast<std::size_t>(r) * kD + d] = __float2bfloat16_rn(s);
                }
            }
            return buf;
        };

        CpuOracleRow oracle(kv_heads, 256);
        int pos_cur = 0;
        for (int width : {1, 4, 9}) {
            auto q_h = make_rht_aligned(width * q_heads, 8192.0f);
            auto k_h = make_rht_aligned(width * kv_heads, 8192.0f);
            auto v_h = make_rht_aligned(width * kv_heads, 8192.0f);
            std::vector<std::int32_t> pos_h(width);
            for (int w = 0; w < width; ++w) {
                pos_h[w] = pos_cur + w;
                oracle.write_token(pos_cur + w, k_h, v_h, w);
            }
            pos_cur += width;
            auto scope = ws.scope();
            Tensor q_d = ws.alloc(DType::BF16, {kD, q_heads, width, 1});
            Tensor k_d = ws.alloc(DType::BF16, {kD, kv_heads, width, 1});
            Tensor v_d = ws.alloc(DType::BF16, {kD, kv_heads, width, 1});
            Tensor p_d = ws.alloc(DType::I32, {width, 1});
            Tensor r_d = ws.alloc(DType::I32, {1});
            Tensor o_d = ws.alloc(DType::BF16, {kD, q_heads, width, 1});
            std::int32_t row0 = 0;
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
            causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                     cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q_h.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref;
            oracle.attention(q_h, width - 1, pos_h[width - 1], q_heads, scale, ref);
            const std::size_t off = static_cast<std::size_t>(width - 1) * q_heads * kD;
            check_close(("Dense large-RHT W=" + std::to_string(width)).c_str(),
                        std::vector<__nv_bfloat16>(o_h.begin() + off, o_h.begin() + off + q_heads * kD),
                        ref, 64.0, 0.01);
        }
    }

    // 3. Large finite RHT operands on QSA sparse GQA (Q=K=V=8192*RHT_sign, gate=0 -> sigmoid=0.5).
    {
        const int q_heads = 16, kv_heads = 2;
        const int T = 4;
        QsaInt4Harness harness(dev, 4, 1);
        OwnedArena owned_ws(dev, 64ull << 20);
        MemoryArena& ws = owned_ws.arena;
        std::vector<std::vector<double>> k_rot(T), v_rot(T);
        auto make_rht = [&](int rows, float mag) {
            std::vector<__nv_bfloat16> buf(static_cast<std::size_t>(rows) * kD);
            for (int r = 0; r < rows; ++r)
                for (int d = 0; d < kD; ++d)
                    buf[static_cast<std::size_t>(r) * kD + d] =
                        __float2bfloat16_rn(rht_sign_is_neg(d) ? -mag : mag);
            return buf;
        };
        auto q_h = make_rht(T * q_heads, 8192.0f);
        auto k_h = make_rht(T * kv_heads, 8192.0f);
        auto v_h = make_rht(T * kv_heads, 8192.0f);
        std::vector<__nv_bfloat16> g_h(q_h.size(), __float2bfloat16_rn(0.0f));
        std::vector<std::int32_t> pos_h{0, 1, 2, 3};
        std::vector<std::int32_t> tr_h{0};
        // Populate main INT4 KV cache directly using exact CPU oracle codes & FP16 scales (18720.0h).
        const auto cv  = harness.cache_view();
        const auto rec = harness.page_table_host[0];
        for (int t = 0; t < T; ++t) {
            k_rot[t].resize(kv_heads * kD);
            v_rot[t].resize(kv_heads * kD);
            for (int h = 0; h < kv_heads; ++h) {
                float kf[kD], vf[kD];
                for (int d = 0; d < kD; ++d) {
                    kf[d] = __bfloat162float(k_h[(t * kv_heads + h) * kD + d]);
                    vf[d] = __bfloat162float(v_h[(t * kv_heads + h) * kD + d]);
                }
                std::uint8_t kc[128], vc[128];
                __half ks[8], vs[8];
                cpu_quantize_i4_g32(kf, kc, ks, &k_rot[t][h * kD]);
                cpu_quantize_i4_g32(vf, vc, vs, &v_rot[t][h * kD]);
                const auto k_off = rec + t * cv.main.k_pages.row_stride_bytes() +
                                   h * cv.main.k_pages.head_stride_bytes();
                const auto ks_off = rec + t * cv.main.k_scale_pages.row_stride_bytes() +
                                    h * cv.main.k_scale_pages.head_stride_bytes();
                CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(cv.main.k_pages.data()) + k_off,
                                      kc, 128, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(cv.main.v_pages.data()) + k_off,
                                      vc, 128, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(
                    static_cast<std::uint8_t*>(cv.main.k_scale_pages.data()) + ks_off, ks, 16,
                    cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(
                    static_cast<std::uint8_t*>(cv.main.v_scale_pages.data()) + ks_off, vs, 16,
                    cudaMemcpyHostToDevice));
            }
        }
        auto scope  = ws.scope();
        Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
        Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
        Tensor p_d  = ws.alloc(DType::I32, {T, 1});
        Tensor vc_d = ws.alloc(DType::I32, {1});
        Tensor r_d  = ws.alloc(DType::I32, {1});
        Tensor bi_d = ws.alloc(DType::I32, {512, T, 1});
        Tensor bc_d = ws.alloc(DType::I32, {T, 1});
        Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
        std::vector<std::int32_t> bids_h(T * 512, 0), bcnt_h(T, 0);
        for (int t = 0; t < T; ++t) {
            bcnt_h[t] = (pos_h[t] + 1) / 4;
            for (int b = 0; b < bcnt_h[t]; ++b) bids_h[t * 512 + b] = b;
        }
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(g_d.data, g_h.data(), g_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &T, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(r_d.data, tr_h.data(), 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids_h.data(), bids_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bc_d.data, bcnt_h.data(), bcnt_h.size() * 4, cudaMemcpyHostToDevice, stream));
        // Test Q = 8192, 8704 (-40 FMA residual), 8256 (+59 overflow), and 2^110 (raw logit > FLT_MAX before /16).
        for (float q_mag : {8192.0f, 8704.0f, 8256.0f, std::ldexp(1.0f, 110)}) {
            auto q_cur = make_rht(T * q_heads, q_mag);
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_cur.data(), q_cur.size() * 2,
                                       cudaMemcpyHostToDevice, stream));
            qsa_sparse_gqa(q_d, g_d, cv.main, {p_d, vc_d, r_d}, {bi_d, bc_d}, ContextBucket::K2, ws,
                           o_d, exec);
            std::vector<__nv_bfloat16> o_h(q_cur.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref;
            cpu_qsa_sparse_attn(k_rot, v_rot, q_cur, g_h, T - 1, pos_h[T - 1],
                                &bids_h[(T - 1) * 512], bcnt_h[T - 1], ref);
            const std::size_t off = static_cast<std::size_t>(T - 1) * q_heads * kD;
            check_close(("QSA large-RHT T=4 Q=" + std::to_string(q_mag)).c_str(),
                        std::vector<__nv_bfloat16>(o_h.begin() + off,
                                                   o_h.begin() + off + q_heads * kD),
                        ref, 32.0, 0.01);
        }
    }

    // 3b. Mixed-range INT4 tile (K = {2^-25, -8192, 0} * RHT_sign, Q = 2^24 * RHT_sign) on Dense W=1/4 & QSA T=1/4.
    {
        auto make_rht_row = [&](int rows, float mag) {
            std::vector<__nv_bfloat16> buf(static_cast<std::size_t>(rows) * kD);
            for (int r = 0; r < rows; ++r)
                for (int d = 0; d < kD; ++d)
                    buf[static_cast<std::size_t>(r) * kD + d] =
                        __float2bfloat16_rn(rht_sign_is_neg(d) ? -mag : mag);
            return buf;
        };
        const int q_heads = 16, kv_heads = 2;
        const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
        Int4PagedCacheHarness cache(dev, kv_heads, 4, 1);
        OwnedArena owned_ws(dev, 64ull << 20);
        MemoryArena& ws = owned_ws.arena;
        CpuOracleRow oracle(kv_heads, 64);

        // Populate 3 keys: tok 0 = 2^-25*RHT_sign (V=+1), tok 1 = -8192*RHT_sign (V=-2), tok 2 = 0 (V=-1).
        const float k_mags[3]{std::ldexp(1.0f, -25), -8192.0f, 0.0f};
        const float v_mags[3]{1.0f, -2.0f, -1.0f};
        std::vector<__nv_bfloat16> k3(3 * kv_heads * kD), v3(3 * kv_heads * kD);
        for (int t = 0; t < 3; ++t) {
            auto kt = make_rht_row(kv_heads, k_mags[t]);
            auto vt = make_rht_row(kv_heads, v_mags[t]);
            std::copy(kt.begin(), kt.end(), k3.begin() + t * kv_heads * kD);
            std::copy(vt.begin(), vt.end(), v3.begin() + t * kv_heads * kD);
            oracle.write_token(t, k3, v3, t);
        }
        auto q3 = make_rht_row(3 * q_heads, std::ldexp(1.0f, 24));
        std::vector<std::int32_t> pos3{0, 1, 2};
        std::int32_t row0 = 0;
        {
            auto scope = ws.scope();
            Tensor q_d = ws.alloc(DType::BF16, {kD, q_heads, 3, 1});
            Tensor k_d = ws.alloc(DType::BF16, {kD, kv_heads, 3, 1});
            Tensor v_d = ws.alloc(DType::BF16, {kD, kv_heads, 3, 1});
            Tensor p_d = ws.alloc(DType::I32, {3, 1});
            Tensor r_d = ws.alloc(DType::I32, {1});
            Tensor o_d = ws.alloc(DType::BF16, {kD, q_heads, 3, 1});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q3.data(), q3.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_d.data, k3.data(), k3.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_d.data, v3.data(), v3.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos3.data(), 12, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
            causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                     cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q3.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref;
            oracle.attention(q3, 2, 2, q_heads, scale, ref);
            const std::size_t off = 2ull * q_heads * kD;
            check_close("Dense mixed-range tile W=3 (staged)",
                        std::vector<__nv_bfloat16>(o_h.begin() + off, o_h.begin() + off + q_heads * kD),
                        ref, 0.05, 0.02);
        }
        // W=1 direct path against the same mixed-range tile (tok 3 = 0).
        {
            auto q1 = make_rht_row(q_heads, std::ldexp(1.0f, 24));
            auto k1 = make_rht_row(kv_heads, 0.0f);
            auto v1 = make_rht_row(kv_heads, -1.0f);
            oracle.write_token(3, k1, v1, 0);
            std::int32_t pos1 = 3;
            auto scope        = ws.scope();
            Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
            Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
            Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
            Tensor p_d        = ws.alloc(DType::I32, {1, 1});
            Tensor r_d        = ws.alloc(DType::I32, {1});
            Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q1.data(), q1.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_d.data, k1.data(), k1.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_d.data, v1.data(), v1.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos1, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
            causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                     cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q1.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref;
            oracle.attention(q1, 0, 3, q_heads, scale, ref);
            check_close("Dense mixed-range tile W=1 (direct)", o_h, ref, 0.05, 0.02);
        }
        // 3c. Persistent INT4 write with V = 2^120 * RHT_sign: butterfly must prescale & saturate to +7 (code 15), never 0 (code 8).
        {
            auto qh_big = make_rht_row(q_heads, 1.0f);
            auto kh_big = make_rht_row(kv_heads, 1.0f);
            auto vh_big = make_rht_row(kv_heads, std::ldexp(1.0f, 120));
            std::int32_t pos4 = 4;
            auto scope        = ws.scope();
            Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
            Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
            Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
            Tensor p_d        = ws.alloc(DType::I32, {1, 1});
            Tensor r_d        = ws.alloc(DType::I32, {1});
            Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, qh_big.data(), qh_big.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_d.data, kh_big.data(), kh_big.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_d.data, vh_big.data(), vh_big.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos4, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
            causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                     cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<std::uint8_t> vcodes(128);
            std::vector<__half> vscales(8);
            const auto bv  = cache.batch_view();
            const auto rec = cache.page_table_host[0];
            CUDA_CHECK(cudaMemcpy(vcodes.data(),
                                  static_cast<const std::uint8_t*>(bv.v_pages.data()) + rec +
                                      4 * bv.v_pages.row_stride_bytes(),
                                  128, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vscales.data(),
                                  static_cast<const std::uint8_t*>(bv.v_scale_pages.data()) + rec +
                                      4 * bv.v_scale_pages.row_stride_bytes(),
                                  16, cudaMemcpyDeviceToHost));
            const int q0 = static_cast<int>(vcodes[0] & 0x0Fu) - 8;
            if (q0 != 7 || __half2float(vscales[0]) != 65504.0f) {
                throw std::runtime_error("Persistent INT4 write for V=2^120 failed to saturate to +7 (got q0=" +
                                         std::to_string(q0) + ", sc=" +
                                         std::to_string(__half2float(vscales[0])) + ")");
            }
            std::printf("  [Persistent INT4 write V=2^120 saturate] q0=%d sc=%.1f OK\n", q0,
                        __half2float(vscales[0]));
        }
        // 3d. QSA mixed-range tile (K = {2^-25, -8192, 0, 0} * RHT_sign, Q = 2^24 * RHT_sign, T=4).
        {
            const int T = 4;
            QsaInt4Harness qh_harness(dev, 4, 1);
            const auto qcv  = qh_harness.cache_view();
            const auto qrec = qh_harness.page_table_host[0];
            std::vector<std::vector<double>> kr(T), vr(T);
            const float km4[4]{std::ldexp(1.0f, -25), -8192.0f, 0.0f, 0.0f};
            const float vm4[4]{1.0f, -2.0f, -1.0f, -1.0f};
            for (int t = 0; t < T; ++t) {
                kr[t].resize(kv_heads * kD);
                vr[t].resize(kv_heads * kD);
                auto kt = make_rht_row(kv_heads, km4[t]);
                auto vt = make_rht_row(kv_heads, vm4[t]);
                for (int h = 0; h < kv_heads; ++h) {
                    float kf[kD], vf[kD];
                    for (int d = 0; d < kD; ++d) {
                        kf[d] = __bfloat162float(kt[h * kD + d]);
                        vf[d] = __bfloat162float(vt[h * kD + d]);
                    }
                    std::uint8_t kc[128], vc[128];
                    __half ks[8], vs[8];
                    cpu_quantize_i4_g32(kf, kc, ks, &kr[t][h * kD]);
                    cpu_quantize_i4_g32(vf, vc, vs, &vr[t][h * kD]);
                    const auto k_off = qrec + t * qcv.main.k_pages.row_stride_bytes() +
                                       h * qcv.main.k_pages.head_stride_bytes();
                    const auto ks_off = qrec + t * qcv.main.k_scale_pages.row_stride_bytes() +
                                        h * qcv.main.k_scale_pages.head_stride_bytes();
                    CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(qcv.main.k_pages.data()) + k_off,
                                          kc, 128, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(qcv.main.v_pages.data()) + k_off,
                                          vc, 128, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(
                        static_cast<std::uint8_t*>(qcv.main.k_scale_pages.data()) + ks_off, ks, 16,
                        cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(
                        static_cast<std::uint8_t*>(qcv.main.v_scale_pages.data()) + ks_off, vs, 16,
                        cudaMemcpyHostToDevice));
                }
            }
            auto q4 = make_rht_row(T * q_heads, std::ldexp(1.0f, 24));
            std::vector<__nv_bfloat16> g4(q4.size(), __float2bfloat16_rn(0.0f));
            std::vector<std::int32_t> p4{0, 1, 2, 3}, bids4(T * 512, 0), bcnt4{0, 0, 0, 1};
            auto scope  = ws.scope();
            Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
            Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
            Tensor p_d  = ws.alloc(DType::I32, {T, 1});
            Tensor vc_d = ws.alloc(DType::I32, {1});
            Tensor r_d  = ws.alloc(DType::I32, {1});
            Tensor bi_d = ws.alloc(DType::I32, {512, T, 1});
            Tensor bc_d = ws.alloc(DType::I32, {T, 1});
            Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, T, 1});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q4.data(), q4.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(g_d.data, g4.data(), g4.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, p4.data(), 16, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &T, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids4.data(), bids4.size() * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(bc_d.data, bcnt4.data(), 16, cudaMemcpyHostToDevice, stream));
            qsa_sparse_gqa(q_d, g_d, qcv.main, {p_d, vc_d, r_d}, {bi_d, bc_d}, ContextBucket::K2, ws,
                           o_d, exec);
            std::vector<__nv_bfloat16> o_h(q4.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref;
            cpu_qsa_sparse_attn(kr, vr, q4, g4, T - 1, 3, &bids4[(T - 1) * 512], bcnt4[T - 1], ref);
            const std::size_t off = static_cast<std::size_t>(T - 1) * q_heads * kD;
            check_close("QSA mixed-range tile T=4",
                        std::vector<__nv_bfloat16>(o_h.begin() + off, o_h.begin() + off + q_heads * kD),
                        ref, 0.05, 0.02);
        }
        // 3e. Cross-tile equal-logit consistency (K=8192@pos0, 2^-25@pos1 [mixed tile 0], K=8192@pos32 [fast tile 1]).
        {
            Int4PagedCacheHarness eq_cache(dev, kv_heads, 4, 1);
            CpuOracleRow eq_oracle(kv_heads, 64);
            std::vector<__nv_bfloat16> k33(33 * kv_heads * kD, __float2bfloat16_rn(0.0f));
            std::vector<__nv_bfloat16> v33(33 * kv_heads * kD, __float2bfloat16_rn(0.0f));
            auto set_tok = [&](int tok, float km, float vm) {
                auto kr = make_rht_row(kv_heads, km);
                auto vr = make_rht_row(kv_heads, vm);
                std::copy(kr.begin(), kr.end(), k33.begin() + tok * kv_heads * kD);
                std::copy(vr.begin(), vr.end(), v33.begin() + tok * kv_heads * kD);
            };
            set_tok(0, 8192.0f, 1.0f);
            set_tok(1, std::ldexp(1.0f, -25), 0.0f);
            set_tok(32, 8192.0f, 0.0f);
            std::vector<std::int32_t> p32(32);
            for (int t = 0; t < 32; ++t) {
                p32[t] = t;
                eq_oracle.write_token(t, k33, v33, t);
            }
            eq_oracle.write_token(32, k33, v33, 32);
            // Populate tokens 0..31 via W=32, then query at pos=32 via W=1 direct!
            auto q32 = make_rht_row(32 * q_heads, 1.0f);
            {
                auto scope = ws.scope();
                Tensor q_d = ws.alloc(DType::BF16, {kD, q_heads, 32, 1});
                Tensor k_d = ws.alloc(DType::BF16, {kD, kv_heads, 32, 1});
                Tensor v_d = ws.alloc(DType::BF16, {kD, kv_heads, 32, 1});
                Tensor p_d = ws.alloc(DType::I32, {32, 1});
                Tensor r_d = ws.alloc(DType::I32, {1});
                Tensor o_d = ws.alloc(DType::BF16, {kD, q_heads, 32, 1});
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, q32.data(), q32.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(k_d.data, k33.data(), 32 * kv_heads * kD * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(v_d.data, v33.data(), 32 * kv_heads * kD * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, p32.data(), 32 * 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                         eq_cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
            }
            auto q_last = make_rht_row(q_heads, 1.0f);
            std::int32_t pos32 = 32;
            {
                auto scope = ws.scope();
                Tensor q_d = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor k_d = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor v_d = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor p_d = ws.alloc(DType::I32, {1, 1});
                Tensor r_d = ws.alloc(DType::I32, {1});
                Tensor o_d = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_last.data(), q_last.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(k_d.data, k33.data() + 32 * kv_heads * kD, kv_heads * kD * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(v_d.data, v33.data() + 32 * kv_heads * kD, kv_heads * kD * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos32, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                         eq_cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                std::vector<__nv_bfloat16> o_h(q_last.size());
                CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> ref;
                eq_oracle.attention(q_last, 0, 32, q_heads, scale, ref);
                check_close("Dense cross-tile equal-logit W=1", o_h, ref, 0.05, 0.05);
            }
        }
        // 3f. Dense H24 W=512 prefill full-vs-masked large-score softmax consistency (K=2048, Q=2176, V=1 for k<64).
        {
            const int h24_q = 24, h24_kv = 4, w512 = 512;
            const AttentionHeadGeometry g24{kD, h24_q, h24_kv};
            Int4PagedCacheHarness c24(dev, h24_kv, 16, 1);
            OwnedArena ws24_own(dev, 128ull << 20);
            MemoryArena& ws24 = ws24_own.arena;
            auto q512 = make_rht_row(w512 * h24_q, 2176.0f);
            auto k512 = make_rht_row(w512 * h24_kv, 2048.0f);
            std::vector<__nv_bfloat16> v512(static_cast<std::size_t>(w512) * h24_kv * kD,
                                            __float2bfloat16_rn(0.0f));
            auto v_one = make_rht_row(h24_kv, 1.0f);
            for (int t = 0; t < 64; ++t)
                std::copy(v_one.begin(), v_one.end(), v512.begin() + static_cast<std::size_t>(t) * h24_kv * kD);
            std::vector<std::int32_t> p512(w512);
            CpuOracleRow o24(h24_kv, 512);
            for (int t = 0; t < w512; ++t) {
                p512[t] = t;
                o24.write_token(t, k512, v512, t);
            }
            auto scope = ws24.scope();
            Tensor q_d = ws24.alloc(DType::BF16, {kD, h24_q, w512, 1});
            Tensor k_d = ws24.alloc(DType::BF16, {kD, h24_kv, w512, 1});
            Tensor v_d = ws24.alloc(DType::BF16, {kD, h24_kv, w512, 1});
            Tensor p_d = ws24.alloc(DType::I32, {w512, 1});
            Tensor r_d = ws24.alloc(DType::I32, {1});
            Tensor o_d = ws24.alloc(DType::BF16, {kD, h24_q, w512, 1});
            CUDA_CHECK(cudaMemcpyAsync(q_d.data, q512.data(), q512.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(k_d.data, k512.data(), k512.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(v_d.data, v512.data(), v512.size() * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, p512.data(), p512.size() * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
            causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, g24, scale, c24.batch_view(),
                                     ContextBucket::K2, ws24, o_d, exec);
            std::vector<__nv_bfloat16> o_h(q512.size());
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> ref;
            o24.attention(q512, 95, 95, h24_q, scale, ref);
            const std::size_t off = 95ull * h24_q * kD;
            check_close("H24 W=512 pos=95 large-score full-vs-masked",
                        std::vector<__nv_bfloat16>(o_h.begin() + off, o_h.begin() + off + h24_q * kD),
                        ref, 0.05, 0.02);
        }
    }

    // 4. Empty masked INT4 page write (B=1, H=16/kv=2, W=128, valid_columns[0]=0): must not read positions.
    {
        const int q_heads = 16, kv_heads = 2, width = 128;
        const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
        Int4PagedCacheHarness cache(dev, kv_heads, 4, 1);
        OwnedArena owned_ws(dev, 64ull << 20);
        MemoryArena& ws = owned_ws.arena;
        auto scope      = ws.scope();
        Tensor q_d      = ws.alloc(DType::BF16, {kD, q_heads, width, 1});
        Tensor k_d      = ws.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor v_d      = ws.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor p_d      = ws.alloc(DType::I32, {width, 1});
        Tensor vc_d     = ws.alloc(DType::I32, {1});
        Tensor r_d      = ws.alloc(DType::I32, {1});
        Tensor o_d      = ws.alloc(DType::BF16, {kD, q_heads, width, 1});
        std::vector<std::int32_t> bad_pos(width, -999999);
        std::int32_t zero = 0;
        CUDA_CHECK(cudaMemsetAsync(q_d.data, 0, q_d.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(k_d.data, 0, k_d.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(v_d.data, 0, v_d.bytes(), stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, bad_pos.data(), bad_pos.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &zero, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(r_d.data, &zero, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(o_d.data, 0x7f, o_d.bytes(), stream));
        causal_softmax_attention(q_d, k_d, v_d, p_d, vc_d, r_d, geom, scale, cache.batch_view(),
                                 ContextBucket::K2, ws, o_d, exec);
        std::vector<__nv_bfloat16> o_h(o_d.numel());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_d.bytes(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < o_h.size(); ++i) {
            if (__bfloat162float(o_h[i]) != 0.0f) {
                throw std::runtime_error("Empty masked W=128 write output not exact zero");
            }
        }
        std::printf("  [empty-masked page write W=128] OK\n");
    }

    // 5. Misaligned 2-byte-offset BF16 output view on H24 W=512 prefill.
    {
        std::mt19937 rng(777);
        const int q_heads = 24, kv_heads = 4, width = 512;
        const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
        Int4PagedCacheHarness cache(dev, kv_heads, 16, 1);
        OwnedArena owned_ws(dev, 128ull << 20);
        MemoryArena& ws = owned_ws.arena;
        auto q_h        = rand_bf16(rng, static_cast<std::size_t>(width) * q_heads * kD);
        auto k_h        = rand_bf16(rng, static_cast<std::size_t>(width) * kv_heads * kD);
        auto v_h        = rand_bf16(rng, static_cast<std::size_t>(width) * kv_heads * kD);
        std::vector<std::int32_t> pos_h(width);
        CpuOracleRow oracle(kv_heads, 1024);
        for (int w = 0; w < width; ++w) {
            pos_h[w] = w;
            oracle.write_token(w, k_h, v_h, w);
        }
        auto scope                  = ws.scope();
        Tensor q_d                  = ws.alloc(DType::BF16, {kD, q_heads, width, 1});
        Tensor k_d                  = ws.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor v_d                  = ws.alloc(DType::BF16, {kD, kv_heads, width, 1});
        Tensor p_d                  = ws.alloc(DType::I32, {width, 1});
        Tensor r_d                  = ws.alloc(DType::I32, {1});
        const std::size_t out_bytes = q_h.size() * 2;
        auto raw_out                = ws.alloc_bytes(out_bytes + 4, 16);
        MemorySpan unaligned_span{static_cast<std::uint8_t*>(raw_out.data) + 2, out_bytes, dev};
        Tensor o_d(unaligned_span, DType::BF16, {kD, q_heads, width, 1});
        std::int32_t row0 = 0;
        CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
        causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale, cache.batch_view(),
                                 ContextBucket::K2, ws, o_d, exec);
        std::vector<__nv_bfloat16> o_h(q_h.size());
        CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, out_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> ref;
        oracle.attention(q_h, width - 1, width - 1, q_heads, scale, ref);
        const std::size_t off = static_cast<std::size_t>(width - 1) * q_heads * kD;
        check_close("H24 W=512 2B-unaligned out",
                    std::vector<__nv_bfloat16>(o_h.begin() + off, o_h.begin() + off + q_heads * kD),
                    ref, 0.02, 0.005);
    }

    // 6. Round-4 P1-3 & P1-4: Mixed-range V cancellation (Dense W=1 pos=4 & multi-tile pos=95, plus QSA).
    {
        auto make_rht_vec = [&](int rows, float mag) {
            std::vector<__nv_bfloat16> buf(static_cast<std::size_t>(rows) * kD);
            for (int r = 0; r < rows; ++r)
                for (int d = 0; d < kD; ++d)
                    buf[static_cast<std::size_t>(r) * kD + d] =
                        __float2bfloat16_rn(rht_sign_is_neg(d) ? -mag : mag);
            return buf;
        };

        // 6a. Dense W=1 mixed-V cancellation (pos=4: V0=8192, V1=2^-25, V4=-8192; Q=K=0 -> out ~ 0)
        //     and multi-tile-per-split pos=2560 in K8 (81 tiles > max splits -> exercises p_w reuse __syncwarp()).
        for (int last_pos : {4, 2560}) {
            const int q_heads = 24, kv_heads = 4;
            const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
            const ContextBucket bkt = (last_pos > 1024) ? ContextBucket::K8 : ContextBucket::K2;
            const int n_pages       = (last_pos / 64) + 2;
            Int4PagedCacheHarness cache(dev, kv_heads, n_pages, 1);
            OwnedArena owned_ws(dev, 96ull << 20);
            MemoryArena& ws = owned_ws.arena;
            const int n_tok = last_pos + 1;
            std::vector<__nv_bfloat16> zq(static_cast<std::size_t>(q_heads) * kD, __float2bfloat16_rn(0.0f));
            std::vector<__nv_bfloat16> zk(static_cast<std::size_t>(kv_heads) * kD, __float2bfloat16_rn(0.0f));
            auto vp = make_rht_vec(kv_heads, 8192.0f);
            auto vn = make_rht_vec(kv_heads, -8192.0f);
            auto vs = make_rht_vec(kv_heads, std::ldexp(1.0f, -25));
            std::vector<__nv_bfloat16> k_all(static_cast<std::size_t>(n_tok) * kv_heads * kD,
                                             __float2bfloat16_rn(0.0f));
            std::vector<__nv_bfloat16> v_all(static_cast<std::size_t>(n_tok) * kv_heads * kD,
                                             __float2bfloat16_rn(0.0f));
            auto set_v = [&](int p, const std::vector<__nv_bfloat16>& src) {
                std::copy(src.begin(), src.end(),
                          v_all.begin() + static_cast<std::size_t>(p) * kv_heads * kD);
            };
            if (last_pos == 4) {
                set_v(0, vp);
                set_v(1, vs);
                set_v(4, vn);
            } else {
                for (int t0 = 0; t0 + 31 < n_tok; t0 += 32) {
                    set_v(t0 + 0, vp);
                    set_v(t0 + 1, vs);
                    set_v(t0 + 4, vn);
                    set_v(t0 + 28, vp);
                    set_v(t0 + 29, vs);
                    set_v(t0 + 30, vn);
                }
            }
            // Write prefix [0..last_pos-1] via prefill chunks of <=512, then W=1 direct decode at last_pos.
            for (int base = 0; base < last_pos; base += 512) {
                const int pre = std::min(512, last_pos - base);
                std::vector<__nv_bfloat16> q_pre(static_cast<std::size_t>(pre) * q_heads * kD,
                                                 __float2bfloat16_rn(0.0f));
                std::vector<std::int32_t> p_pre(pre);
                std::iota(p_pre.begin(), p_pre.end(), base);
                auto scope = ws.scope();
                Tensor q_d = ws.alloc(DType::BF16, {kD, q_heads, pre, 1});
                Tensor k_d = ws.alloc(DType::BF16, {kD, kv_heads, pre, 1});
                Tensor v_d = ws.alloc(DType::BF16, {kD, kv_heads, pre, 1});
                Tensor p_d = ws.alloc(DType::I32, {pre, 1});
                Tensor r_d = ws.alloc(DType::I32, {1});
                Tensor o_d = ws.alloc(DType::BF16, {kD, q_heads, pre, 1});
                std::int32_t row0 = 0;
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_pre.data(), q_pre.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(k_d.data,
                                           k_all.data() + static_cast<std::size_t>(base) * kv_heads * kD,
                                           static_cast<std::size_t>(pre) * kv_heads * kD * 2,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(v_d.data,
                                           v_all.data() + static_cast<std::size_t>(base) * kv_heads * kD,
                                           static_cast<std::size_t>(pre) * kv_heads * kD * 2,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, p_pre.data(), p_pre.size() * 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                         cache.batch_view(), bkt, ws, o_d, exec);
            }
            {
                auto scope        = ws.scope();
                Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                Tensor r_d        = ws.alloc(DType::I32, {1});
                Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                std::int32_t row0 = 0;
                std::int32_t lp   = last_pos;
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, zq.data(), zq.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(k_d.data, zk.data(), zk.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(v_d.data,
                                           v_all.data() + static_cast<std::size_t>(last_pos) * kv_heads * kD,
                                           static_cast<std::size_t>(kv_heads) * kD * 2,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, &lp, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                         cache.batch_view(), bkt, ws, o_d, exec);
                std::vector<__nv_bfloat16> o_h(q_heads * kD);
                CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                float max_a = 0.0f;
                for (auto v : o_h) {
                    const float fv = __bfloat162float(v);
                    if (!std::isfinite(fv)) {
                        throw std::runtime_error("Dense W=1 mixed-V cancellation produced non-finite output");
                    }
                    max_a = std::max(max_a, std::fabs(fv));
                }
                std::printf("  [Dense W=1 mixed-V cancel pos=%d] max_abs=%.6f\n", last_pos, max_a);
                if (max_a > 0.01f) {
                    throw std::runtime_error("Dense W=1 mixed-V cancellation failed: max_abs=" +
                                             std::to_string(max_a));
                }
            }
        }

        // 6b. QSA cross-tile mixed-V cancellation (V0=8192, V1=2^-25, V32=-8192; Q=K=0 -> out ~ 0).
        {
            const int q_heads = 16, kv_heads = 2, n_keys = 36;
            QsaInt4Harness harness(dev, 4, 1);
            OwnedArena owned_ws(dev, 64ull << 20);
            MemoryArena& ws = owned_ws.arena;
            auto vp         = make_rht_vec(kv_heads, 8192.0f);
            auto vn         = make_rht_vec(kv_heads, -8192.0f);
            auto vs         = make_rht_vec(kv_heads, std::ldexp(1.0f, -25));
            const auto qcv  = harness.cache_view();
            const auto rec  = harness.page_table_host[0];
            std::vector<float> zero_d(kD, 0.0f);
            std::vector<double> dummy_rot(kD);
            for (int pos = 0; pos < n_keys; ++pos) {
                for (int h = 0; h < kv_heads; ++h) {
                    float vf[kD]{};
                    if (pos == 0 || pos == 1 || pos == 32) {
                        const auto& src = (pos == 0) ? vp : (pos == 1 ? vs : vn);
                        for (int d = 0; d < kD; ++d) vf[d] = __bfloat162float(src[h * kD + d]);
                    }
                    std::uint8_t kc[128], vc[128];
                    __half ks[8], vsc[8];
                    cpu_quantize_i4_g32(zero_d.data(), kc, ks, dummy_rot.data());
                    cpu_quantize_i4_g32(vf, vc, vsc, dummy_rot.data());
                    const auto k_off = rec + pos * qcv.main.k_pages.row_stride_bytes() +
                                       h * qcv.main.k_pages.head_stride_bytes();
                    const auto ks_off = rec + pos * qcv.main.k_scale_pages.row_stride_bytes() +
                                        h * qcv.main.k_scale_pages.head_stride_bytes();
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(qcv.main.k_pages.data()) + k_off,
                                               kc, 128, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(qcv.main.v_pages.data()) + k_off,
                                               vc, 128, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::uint8_t*>(qcv.main.k_scale_pages.data()) + ks_off, ks, 16,
                        cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::uint8_t*>(qcv.main.v_scale_pages.data()) + ks_off, vsc, 16,
                        cudaMemcpyHostToDevice, stream));
                }
            }
            std::vector<std::int32_t> bids(512, 0);
            for (int b = 0; b < 9; ++b) bids[b] = b;
            std::int32_t pos_q = n_keys - 1, vc_one = 1, row0 = 0, bcnt = 9;
            auto scope  = ws.scope();
            Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
            Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
            Tensor p_d  = ws.alloc(DType::I32, {1, 1});
            Tensor vc_d = ws.alloc(DType::I32, {1});
            Tensor r_d  = ws.alloc(DType::I32, {1});
            Tensor bi_d = ws.alloc(DType::I32, {512, 1, 1});
            Tensor bc_d = ws.alloc(DType::I32, {1, 1});
            Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
            CUDA_CHECK(cudaMemsetAsync(q_d.data, 0, q_d.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(g_d.data, 0, g_d.bytes(), stream));
            CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos_q, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &vc_one, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids.data(), bids.size() * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(bc_d.data, &bcnt, 4, cudaMemcpyHostToDevice, stream));
            qsa_sparse_gqa(q_d, g_d, qcv.main, {p_d, vc_d, r_d}, {bi_d, bc_d}, ContextBucket::K2, ws,
                           o_d, exec);
            std::vector<__nv_bfloat16> o_h(q_heads * kD);
            CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            float max_a = 0.0f;
            for (auto v : o_h) {
                const float fv = __bfloat162float(v);
                if (!std::isfinite(fv)) {
                    throw std::runtime_error("QSA mixed-V cancellation produced non-finite output");
                }
                max_a = std::max(max_a, std::fabs(fv));
            }
            std::printf("  [QSA cross-tile mixed-V cancel] max_abs=%.6f\n", max_a);
            if (max_a > 0.01f) {
                throw std::runtime_error("QSA mixed-V cancellation failed: max_abs=" +
                                         std::to_string(max_a));
            }
        }

        // 7. Round-4 P1-5 & Round-5 P1-3: Finite natural logits near FLT_MAX (1.5*2^110 and 2^111 -> 3.40199e38)
        //    across multi-split Dense W=1 (512 keys) and multi-split QSA (2048 keys).
        for (float q_big : {1.5f * std::ldexp(1.0f, 110), std::ldexp(1.0f, 111)}) {
            // 7a. Dense W=1 multi-split (512 keys -> multiple KV splits in K2 bucket).
            {
                const int q_heads = 24, kv_heads = 4, n_keys = 512;
                const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
                Int4PagedCacheHarness cache(dev, kv_heads, 16, 1);
                OwnedArena owned_ws(dev, 64ull << 20);
                MemoryArena& ws = owned_ws.arena;
                auto k_one      = make_rht_vec(kv_heads, 8192.0f);
                auto v_one      = make_rht_vec(kv_heads, 1.0f);
                auto q_one      = make_rht_vec(q_heads, q_big);
                // Populate 511 prefix keys via prefill, then W=1 direct multi-split at pos=511.
                std::vector<__nv_bfloat16> k_pre(static_cast<std::size_t>(n_keys - 1) * kv_heads * kD);
                std::vector<__nv_bfloat16> v_pre(static_cast<std::size_t>(n_keys - 1) * kv_heads * kD);
                std::vector<__nv_bfloat16> q_pre(static_cast<std::size_t>(n_keys - 1) * q_heads * kD,
                                                 __float2bfloat16_rn(0.0f));
                for (int t = 0; t < n_keys - 1; ++t) {
                    std::copy(k_one.begin(), k_one.end(),
                              k_pre.begin() + static_cast<std::size_t>(t) * kv_heads * kD);
                    std::copy(v_one.begin(), v_one.end(),
                              v_pre.begin() + static_cast<std::size_t>(t) * kv_heads * kD);
                }
                {
                    std::vector<std::int32_t> p_pre(n_keys - 1);
                    std::iota(p_pre.begin(), p_pre.end(), 0);
                    auto scope = ws.scope();
                    Tensor q_d = ws.alloc(DType::BF16, {kD, q_heads, n_keys - 1, 1});
                    Tensor k_d = ws.alloc(DType::BF16, {kD, kv_heads, n_keys - 1, 1});
                    Tensor v_d = ws.alloc(DType::BF16, {kD, kv_heads, n_keys - 1, 1});
                    Tensor p_d = ws.alloc(DType::I32, {n_keys - 1, 1});
                    Tensor r_d = ws.alloc(DType::I32, {1});
                    Tensor o_d = ws.alloc(DType::BF16, {kD, q_heads, n_keys - 1, 1});
                    std::int32_t row0 = 0;
                    CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_pre.data(), q_pre.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_pre.data(), k_pre.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_pre.data(), v_pre.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(p_d.data, p_pre.data(), p_pre.size() * 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                    causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                             cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                }
                {
                    auto scope        = ws.scope();
                    Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                    Tensor r_d        = ws.alloc(DType::I32, {1});
                    Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    std::int32_t lp   = n_keys - 1, row0 = 0;
                    CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_one.data(), q_one.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(k_d.data, k_one.data(), k_one.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(v_d.data, v_one.data(), v_one.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(p_d.data, &lp, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                    causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                             cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                    std::vector<__nv_bfloat16> o_h(q_heads * kD);
                    CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<float> ref(q_heads * kD);
                    for (int h = 0; h < q_heads; ++h)
                        for (int d = 0; d < kD; ++d) ref[h * kD + d] = rht_sign_is_neg(d) ? -1.0f : 1.0f;
                    check_close("Dense W=1 multi-split Q=1.5*2^110", o_h, ref, 0.05, 0.01);
                }
            }
            // 7b. QSA multi-split (2048 keys across 32 pages -> multiple splits in K4 bucket, gate=0 -> sigmoid=0.5).
            {
                const int q_heads = 16, kv_heads = 2, n_keys = 2048;
                QsaInt4Harness harness(dev, 40, 1);
                OwnedArena owned_ws(dev, 64ull << 20);
                MemoryArena& ws = owned_ws.arena;
                auto q_one      = make_rht_vec(q_heads, q_big);
                float kf[kD], vf[kD];
                for (int d = 0; d < kD; ++d) {
                    const float sgn = rht_sign_is_neg(d) ? -1.0f : 1.0f;
                    kf[d]           = 8192.0f * sgn;
                    vf[d]           = 1.0f * sgn;
                }
                std::uint8_t kc[128], vc[128];
                __half ks[8], vsc[8];
                std::vector<double> dummy_rot(kD);
                cpu_quantize_i4_g32(kf, kc, ks, dummy_rot.data());
                cpu_quantize_i4_g32(vf, vc, vsc, dummy_rot.data());
                const auto qcv = harness.cache_view();
                for (int pos = 0; pos < n_keys; ++pos) {
                    const auto rec = harness.page_table_host[pos >> 6];
                    const int off  = pos & 63;
                    for (int h = 0; h < kv_heads; ++h) {
                        const auto k_off = rec + off * qcv.main.k_pages.row_stride_bytes() +
                                           h * qcv.main.k_pages.head_stride_bytes();
                        const auto ks_off = rec + off * qcv.main.k_scale_pages.row_stride_bytes() +
                                            h * qcv.main.k_scale_pages.head_stride_bytes();
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.k_pages.data()) + k_off, kc, 128,
                            cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.v_pages.data()) + k_off, vc, 128,
                            cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.k_scale_pages.data()) + ks_off, ks,
                            16, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.v_scale_pages.data()) + ks_off, vsc,
                            16, cudaMemcpyHostToDevice, stream));
                    }
                }
                std::vector<std::int32_t> bids(512);
                std::iota(bids.begin(), bids.end(), 0);
                std::int32_t pos_q = n_keys - 1, vc_one = 1, row0 = 0, bcnt = 512;
                auto scope  = ws.scope();
                Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor p_d  = ws.alloc(DType::I32, {1, 1});
                Tensor vc_d = ws.alloc(DType::I32, {1});
                Tensor r_d  = ws.alloc(DType::I32, {1});
                Tensor bi_d = ws.alloc(DType::I32, {512, 1, 1});
                Tensor bc_d = ws.alloc(DType::I32, {1, 1});
                Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, q_one.data(), q_one.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(g_d.data, 0, g_d.bytes(), stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos_q, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &vc_one, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids.data(), bids.size() * 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(bc_d.data, &bcnt, 4, cudaMemcpyHostToDevice, stream));
                qsa_sparse_gqa(q_d, g_d, qcv.main, {p_d, vc_d, r_d}, {bi_d, bc_d},
                               ContextBucket::K8, ws, o_d, exec);
                std::vector<__nv_bfloat16> o_h(q_heads * kD);
                CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> ref(q_heads * kD);
                for (int h = 0; h < q_heads; ++h)
                    for (int d = 0; d < kD; ++d) ref[h * kD + d] = rht_sign_is_neg(d) ? -0.5f : 0.5f;
                check_close("QSA multi-split Q=1.5*2^110", o_h, ref, 0.05, 0.01);
            }
        }

        // 8. Round-6 P1-3: Small-Q preservation (W=1, pos=1, Q=2^-24*RHT_sign, K={8192,-8192}*RHT_sign,
        //    V={128,-128}*RHT_sign -> expected ~0.99949 * RHT_sign, must not underflow Q to FP16 zero).
        {
            const int q_heads = 24, kv_heads = 4;
            const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
            Int4PagedCacheHarness cache(dev, kv_heads, 4, 1);
            OwnedArena owned_ws(dev, 64ull << 20);
            MemoryArena& ws = owned_ws.arena;
            auto k0         = make_rht_vec(kv_heads, 8192.0f);
            auto k1         = make_rht_vec(kv_heads, -8192.0f);
            auto v0         = make_rht_vec(kv_heads, 128.0f);
            auto v1         = make_rht_vec(kv_heads, -128.0f);
            auto q0         = make_rht_vec(q_heads, std::ldexp(1.0f, -24));
            std::vector<__nv_bfloat16> zq(q0.size(), __float2bfloat16_rn(0.0f));
            CpuOracleRow oracle(kv_heads, 16);
            oracle.write_token(0, k0, v0, 0);
            oracle.write_token(1, k1, v1, 0);
            {
                auto scope        = ws.scope();
                Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                Tensor r_d        = ws.alloc(DType::I32, {1});
                Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                std::int32_t pos0 = 0, row0 = 0;
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, zq.data(), zq.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(k_d.data, k0.data(), k0.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(v_d.data, v0.data(), v0.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos0, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                         cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
            }
            {
                auto scope        = ws.scope();
                Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                Tensor r_d        = ws.alloc(DType::I32, {1});
                Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                std::int32_t pos1 = 1, row0 = 0;
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, q0.data(), q0.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(k_d.data, k1.data(), k1.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(v_d.data, v1.data(), v1.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos1, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                         cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                std::vector<__nv_bfloat16> o_h(q_heads * kD);
                CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> ref;
                oracle.attention(q0, 0, 1, q_heads, scale, ref);
                check_close("Dense W=1 small-Q 2^-24", o_h, ref, 0.05, 0.02);
            }
        }

        // 9. Round-7 P1-2: Small-Q upscaling in BOTH Dense and QSA (Q = 2^-21 * e_0, K = {+2^22,-2^22}*e_0,
        //    V = {+16,-16}*RHT_sign, gate=0 -> Dense ~1.98868*RHT_sign, QSA ~0.99434*RHT_sign).
        {
            auto make_e0 = [&](int rows, float mag) {
                std::vector<__nv_bfloat16> buf(static_cast<std::size_t>(rows) * kD,
                                               __float2bfloat16_rn(0.0f));
                for (int r = 0; r < rows; ++r)
                    buf[static_cast<std::size_t>(r) * kD + 0] = __float2bfloat16_rn(mag);
                return buf;
            };
            // 9a. Dense W=1
            {
                const int q_heads = 24, kv_heads = 4;
                const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
                Int4PagedCacheHarness cache(dev, kv_heads, 4, 1);
                OwnedArena owned_ws(dev, 64ull << 20);
                MemoryArena& ws = owned_ws.arena;
                auto k0         = make_e0(kv_heads, std::ldexp(1.0f, 22));
                auto k1         = make_e0(kv_heads, -std::ldexp(1.0f, 22));
                auto v0         = make_rht_vec(kv_heads, 16.0f);
                auto v1         = make_rht_vec(kv_heads, -16.0f);
                auto q1         = make_e0(q_heads, std::ldexp(1.0f, -21));
                std::vector<__nv_bfloat16> zq(q1.size(), __float2bfloat16_rn(0.0f));
                CpuOracleRow oracle(kv_heads, 16);
                oracle.write_token(0, k0, v0, 0);
                oracle.write_token(1, k1, v1, 0);
                {
                    auto scope        = ws.scope();
                    Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                    Tensor r_d        = ws.alloc(DType::I32, {1});
                    Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    std::int32_t pos0 = 0, row0 = 0;
                    CUDA_CHECK(cudaMemcpyAsync(q_d.data, zq.data(), zq.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(k_d.data, k0.data(), k0.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(v_d.data, v0.data(), v0.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos0, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                    causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                             cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                }
                {
                    auto scope        = ws.scope();
                    Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                    Tensor r_d        = ws.alloc(DType::I32, {1});
                    Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    std::int32_t pos1 = 1, row0 = 0;
                    CUDA_CHECK(cudaMemcpyAsync(q_d.data, q1.data(), q1.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(k_d.data, k1.data(), k1.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(v_d.data, v1.data(), v1.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos1, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                    causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                             cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                    std::vector<__nv_bfloat16> o_h(q_heads * kD);
                    CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<float> ref;
                    oracle.attention(q1, 0, 1, q_heads, scale, ref);
                    check_close("Dense W=1 small-Q 2^-21*e0", o_h, ref, 0.05, 0.02);
                }
            }
            // 9b. QSA W=1
            {
                const int q_heads = 16, kv_heads = 2;
                QsaInt4Harness harness(dev, 4, 1);
                OwnedArena owned_ws(dev, 64ull << 20);
                MemoryArena& ws = owned_ws.arena;
                auto k0         = make_e0(kv_heads, std::ldexp(1.0f, 22));
                auto k1         = make_e0(kv_heads, -std::ldexp(1.0f, 22));
                auto v0         = make_rht_vec(kv_heads, 16.0f);
                auto v1         = make_rht_vec(kv_heads, -16.0f);
                auto q1         = make_e0(q_heads, std::ldexp(1.0f, -21));
                std::vector<__nv_bfloat16> g1(q1.size(), __float2bfloat16_rn(0.0f));
                const auto qcv = harness.cache_view();
                const auto rec = harness.page_table_host[0];
                std::vector<std::vector<double>> kr(2), vr(2);
                for (int pos = 0; pos < 2; ++pos) {
                    kr[pos].resize(kv_heads * kD);
                    vr[pos].resize(kv_heads * kD);
                    const auto& ks_src = (pos == 0) ? k0 : k1;
                    const auto& vs_src = (pos == 0) ? v0 : v1;
                    for (int h = 0; h < kv_heads; ++h) {
                        float kf[kD], vf[kD];
                        for (int d = 0; d < kD; ++d) {
                            kf[d] = __bfloat162float(ks_src[h * kD + d]);
                            vf[d] = __bfloat162float(vs_src[h * kD + d]);
                        }
                        std::uint8_t kc[128], vc[128];
                        __half ks[8], vsc[8];
                        cpu_quantize_i4_g32(kf, kc, ks, &kr[pos][h * kD]);
                        cpu_quantize_i4_g32(vf, vc, vsc, &vr[pos][h * kD]);
                        const auto k_off = rec + pos * qcv.main.k_pages.row_stride_bytes() +
                                           h * qcv.main.k_pages.head_stride_bytes();
                        const auto ks_off = rec + pos * qcv.main.k_scale_pages.row_stride_bytes() +
                                            h * qcv.main.k_scale_pages.head_stride_bytes();
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.k_pages.data()) + k_off, kc, 128,
                            cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.v_pages.data()) + k_off, vc, 128,
                            cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.k_scale_pages.data()) + ks_off, ks,
                            16, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.v_scale_pages.data()) + ks_off, vsc,
                            16, cudaMemcpyHostToDevice, stream));
                    }
                }
                std::vector<std::int32_t> bids(512, 0);
                std::int32_t pos1 = 1, vc_one = 1, row0 = 0, bcnt = 0;
                auto scope  = ws.scope();
                Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor p_d  = ws.alloc(DType::I32, {1, 1});
                Tensor vc_d = ws.alloc(DType::I32, {1});
                Tensor r_d  = ws.alloc(DType::I32, {1});
                Tensor bi_d = ws.alloc(DType::I32, {512, 1, 1});
                Tensor bc_d = ws.alloc(DType::I32, {1, 1});
                Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, q1.data(), q1.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(g_d.data, 0, g_d.bytes(), stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos1, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &vc_one, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids.data(), bids.size() * 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(bc_d.data, &bcnt, 4, cudaMemcpyHostToDevice, stream));
                qsa_sparse_gqa(q_d, g_d, qcv.main, {p_d, vc_d, r_d}, {bi_d, bc_d},
                               ContextBucket::K2, ws, o_d, exec);
                std::vector<__nv_bfloat16> o_h(q_heads * kD);
                CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> ref;
                cpu_qsa_sparse_attn(kr, vr, q1, g1, 0, 1, bids.data(), 0, ref);
                check_close("QSA W=1 small-Q 2^-21*e0", o_h, ref, 0.05, 0.02);
            }
        }

        // 10. Round-8 P1-2: Mixed-magnitude INT4 queries (Q = s*[4,4,2^-23,-2^-23,0..], K = +-s*[0,0,2^21,-2^21,0..],
        //     V = +-16*s, gate=0 -> Dense ~0.49959*s, QSA ~0.24980*s).
        {
            auto make_rht_4 = [&](int rows, float c0, float c1, float c2, float c3) {
                std::vector<__nv_bfloat16> buf(static_cast<std::size_t>(rows) * kD,
                                               __float2bfloat16_rn(0.0f));
                const float cs[4]{c0, c1, c2, c3};
                for (int r = 0; r < rows; ++r)
                    for (int d = 0; d < 4; ++d)
                        buf[static_cast<std::size_t>(r) * kD + d] =
                            __float2bfloat16_rn(rht_sign_is_neg(d) ? -cs[d] : cs[d]);
                return buf;
            };
            // 10a. Dense W=1
            {
                const int q_heads = 24, kv_heads = 4;
                const AttentionHeadGeometry geom{kD, q_heads, kv_heads};
                Int4PagedCacheHarness cache(dev, kv_heads, 4, 1);
                OwnedArena owned_ws(dev, 64ull << 20);
                MemoryArena& ws = owned_ws.arena;
                auto k0         = make_rht_4(kv_heads, 0.0f, 0.0f, std::ldexp(1.0f, 21), -std::ldexp(1.0f, 21));
                auto k1         = make_rht_4(kv_heads, 0.0f, 0.0f, -std::ldexp(1.0f, 21), std::ldexp(1.0f, 21));
                auto v0         = make_rht_vec(kv_heads, 16.0f);
                auto v1         = make_rht_vec(kv_heads, -16.0f);
                auto q1         = make_rht_4(q_heads, 4.0f, 4.0f, std::ldexp(1.0f, -23), -std::ldexp(1.0f, -23));
                std::vector<__nv_bfloat16> zq(q1.size(), __float2bfloat16_rn(0.0f));
                CpuOracleRow oracle(kv_heads, 16);
                oracle.write_token(0, k0, v0, 0);
                oracle.write_token(1, k1, v1, 0);
                {
                    auto scope        = ws.scope();
                    Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                    Tensor r_d        = ws.alloc(DType::I32, {1});
                    Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    std::int32_t pos0 = 0, row0 = 0;
                    CUDA_CHECK(cudaMemcpyAsync(q_d.data, zq.data(), zq.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(k_d.data, k0.data(), k0.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(v_d.data, v0.data(), v0.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos0, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                    causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                             cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                }
                {
                    auto scope        = ws.scope();
                    Tensor q_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    Tensor k_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor v_d        = ws.alloc(DType::BF16, {kD, kv_heads, 1, 1});
                    Tensor p_d        = ws.alloc(DType::I32, {1, 1});
                    Tensor r_d        = ws.alloc(DType::I32, {1});
                    Tensor o_d        = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                    std::int32_t pos1 = 1, row0 = 0;
                    CUDA_CHECK(cudaMemcpyAsync(q_d.data, q1.data(), q1.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(k_d.data, k1.data(), k1.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(v_d.data, v1.data(), v1.size() * 2, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos1, 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                    causal_softmax_attention(q_d, k_d, v_d, p_d, Tensor{}, r_d, geom, scale,
                                             cache.batch_view(), ContextBucket::K2, ws, o_d, exec);
                    std::vector<__nv_bfloat16> o_h(q_heads * kD);
                    CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<float> ref;
                    oracle.attention(q1, 0, 1, q_heads, scale, ref);
                    check_close("Dense W=1 mixed-mag Q", o_h, ref, 0.02, 0.02);
                }
            }
            // 10b. QSA W=1
            {
                const int q_heads = 16, kv_heads = 2;
                QsaInt4Harness harness(dev, 4, 1);
                OwnedArena owned_ws(dev, 64ull << 20);
                MemoryArena& ws = owned_ws.arena;
                auto k0         = make_rht_4(kv_heads, 0.0f, 0.0f, std::ldexp(1.0f, 21), -std::ldexp(1.0f, 21));
                auto k1         = make_rht_4(kv_heads, 0.0f, 0.0f, -std::ldexp(1.0f, 21), std::ldexp(1.0f, 21));
                auto v0         = make_rht_vec(kv_heads, 16.0f);
                auto v1         = make_rht_vec(kv_heads, -16.0f);
                auto q1         = make_rht_4(q_heads, 4.0f, 4.0f, std::ldexp(1.0f, -23), -std::ldexp(1.0f, -23));
                std::vector<__nv_bfloat16> g1(q1.size(), __float2bfloat16_rn(0.0f));
                const auto qcv = harness.cache_view();
                const auto rec = harness.page_table_host[0];
                std::vector<std::vector<double>> kr(2), vr(2);
                for (int pos = 0; pos < 2; ++pos) {
                    kr[pos].resize(kv_heads * kD);
                    vr[pos].resize(kv_heads * kD);
                    const auto& ks_src = (pos == 0) ? k0 : k1;
                    const auto& vs_src = (pos == 0) ? v0 : v1;
                    for (int h = 0; h < kv_heads; ++h) {
                        float kf[kD], vf[kD];
                        for (int d = 0; d < kD; ++d) {
                            kf[d] = __bfloat162float(ks_src[h * kD + d]);
                            vf[d] = __bfloat162float(vs_src[h * kD + d]);
                        }
                        std::uint8_t kc[128], vc[128];
                        __half ks[8], vsc[8];
                        cpu_quantize_i4_g32(kf, kc, ks, &kr[pos][h * kD]);
                        cpu_quantize_i4_g32(vf, vc, vsc, &vr[pos][h * kD]);
                        const auto k_off = rec + pos * qcv.main.k_pages.row_stride_bytes() +
                                           h * qcv.main.k_pages.head_stride_bytes();
                        const auto ks_off = rec + pos * qcv.main.k_scale_pages.row_stride_bytes() +
                                            h * qcv.main.k_scale_pages.head_stride_bytes();
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.k_pages.data()) + k_off, kc, 128,
                            cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.v_pages.data()) + k_off, vc, 128,
                            cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.k_scale_pages.data()) + ks_off, ks,
                            16, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            static_cast<std::uint8_t*>(qcv.main.v_scale_pages.data()) + ks_off, vsc,
                            16, cudaMemcpyHostToDevice, stream));
                    }
                }
                std::vector<std::int32_t> bids(512, 0);
                std::int32_t pos1 = 1, vc_one = 1, row0 = 0, bcnt = 0;
                auto scope  = ws.scope();
                Tensor q_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor g_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                Tensor p_d  = ws.alloc(DType::I32, {1, 1});
                Tensor vc_d = ws.alloc(DType::I32, {1});
                Tensor r_d  = ws.alloc(DType::I32, {1});
                Tensor bi_d = ws.alloc(DType::I32, {512, 1, 1});
                Tensor bc_d = ws.alloc(DType::I32, {1, 1});
                Tensor o_d  = ws.alloc(DType::BF16, {kD, q_heads, 1, 1});
                CUDA_CHECK(cudaMemcpyAsync(q_d.data, q1.data(), q1.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemsetAsync(g_d.data, 0, g_d.bytes(), stream));
                CUDA_CHECK(cudaMemcpyAsync(p_d.data, &pos1, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(vc_d.data, &vc_one, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(r_d.data, &row0, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(bi_d.data, bids.data(), bids.size() * 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(bc_d.data, &bcnt, 4, cudaMemcpyHostToDevice, stream));
                qsa_sparse_gqa(q_d, g_d, qcv.main, {p_d, vc_d, r_d}, {bi_d, bc_d},
                               ContextBucket::K2, ws, o_d, exec);
                std::vector<__nv_bfloat16> o_h(q_heads * kD);
                CUDA_CHECK(cudaMemcpyAsync(o_h.data(), o_d.data, o_h.size() * 2, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> ref;
                cpu_qsa_sparse_attn(kr, vr, q1, g1, 0, 1, bids.data(), 0, ref);
                check_close("QSA W=1 mixed-mag Q", o_h, ref, 0.02, 0.02);
            }
        }
    }
}

} // namespace

int main() {
    try {
        DeviceContext ctx(0);
        const auto& prop = ctx.properties();
        std::printf("Running ninfer_int4_v100_test on %s (SM %d.%d, %d SMs)\n", prop.name,
                    prop.major, prop.minor, prop.multiProcessorCount);
        run_single_seq_suite(ctx, 24, 4);
        run_single_seq_suite(ctx, 16, 2);
        run_multibatch_and_ragged_suite(ctx);
        run_qsa_int4_suite(ctx);
        run_hardening_regression_suite(ctx);

        std::printf("ALL ninfer_int4_v100_test PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
