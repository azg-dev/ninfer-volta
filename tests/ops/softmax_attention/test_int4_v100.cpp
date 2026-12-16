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
        // Scramble physical page order so non-contiguous page tables are always exercised.
        for (int r = 0; r < rows; ++r) {
            for (int p = 0; p < pages; ++p) {
                const int phys = r * pages + ((p * 7 + 3) % pages);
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
        const double e = std::fabs(g - r);
        max_abs        = std::max(max_abs, e);
        num += e * e;
        den += r * r;
    }
    const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    std::printf("  [%s] max_abs=%.5f rel_l2=%.5f\n", label, max_abs, rel_l2);
    if (max_abs > max_abs_tol || rel_l2 > rel_l2_tol) {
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
            geom, KvCacheStorage::Int4Group32, ContextBucketRange{bucket}, 2, 1, 8, sms),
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

    // Batched B=2 decode W=1 & verify W=8 (both live, AND with row 1 inert valid=0!).
    for (int width : {1, 8}) {
        for (bool inert_row1 : {false, true}) {
            auto q_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * q_heads * kD);
            auto k_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * kv_heads * kD);
            auto v_h = rand_bf16(rng, static_cast<std::size_t>(2 * width) * kv_heads * kD);
            const int base0 = inert_row1 ? (width == 1 ? 521 : 530) : (width == 1 ? 520 : 522);
            const int base1 = (width == 1 ? 95 : 96);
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

        std::printf("ALL ninfer_int4_v100_test PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
