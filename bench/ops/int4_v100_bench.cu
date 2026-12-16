#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/kv_cache/kernels/write.h"
#include "ops/softmax_attention/dense/causal_cache/int4/v100/launch.h"
#include "ops/softmax_attention/dense/causal_cache/int4/v100/volta_direct_i4.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/volta_direct.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::detail;

namespace {

constexpr int kD      = 256;
constexpr int kQHeads = 24;
constexpr int kKVHeads = 4;

struct OwnedArena {
    void* ptr = nullptr;
    MemoryArena arena;

    OwnedArena(Device dev, std::size_t nbytes)
        : ptr(alloc_raw(nbytes)), arena(MemorySpan{ptr, nbytes, dev}) {}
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

struct BenchCache {
    KvCacheStorage storage;
    int max_pages;
    int max_rows;
    KVPageLayout page_layout;
    OwnedArena owned;
    MemorySpan storage_buf;
    Tensor page_table;

    static KVPageLayout make_layout(KvCacheStorage st) {
        const auto sl = paged_kv_storage_layout(st, kD);
        KVPageGeometry geom;
        geom.page_tokens = kPagedKVPageSize;
        geom.planes.push_back({sl.key.data_dtype, sl.key.data_leading_extent, kKVHeads});
        geom.planes.push_back({sl.value.data_dtype, sl.value.data_leading_extent, kKVHeads});
        geom.planes.push_back({sl.key.scale_dtype, sl.key.scale_leading_extent, kKVHeads});
        geom.planes.push_back({sl.value.scale_dtype, sl.value.scale_leading_extent, kKVHeads});
        return plan_kv_page_layout(geom);
    }

    BenchCache(Device dev, KvCacheStorage st, int pages, int rows)
        : storage(st), max_pages(pages), max_rows(rows), page_layout(make_layout(st)),
          owned(dev, static_cast<std::size_t>(pages) * rows * page_layout.page_bytes +
                         64 * 1024 * 1024) {
        const std::size_t total_pages = static_cast<std::size_t>(pages) * rows;
        const std::size_t buf_bytes   = total_pages * page_layout.page_bytes;
        storage_buf                   = owned.arena.alloc_bytes(buf_bytes, page_layout.alignment);
        // Fill with deterministic non-zero bytes (scales valid FP16 ~0.05 via memset 0x26 -> 0x2626 ~0.024).
        CUDA_CHECK(cudaMemset(storage_buf.data, 0x26, buf_bytes));
        page_table = owned.arena.alloc(DType::I64, {pages, rows});
        std::vector<std::int64_t> pt(total_pages);
        for (int r = 0; r < rows; ++r) {
            for (int p = 0; p < pages; ++p) {
                pt[r * pages + p] =
                    static_cast<std::int64_t>(r * pages + p) * page_layout.page_bytes;
            }
        }
        CUDA_CHECK(cudaMemcpy(page_table.data, pt.data(), pt.size() * sizeof(std::int64_t),
                              cudaMemcpyHostToDevice));
    }

    PagedKVBatchLayerView view() const {
        PagedRecordView records{storage_buf, page_table,
                                static_cast<std::uint32_t>(kPagedKVPageSize)};
        return PagedKVBatchLayerView{
            .k_pages       = {records, page_layout.planes[0]},
            .v_pages       = {records, page_layout.planes[1]},
            .k_scale_pages = {records, page_layout.planes[2]},
            .v_scale_pages = {records, page_layout.planes[3]},
            .head_dim      = kD,
            .num_kv_heads  = kKVHeads,
            .storage       = storage,
        };
    }
};

template <typename Fn>
float bench_cold_us(void* l2_flush, std::size_t flush_bytes, cudaStream_t stream, Fn&& fn,
                    int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) {
        CUDA_CHECK(cudaMemsetAsync(l2_flush, i & 0xff, flush_bytes, stream));
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> ms(iters);
    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemsetAsync(l2_flush, (i + 17) & 0xff, flush_bytes, stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev0, ev1));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    std::sort(ms.begin(), ms.end());
    return ms[iters / 2] * 1000.0f;
}

} // namespace

int main() {
    DeviceContext ctx(0);
    const Device dev          = ctx.device();
    const auto& prop          = ctx.properties();
    const int sms             = ctx.multiprocessor_count();
    const cudaStream_t stream = ctx.stream();
    std::printf("Volta INT4 (RHT+G32) vs INT8 Cold-L2 Microbenchmark on %s (%d SMs)\n\n",
                prop.name, sms);

    constexpr int kMaxPages = 3648; // 233,472 tokens (> 232K)
    constexpr int kMaxBatch = 2;
    BenchCache i8_cache(dev, KvCacheStorage::Int8Group64, kMaxPages, kMaxBatch);
    BenchCache i4_cache(dev, KvCacheStorage::Int4Group32, kMaxPages, kMaxBatch);

    void* l2_flush = nullptr;
    constexpr std::size_t kFlushBytes = 32 * 1024 * 1024;
    CUDA_CHECK(cudaMalloc(&l2_flush, kFlushBytes));

    OwnedArena owned_ws(dev, 512 * 1024 * 1024);
    MemoryArena& ws   = owned_ws.arena;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    // 1. Write throughput comparison (2048 tokens, 1 layer & 16-layer extrapolation)
    {
        auto scope = ws.scope();
        constexpr int W = 2048;
        Tensor k_d = ws.alloc(DType::BF16, {kD, kKVHeads, W, 1});
        Tensor v_d = ws.alloc(DType::BF16, {kD, kKVHeads, W, 1});
        Tensor p_d = ws.alloc(DType::I32, {W, 1});
        Tensor r_d = ws.alloc(DType::I32, {1});
        CUDA_CHECK(cudaMemset(k_d.data, 0x3c, W * kKVHeads * kD * 2));
        CUDA_CHECK(cudaMemset(v_d.data, 0x3c, W * kKVHeads * kD * 2));
        std::vector<std::int32_t> pos_h(W);
        for (int i = 0; i < W; ++i) pos_h[i] = i;
        const std::int32_t row0 = 0;
        CUDA_CHECK(cudaMemcpy(p_d.data, pos_h.data(), W * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(r_d.data, &row0, 4, cudaMemcpyHostToDevice));
        const float w8_us = bench_cold_us(l2_flush, kFlushBytes, stream, [&] {
            kv::launch_paged_write(kv::PagedWriteInstance::WarpRows256, k_d, v_d, p_d, Tensor{},
                                   r_d, i8_cache.view(), stream);
        });
        const float w4_us = bench_cold_us(l2_flush, kFlushBytes, stream, [&] {
            kv::launch_paged_write(kv::PagedWriteInstance::WarpRows256, k_d, v_d, p_d, Tensor{},
                                   r_d, i4_cache.view(), stream);
        });
        std::printf("[KV Write 2048 tok] INT8=%.1f us (16L=%.2f ms) | INT4=%.1f us (16L=%.2f ms) | speedup=%.2fx\n\n",
                    w8_us, w8_us * 16 / 1000.f, w4_us, w4_us * 16 / 1000.f, w8_us / w4_us);
    }

    // 2. Decode attention: INT8 vs INT4 across N, W, B
    struct Shape {
        int n;
        int w;
        int b;
    };
    const Shape shapes[] = {
        {4096, 1, 1},    {16384, 1, 1},   {32768, 1, 1},  {65536, 1, 1},
        {131072, 1, 1},  {232000, 1, 1},  {32768, 8, 1},  {65536, 8, 1},
        {131072, 8, 1},  {232000, 8, 1},  {65536, 8, 2},  {131072, 8, 2},
        {232000, 8, 2},
    };

    std::printf("%-18s %10s %10s %10s %10s %10s\n", "Shape (N/W/B)", "INT8 (us)", "INT4 (us)",
                "Speedup", "INT4_2xSM", "INT4_8xSM");
    std::printf("------------------------------------------------------------------------\n");

    for (const auto& s : shapes) {
        auto scope = ws.scope();
        Tensor q_d  = ws.alloc(DType::BF16, {kD, kQHeads, s.w, s.b});
        Tensor o_d  = ws.alloc(DType::BF16, {kD, kQHeads, s.w, s.b});
        Tensor p_d  = ws.alloc(DType::I32, {s.w, s.b});
        Tensor r_d  = ws.alloc(DType::I32, {s.b});
        CUDA_CHECK(cudaMemset(q_d.data, 0x3c, static_cast<std::size_t>(s.b) * s.w * kQHeads * kD * 2));
        std::vector<std::int32_t> pos_h(s.b * s.w), rows_h(s.b);
        for (int b = 0; b < s.b; ++b) {
            rows_h[b] = b;
            for (int w = 0; w < s.w; ++w) pos_h[b * s.w + w] = s.n - s.w + w;
        }
        CUDA_CHECK(cudaMemcpy(p_d.data, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(r_d.data, rows_h.data(), rows_h.size() * 4, cudaMemcpyHostToDevice));

        const ContextBucket bucket = ContextBucket::K256;
        const auto p               = make_causal_operands(q_d, p_d, o_d, scale, int(context_bucket_tokens(bucket)));

        const auto plan8 = select_int8_kv_causal_plan(kQHeads, s.w, s.b, bucket, sms);
        const auto plan4 = select_int4_kv_causal_plan(kQHeads, s.w, s.b, bucket, sms);
        const int max_cap = std::max({plan8.partition.capacity, plan4.partition.capacity, 12 * sms / kKVHeads});
        const auto partial = allocate_causal_partials(ws, kQHeads, s.w, max_cap, s.b);
        auto* prep_q = static_cast<half*>(
            ws.alloc_bytes(volta_direct_i4_prepared_q_bytes(kQHeads, s.w, s.b), 256).data);

        const auto i8_view = make_quantized_causal_cache_view<Int8KvReadView>(i8_cache.view(), nullptr, &r_d);
        const auto i4_view = make_quantized_causal_cache_view<Int4KvReadView>(i4_cache.view(), nullptr, &r_d);

        const float t8 = bench_cold_us(l2_flush, kFlushBytes, stream, [&] {
            volta_direct_i8_attention(p, i8_view, plan8.partition, partial.view(), prep_q, stream);
        });
        const float t4 = bench_cold_us(l2_flush, kFlushBytes, stream, [&] {
            volta_direct_i4_attention(p, i4_view, plan4.partition, partial.view(), prep_q, stream);
        });

        auto mk_part = [&](int mult) {
            CausalKvPartition part{1, causal_partition_target(mult * sms, s.b * kKVHeads)};
            part.single_target = causal_partition_target(mult * sms, kKVHeads);
            part.key_shift     = 5;
            part.capacity      = part.active(int(context_bucket_tokens(bucket)));
            return part;
        };

        float t4_a = 0.f, t4_b = 0.f;
        if (s.b == 1) {
            const auto pa = mk_part(s.w == 1 ? 8 : 4);
            const auto pb = mk_part(s.w == 1 ? 12 : 8);
            t4_a = bench_cold_us(l2_flush, kFlushBytes, stream, [&] {
                volta_direct_i4_attention(p, i4_view, pa, partial.view(), prep_q, stream);
            });
            t4_b = bench_cold_us(l2_flush, kFlushBytes, stream, [&] {
                volta_direct_i4_attention(p, i4_view, pb, partial.view(), prep_q, stream);
            });
        }

        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "%dK / W=%d / B=%d", s.n / 1000, s.w, s.b);
        if (s.b == 1) {
            std::printf("%-18s %10.1f %10.1f %9.2fx %10.1f %10.1f\n", lbl, t8, t4, t8 / t4, t4_a,
                        t4_b);
        } else {
            std::printf("%-18s %10.1f %10.1f %9.2fx %10s %10s\n", lbl, t8, t4, t8 / t4, "-", "-");
        }
    }

    CUDA_CHECK(cudaFree(l2_flush));
    return 0;
}
