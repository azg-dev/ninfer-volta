#include "ops/linear/projection/runner.h"
#include "core/platform.h"
#if NINFER_TARGET_V100
#include "core/weight_view.h"
#include "ninfer/ops/volta_fused.h"
#endif

#include <array>
#include <cmath>
#include <exception>
#include <iostream>

namespace {
using namespace ninfer::test::linear_weights;

using namespace ninfer;
using namespace ninfer::test::linear;
namespace linear_suite = ninfer::test::linear_suite;

constexpr Invocation a16(std::int32_t t) { return {t}; }

constexpr Invocation convenience(std::int32_t t) { return {t, CallForm::A16Convenience}; }

constexpr Invocation graph(std::int32_t t) {
    return {t, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true};
}

#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
auto padded_head(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    auto packed     = make_q4_g64_fp16_weight(n, k + 128, seed);
    packed.geometry = {};
    packed.weight.k = packed.weight.shape[1] = k;
    return packed;
}
#endif

void q4_a16_conformance(Suite& suite) {
#if NINFER_TARGET_V100
    {
        const std::array volta_q4_head{convenience(1), graph(4), a16(8), a16(9), a16(16), a16(17)};
        ShapeCase c{248320, 2048, 9201U, Comparison::Sampled, true, volta_q4_head};
        c.volta_packed = true;
        add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, make_q4_g64_fp16_weight, c);
        for (auto pat : {ActivationPattern::Cancellation, ActivationPattern::KTail}) {
            ShapeCase cs{1024, 5120, 9203U, Comparison::Full, true, volta_q4_head, pat};
            cs.volta_packed = true;
            add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, make_q4_g64_fp16_weight,
                      cs);
        }
        suite.add(
            linear_suite::make_case("q4", 1024, 5120, 1, ops::LinearPolicy::A16Only,
                                    linear_suite::Execution::Eager, "volta-packed/exceptional"),
            [] {
                constexpr int N = 1024, K = 5120, Groups = K / 64;
                auto& env = ninfer::test::cuda_environment().context;
                auto exec = env.execution_view();
                const std::array<std::uint64_t, 2> shape{N, K};
                const auto geom =
                    weight_geometry(QType::Q4_G64_FP16, QuantLayout::RowSplit, shape);
                auto to_fp16 = [](float f) -> std::uint16_t {
                    int exp;
                    const float frac = std::frexp(std::fabs(f), &exp);
                    const int e16    = exp - 1 + 15;
                    const int m      = static_cast<int>(std::lrint((frac * 2.f - 1.f) * 1024.f));
                    return static_cast<std::uint16_t>((e16 << 10) | m);
                };
                int failures = 0;
                // 1. Mixed-magnitude underflow (x=[1, 2^-26..], q=[0,7..], sc=2048) over T={1,4,9}.
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0x77u);
                    for (int r = 0; r < N; ++r) codes[std::size_t(r) * Groups * 32] = 0x70u;
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(2048.f));
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    const double exp = 5119.0 * 7.0 * 2048.0 * std::ldexp(1.0, -26);
                    for (int T : {1, 4, 9}) {
                        std::vector<std::uint16_t> hx(
                            std::size_t(K) * T, ninfer::test::f32_to_bf16(std::ldexp(1.f, -26)));
                        for (int t = 0; t < T; ++t)
                            hx[std::size_t(t) * K + 0] = ninfer::test::f32_to_bf16(1.f);
                        DeviceBuffer dx(env.device(), hx.size() * 2),
                            dout(env.device(), std::size_t(N) * T * 2);
                        dx.copy_from_host(hx.data(), dx.size());
                        Tensor tx(dx.span(), DType::BF16, {K, T}),
                            tout(dout.span(), DType::BF16, {N, T});
                        ops::linear(tx, w, tout, exec);
                        env.synchronize();
                        std::vector<std::uint16_t> got(std::size_t(N) * T);
                        CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(),
                                              cudaMemcpyDeviceToHost));
                        const float g0 = ninfer::test::bf16_to_f32(got[std::size_t(T - 1) * N]);
                        if (!std::isfinite(g0) || !(std::fabs(g0 - exp) < 0.02)) {
                            std::cerr << "volta q4 mixed-magnitude T=" << T << " got=" << g0
                                      << " exp=" << exp << '\n';
                            ++failures;
                        }
                    }
                }
                // 2. Overflow cancellation in FP64 fallback ([2^126, 2^126, 1], [4, -4, 1]) over T={1,4,9}.
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0u);
                    for (int r = 0; r < N; ++r) {
                        codes[std::size_t(r) * Groups * 32 + 0] = 0xc4u;
                        codes[std::size_t(r) * Groups * 32 + 1] = 0x01u;
                    }
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(1.f));
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    for (int T : {1, 4, 9}) {
                        std::vector<std::uint16_t> hx(std::size_t(K) * T,
                                                      ninfer::test::f32_to_bf16(0.f));
                        for (int t = 0; t < T; ++t) {
                            hx[std::size_t(t) * K + 0] =
                                ninfer::test::f32_to_bf16(std::ldexp(1.f, 126));
                            hx[std::size_t(t) * K + 1] =
                                ninfer::test::f32_to_bf16(std::ldexp(1.f, 126));
                            hx[std::size_t(t) * K + 2] = ninfer::test::f32_to_bf16(1.f);
                        }
                        DeviceBuffer dx(env.device(), hx.size() * 2),
                            dout(env.device(), std::size_t(N) * T * 2);
                        dx.copy_from_host(hx.data(), dx.size());
                        Tensor tx(dx.span(), DType::BF16, {K, T}),
                            tout(dout.span(), DType::BF16, {N, T});
                        ops::linear(tx, w, tout, exec);
                        env.synchronize();
                        std::vector<std::uint16_t> got(std::size_t(N) * T);
                        CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(),
                                              cudaMemcpyDeviceToHost));
                        const float g0 = ninfer::test::bf16_to_f32(got[std::size_t(T - 1) * N]);
                        if (!std::isfinite(g0) || std::fabs(g0 - 1.f) > 1e-3f) {
                            std::cerr << "volta q4 overflow-cancel T=" << T << " got=" << g0 << '\n';
                            ++failures;
                        }
                    }
                }
                // 3. Weight-side FP16 rounding cancellation (q=[3,2,...,1@64], sc=[1025,1]).
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0u);
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(1.f));
                    for (int r = 0; r < N; ++r) {
                        codes[std::size_t(r) * Groups * 32 + 0]  = 0x23u;
                        codes[std::size_t(r) * Groups * 32 + 32] = 0x01u;
                        scales[std::size_t(r) * Groups + 0]      = to_fp16(1025.f);
                    }
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    for (int T : {1, 4, 9}) {
                        std::vector<std::uint16_t> hx(std::size_t(K) * T,
                                                      ninfer::test::f32_to_bf16(0.f));
                        for (int t = 0; t < T; ++t) {
                            hx[std::size_t(t) * K + 0]  = ninfer::test::f32_to_bf16(1.f / 32.f);
                            hx[std::size_t(t) * K + 1]  = ninfer::test::f32_to_bf16(-3.f / 64.f);
                            hx[std::size_t(t) * K + 64] = ninfer::test::f32_to_bf16(1.f / 32.f);
                        }
                        DeviceBuffer dx(env.device(), hx.size() * 2),
                            dout(env.device(), std::size_t(N) * T * 2);
                        dx.copy_from_host(hx.data(), dx.size());
                        Tensor tx(dx.span(), DType::BF16, {K, T}),
                            tout(dout.span(), DType::BF16, {N, T});
                        ops::linear(tx, w, tout, exec);
                        env.synchronize();
                        std::vector<std::uint16_t> got(std::size_t(N) * T);
                        CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(),
                                              cudaMemcpyDeviceToHost));
                        const float g0 = ninfer::test::bf16_to_f32(got[std::size_t(T - 1) * N]);
                        if (!std::isfinite(g0) || std::fabs(g0 - 0.03125f) > 1e-4f) {
                            std::cerr << "volta q4 weight-rounding T=" << T << " got=" << g0 << '\n';
                            ++failures;
                        }
                    }
                    // Unregistered shape, truncated payload, and aliased output rejections.
                    Weight trunc = w;
                    trunc.payload_bytes -= 16;
                    DeviceBuffer dx2(env.device(), K * 2), dout2(env.device(), N * 2);
                    Tensor tx2(dx2.span(), DType::BF16, {K, 1}),
                        tout2(dout2.span(), DType::BF16, {N, 1}),
                        aliased(dx2.span().subspan(0, N * 2), DType::BF16, {N, 1});
                    auto expect_reject = [&](auto&& fn, const char* what) {
                        try {
                            fn();
                            std::cerr << "volta q4 expected rejection: " << what << '\n';
                            ++failures;
                        } catch (const std::invalid_argument&) {}
                    };
                    expect_reject([&] { ops::linear(tx2, trunc, tout2, exec); }, "truncated");
                    expect_reject([&] { ops::linear(tx2, w, aliased, exec); }, "aliased");
                }
                // 4. FP32 group-scale cancellation (x=[128, 2^-9, -128@64, -64@128], sc=[32800,32800,1]).
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0u);
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(1.f));
                    for (int r = 0; r < N; ++r) {
                        codes[std::size_t(r) * Groups * 32 + 0]  = 0x11u; // q0=1, q1=1
                        codes[std::size_t(r) * Groups * 32 + 32] = 0x01u; // g1: q64=1
                        codes[std::size_t(r) * Groups * 32 + 64] = 0x01u; // g2: q128=1
                        scales[std::size_t(r) * Groups + 0]      = to_fp16(32800.f);
                        scales[std::size_t(r) * Groups + 1]      = to_fp16(32800.f);
                    }
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    for (int T : {1, 4}) {
                        std::vector<std::uint16_t> hx(std::size_t(K) * T,
                                                      ninfer::test::f32_to_bf16(0.f));
                        for (int t = 0; t < T; ++t) {
                            hx[std::size_t(t) * K + 0]   = ninfer::test::f32_to_bf16(128.f);
                            hx[std::size_t(t) * K + 1]   = ninfer::test::f32_to_bf16(std::ldexp(1.f, -9));
                            hx[std::size_t(t) * K + 64]  = ninfer::test::f32_to_bf16(-128.f);
                            hx[std::size_t(t) * K + 128] = ninfer::test::f32_to_bf16(-64.f);
                        }
                        DeviceBuffer dx(env.device(), hx.size() * 2),
                            dout(env.device(), std::size_t(N) * T * 2);
                        dx.copy_from_host(hx.data(), dx.size());
                        Tensor tx(dx.span(), DType::BF16, {K, T}),
                            tout(dout.span(), DType::BF16, {N, T});
                        ops::linear(tx, w, tout, exec);
                        env.synchronize();
                        std::vector<std::uint16_t> got(std::size_t(N) * T);
                        CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(),
                                              cudaMemcpyDeviceToHost));
                        const float g0 = ninfer::test::bf16_to_f32(got[std::size_t(T - 1) * N]);
                        if (!std::isfinite(g0) || std::fabs(g0 - 0.0625f) > 1e-4f) {
                            std::cerr << "volta q4 group-scale cancel T=" << T << " got=" << g0 << '\n';
                            ++failures;
                        }
                    }
                }
                // 5. Heterogeneous-row tile suppression guard (row 0 = -8, rows 1..31 = 0.015625
                //    via subnormal BF16 x=[-2^-25, -2^-25] * -8 * 32768).
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0u);
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(32768.f));
                    for (int r = 0; r < N; ++r) {
                        if ((r & 31) == 0) {
                            codes[std::size_t(r) * Groups * 32 + 0] = 0x0fu; // q0=-1
                        } else {
                            codes[std::size_t(r) * Groups * 32 + 0] = 0x80u; // q1=-8
                            codes[std::size_t(r) * Groups * 32 + 1] = 0x08u; // q2=-8
                        }
                    }
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    for (int T : {1, 2, 9}) {
                        std::vector<std::uint16_t> hx(std::size_t(K) * T,
                                                      ninfer::test::f32_to_bf16(0.f));
                        for (int t = 0; t < T; ++t) {
                            hx[std::size_t(t) * K + 0] =
                                ninfer::test::f32_to_bf16(std::ldexp(1.f, -12));
                            hx[std::size_t(t) * K + 1] =
                                ninfer::test::f32_to_bf16(-std::ldexp(1.f, -25));
                            hx[std::size_t(t) * K + 2] =
                                ninfer::test::f32_to_bf16(-std::ldexp(1.f, -25));
                        }
                        DeviceBuffer dx(env.device(), hx.size() * 2),
                            dout(env.device(), std::size_t(N) * T * 2);
                        dx.copy_from_host(hx.data(), dx.size());
                        Tensor tx(dx.span(), DType::BF16, {K, T}),
                            tout(dout.span(), DType::BF16, {N, T});
                        ops::linear(tx, w, tout, exec);
                        env.synchronize();
                        std::vector<std::uint16_t> got(std::size_t(N) * T);
                        CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(),
                                              cudaMemcpyDeviceToHost));
                        const std::size_t base = std::size_t(T - 1) * N;
                        const float g0         = ninfer::test::bf16_to_f32(got[base + 0]);
                        const float g1         = ninfer::test::bf16_to_f32(got[base + 1]);
                        const float g31        = ninfer::test::bf16_to_f32(got[base + 31]);
                        if (!std::isfinite(g0) || std::fabs(g0 + 8.f) > 0.05f ||
                            !std::isfinite(g1) || std::fabs(g1 - 0.015625f) > 1e-3f ||
                            !std::isfinite(g31) || std::fabs(g31 - 0.015625f) > 1e-3f) {
                            std::cerr << "volta q4 hetero-tile T=" << T << " g0=" << g0
                                      << " g1=" << g1 << " g31=" << g31 << '\n';
                            ++failures;
                        }
                    }
                }
                // 6. T=1 GEMV sequential FP32 accumulation bound (63 * 2^-11 = 0.03076171875 next
                //    to row 0 = 8.0 with +/-8192 cancellation).
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0u);
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(1.f));
                    for (int r = 0; r < N; ++r) {
                        if ((r & 31) == 0) {
                            codes[std::size_t(r) * Groups * 32 + 64] = 0x01u; // k=128: q=1 -> 8
                        } else {
                            for (int b = 0; b < 32; ++b)
                                codes[std::size_t(r) * Groups * 32 + b] = 0x88u; // k=0..63: q=-8
                            codes[std::size_t(r) * Groups * 32 + 32] = 0x08u;    // k=64: q=-8
                        }
                    }
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    std::vector<std::uint16_t> hx(K, ninfer::test::f32_to_bf16(0.f));
                    hx[0] = ninfer::test::f32_to_bf16(-1024.f);
                    for (int j = 1; j < 64; ++j)
                        hx[j] = ninfer::test::f32_to_bf16(-std::ldexp(1.f, -14));
                    hx[64]  = ninfer::test::f32_to_bf16(1024.f);
                    hx[128] = ninfer::test::f32_to_bf16(8.f);
                    DeviceBuffer dx(env.device(), K * 2), dout(env.device(), N * 2);
                    dx.copy_from_host(hx.data(), dx.size());
                    Tensor tx(dx.span(), DType::BF16, {K, 1}), tout(dout.span(), DType::BF16, {N, 1});
                    ops::linear(tx, w, tout, exec);
                    env.synchronize();
                    std::vector<std::uint16_t> got(N);
                    CUDA_CHECK(
                        cudaMemcpy(got.data(), dout.data(), dout.size(), cudaMemcpyDeviceToHost));
                    const float g0  = ninfer::test::bf16_to_f32(got[0]);
                    const float g1  = ninfer::test::bf16_to_f32(got[1]);
                    const float g31 = ninfer::test::bf16_to_f32(got[31]);
                    const float exp = 63.f * std::ldexp(1.f, -11);
                    if (!std::isfinite(g0) || std::fabs(g0 - 8.f) > 0.05f ||
                        !std::isfinite(g1) || std::fabs(g1 - exp) > 5e-4f ||
                        !std::isfinite(g31) || std::fabs(g31 - exp) > 5e-4f) {
                        std::cerr << "volta q4 gemv-t1 fma-depth g0=" << g0 << " g1=" << g1
                                  << " g31=" << g31 << " exp=" << exp << '\n';
                        ++failures;
                    }
                }
                // 7. Post-BF16 midpoint rounding budget on T=1 4-accumulator GEMV
                //    (ref = 0.06274795532..., must publish BF16 0.06298828125 not 0.0625).
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0u);
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(1.f));
                    for (int r = 0; r < N; ++r) {
                        const std::size_t rb = std::size_t(r) * Groups * 32;
                        codes[rb + 0]        = 0x08u; // k=0: q=-8
                        codes[rb + 4]        = 0x08u; // k=8: q=-8
                        for (int b = 16; b < 20; ++b) codes[rb + b] = 0x88u; // k=32..39: q=-8
                        codes[rb + 32] = 0x11u; // k=64,65: q=+1
                    }
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    std::vector<std::uint16_t> hx(K, ninfer::test::f32_to_bf16(0.f));
                    hx[0] = ninfer::test::f32_to_bf16(-1.f);
                    hx[8] = ninfer::test::f32_to_bf16(1.f);
                    for (int j = 32; j < 40; ++j)
                        hx[j] = ninfer::test::f32_to_bf16(-std::ldexp(1.f, -24));
                    hx[64] = ninfer::test::f32_to_bf16(std::ldexp(1.f, -4));
                    hx[65] = ninfer::test::f32_to_bf16(std::ldexp(1.f, -12));
                    DeviceBuffer dx(env.device(), K * 2), dout(env.device(), N * 2);
                    dx.copy_from_host(hx.data(), dx.size());
                    Tensor tx(dx.span(), DType::BF16, {K, 1}), tout(dout.span(), DType::BF16, {N, 1});
                    ops::linear(tx, w, tout, exec);
                    env.synchronize();
                    std::vector<std::uint16_t> got(N);
                    CUDA_CHECK(
                        cudaMemcpy(got.data(), dout.data(), dout.size(), cudaMemcpyDeviceToHost));
                    const float g0 = ninfer::test::bf16_to_f32(got[0]);
                    if (!std::isfinite(g0) || std::fabs(g0 - 0.06298828125f) > 1e-6f) {
                        std::cerr << "volta q4 post-bf16 midpoint T=1 got=" << g0 << '\n';
                        ++failures;
                    }
                }
                // 8. Post-BF16 midpoint rounding budget on T=2 HMMA
                //    (x=[1, 2^-8, 2^-25..], q=[1, 1, 7..], ref=1.0049739 -> BF16 1.0078125).
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0x77u);
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(1.f));
                    for (int r = 0; r < N; ++r) codes[std::size_t(r) * Groups * 32 + 0] = 0x11u;
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    constexpr int T = 2;
                    std::vector<std::uint16_t> hx(std::size_t(K) * T,
                                                  ninfer::test::f32_to_bf16(std::ldexp(1.f, -25)));
                    for (int t = 0; t < T; ++t) {
                        hx[std::size_t(t) * K + 0] = ninfer::test::f32_to_bf16(1.f);
                        hx[std::size_t(t) * K + 1] = ninfer::test::f32_to_bf16(std::ldexp(1.f, -8));
                    }
                    DeviceBuffer dx(env.device(), hx.size() * 2),
                        dout(env.device(), std::size_t(N) * T * 2);
                    dx.copy_from_host(hx.data(), dx.size());
                    Tensor tx(dx.span(), DType::BF16, {K, T}), tout(dout.span(), DType::BF16, {N, T});
                    ops::linear(tx, w, tout, exec);
                    env.synchronize();
                    std::vector<std::uint16_t> got(std::size_t(N) * T);
                    CUDA_CHECK(
                        cudaMemcpy(got.data(), dout.data(), dout.size(), cudaMemcpyDeviceToHost));
                    const float g0 = ninfer::test::bf16_to_f32(got[N]);
                    if (!std::isfinite(g0) || std::fabs(g0 - 1.0078125f) > 1e-6f) {
                        std::cerr << "volta q4 post-bf16 midpoint T=2 got=" << g0 << '\n';
                        ++failures;
                    }
                }
                // 9. Cross-group extreme cancellation (k={0,64,128}: 2^80 - 2^80 + 1 and
                //    2^126 - 2^126 + 2^-126) across T={1,4,9}.
                {
                    std::vector<std::uint8_t> codes(std::size_t(N) * Groups * 32, 0u);
                    std::vector<std::uint16_t> scales(std::size_t(N) * Groups, to_fp16(1.f));
                    for (int r = 0; r < N; ++r) {
                        codes[std::size_t(r) * Groups * 32 + 0]  = 0x01u; // k=0: q=1
                        codes[std::size_t(r) * Groups * 32 + 32] = 0x01u; // k=64: q=1
                        codes[std::size_t(r) * Groups * 32 + 64] = 0x01u; // k=128: q=1
                    }
                    DeviceBuffer dw(env.device(), geom.bytes);
                    CUDA_CHECK(
                        cudaMemcpy(dw.data(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dw.data()) + geom.scale_offset,
                                          scales.data(), scales.size() * 2,
                                          cudaMemcpyHostToDevice));
                    const WeightParent p{geom, env.device(),
                                         static_cast<const std::byte*>(dw.data())};
                    const WeightView wv{geom.shape, {{&p, 0, geom.elements}}};
                    Weight w = native_weight(wv);
                    ops::volta_prepack_q4_qpn(w, exec);
                    for (const auto [big_e, small_e] :
                         std::initializer_list<std::pair<int, int>>{{80, 0}, {126, -126}}) {
                        const float big_v   = std::ldexp(1.f, big_e);
                        const float small_v = std::ldexp(1.f, small_e);
                        for (int T : {1, 4, 9}) {
                            std::vector<std::uint16_t> hx(std::size_t(K) * T,
                                                          ninfer::test::f32_to_bf16(0.f));
                            for (int t = 0; t < T; ++t) {
                                hx[std::size_t(t) * K + 0]   = ninfer::test::f32_to_bf16(big_v);
                                hx[std::size_t(t) * K + 64]  = ninfer::test::f32_to_bf16(-big_v);
                                hx[std::size_t(t) * K + 128] = ninfer::test::f32_to_bf16(small_v);
                            }
                            DeviceBuffer dx(env.device(), hx.size() * 2),
                                dout(env.device(), std::size_t(N) * T * 2);
                            dx.copy_from_host(hx.data(), dx.size());
                            Tensor tx(dx.span(), DType::BF16, {K, T}),
                                tout(dout.span(), DType::BF16, {N, T});
                            ops::linear(tx, w, tout, exec);
                            env.synchronize();
                            std::vector<std::uint16_t> got(std::size_t(N) * T);
                            CUDA_CHECK(cudaMemcpy(got.data(), dout.data(), dout.size(),
                                                  cudaMemcpyDeviceToHost));
                            const float g0 = ninfer::test::bf16_to_f32(got[std::size_t(T - 1) * N]);
                            if (!std::isfinite(g0) || std::fabs(g0 - small_v) > 1e-3f * small_v) {
                                std::cerr << "volta q4 cross-group-cancel e=" << big_e << " T=" << T
                                          << " got=" << g0 << " exp=" << small_v << '\n';
                                ++failures;
                            }
                        }
                    }
                }
                return failures;
            });
    }
#endif
#if NINFER_TARGET_RTX5090 || NINFER_TARGET_SPARK
    const std::array proposal{a16(1),   a16(2),    a16(3),    a16(4),     a16(5),   a16(7),
                              a16(8),   a16(9),    a16(16),   a16(17),    a16(32),  a16(33),
                              a16(48),  a16(49),   a16(64),   a16(65),    a16(96),  a16(97),
                              a16(128), a16(129),  a16(161),  graph(192), a16(256), a16(257),
                              a16(512), a16(1024), a16(2048), a16(4096),  graph(17)};
    add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, make_q4_g64_fp16_weight,
              {248320, 2048, 149U, Comparison::Sampled, false, proposal});
    const std::array padded_proposal{a16(1), a16(3), graph(4), a16(8), a16(24), a16(48)};
    add_shape(
        suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, padded_head,
        {248320, 2048, 151U, Comparison::Sampled, true, padded_proposal, ActivationPattern::KTail});
    add_workspace_cases(suite, QType::Q4_G64_FP16, 248320, 2048);
#endif
#if NINFER_TARGET_SPARK
    const std::array head_calls{
        convenience(1), graph(2),    a16(3),     graph(4),    graph(5),    a16(8),      a16(9),
        a16(15),        graph(16),   graph(17),  a16(31),     graph(32),   graph(33),   a16(47),
        graph(48),      graph(49),   a16(63),    graph(64),   graph(65),   a16(95),     graph(96),
        graph(97),      a16(127),    graph(128), graph(129),  a16(191),    graph(192),  graph(193),
        a16(255),       a16(256),    a16(257),   a16(511),    graph(512),  a16(513),    a16(640),
        graph(641),     graph(769),  a16(1023),  graph(1024), a16(1025),   graph(1089), graph(1152),
        a16(2047),      graph(2048), a16(2049),  a16(3071),   graph(3072), graph(3073), a16(4095),
        graph(4096),    a16(4097)};
    add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, make_q4_g64_fp16_weight,
              {77440, 4096, 1031U, Comparison::Sampled, true, head_calls});
    const std::array head_full{a16(1), a16(2), a16(3), a16(4), a16(8), a16(16), graph(769)};
    add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks, make_q4_g64_fp16_weight,
              {77440, 4096, 1033U, Comparison::Full, true, head_full});
    const std::array head_stress{a16(1),    a16(2),    a16(3),    a16(4),     a16(8),
                                 graph(33), graph(65), graph(97), graph(129), a16(193)};
    for (auto pattern : {ActivationPattern::KTail, ActivationPattern::Cancellation}) {
        add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, make_q4_g64_fp16_weight,
                  {77440, 4096, 1039U, Comparison::Sampled, true, head_stress, pattern});
    }
    add_workspace_cases(suite, QType::Q4_G64_FP16, 77440, 4096);
#endif

    const std::array vocabulary_calls{
        convenience(1), graph(4), a16(8),     graph(9), a16(16),  a16(17),   a16(32),   a16(33),
        a16(64),        a16(65),  graph(128), a16(129), a16(512), a16(1024), a16(2048), a16(4096)};
    for (const int n : {124160, 248320}) {
        add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks, make_q4_g64_fp16_weight,
                  {n, 2560, 211U, Comparison::Sampled, false, vocabulary_calls});
        add_workspace_cases(suite, QType::Q4_G64_FP16, n, 2560);
    }
#if NINFER_TARGET_RTX5090
    const std::array head5120_calls{
        convenience(1), graph(4), a16(8),  a16(16), a16(32),  graph(33),  a16(64),  graph(65),
        a16(80),        a16(81),  a16(96), a16(97), a16(112), graph(128), a16(129), a16(512)};
    add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, make_q4_g64_fp16_weight,
              {248320, 5120, 217U, Comparison::Sampled, true, head5120_calls});
    const std::array head5120_tail{a16(1), graph(17)};
    add_shape(
        suite, QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks, make_q4_g64_fp16_weight,
        {248320, 5120, 219U, Comparison::Sampled, true, head5120_tail, ActivationPattern::KTail});
    const std::array padded_head_calls{a16(1), graph(4), a16(8)};
    add_shape(suite, QType::Q4_G64_FP16, ActivationRecipe::Hashed, padded_head,
              {248320, 5120, 223U, Comparison::Sampled, true, padded_head_calls});
    add_workspace_cases(suite, QType::Q4_G64_FP16, 248320, 5120);
#endif

    const std::array kN1024K5120{
        convenience(1), graph(2), a16(3),  graph(4),  a16(5),    a16(7),    graph(8), a16(9),
        a16(12),        a16(15),  a16(16), a16(17),   a16(24),   graph(25), a16(31),  a16(32),
        a16(33),        a16(48),  a16(55), graph(56), graph(57), a16(58),   a16(63),  a16(64),
        a16(65),        a16(79),  a16(80), graph(81), a16(96),   a16(97),   a16(127), graph(128),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {1024, 5120, 101U, Comparison::Full, true, kN1024K5120});

    const std::array kN1024K5120Bulk{
        a16(129),   a16(256),    a16(319),    graph(320),  graph(321), a16(322),    a16(511),
        graph(512), a16(513),    a16(1023),   graph(1024), a16(1025),  a16(575),    graph(576),
        a16(577),   a16(767),    graph(768),  a16(769),    a16(1279),  graph(1280), a16(1281),
        a16(1343),  graph(1344), graph(1345), a16(1346),   a16(2048),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight,
              {1024, 5120, 101U, Comparison::Sampled, false, kN1024K5120Bulk});

    // Full-output oracle covers every mechanism this geometry selects, the capacity tails, and the
    // column-tile boundaries the selector switches on.
    const std::array kN4096K5120Full{
        a16(1),    graph(4),  graph(8),  graph(13), graph(16), graph(17), graph(24),
        graph(25), graph(32), graph(33), graph(48), graph(64), graph(65), graph(128),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {4096, 5120, 103U, Comparison::Full, true, kN4096K5120Full});

    const std::array kN4096K5120{
        a16(2),   a16(3),     a16(5),   a16(6),     a16(7),   a16(9),     a16(12),
        a16(15),  a16(20),    a16(23),  a16(28),    a16(31),  a16(40),    a16(56),
        a16(63),  a16(72),    a16(96),  graph(97),  a16(112), graph(192), a16(289),
        a16(320), graph(321), a16(511), graph(512), a16(513), a16(1023),  graph(1024),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {4096, 5120, 103U, Comparison::Sampled, false, kN4096K5120});

    // Full-output oracle covers each new mechanism and a masked capacity/column tile.
    const std::array kN6144K5120Full{
        a16(1), graph(4), graph(8), graph(13), graph(24), graph(25), graph(64), graph(97),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {6144, 5120, 107U, Comparison::Full, true, kN6144K5120Full});

    const std::array kN6144K5120{
        a16(2),     a16(3),     a16(7),    a16(9),      a16(15),    a16(16),  a16(17),  a16(23),
        a16(26),    a16(31),    a16(32),   a16(33),     a16(63),    a16(65),  a16(95),  a16(96),
        a16(98),    a16(127),   a16(128),  a16(129),    a16(191),   a16(192), a16(193), a16(383),
        a16(384),   graph(385), a16(386),  a16(511),    graph(512), a16(513), a16(639), a16(640),
        graph(641), a16(642),   a16(1023), graph(1024), a16(1025),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {6144, 5120, 107U, Comparison::Sampled, false, kN6144K5120});

    const std::array kN5120K6144Full{
        convenience(1), graph(3),  graph(4),  graph(7),  graph(8),
        graph(13),      graph(16), graph(23), graph(24), graph(31),
        graph(32),      graph(33), graph(64), graph(97), graph(128),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {5120, 6144, 149U, Comparison::Full, true, kN5120K6144Full});

    const std::array kN5120K6144{
        a16(2),    a16(5),      a16(9),     a16(15),   a16(17),  a16(25),    a16(34),
        a16(63),   a16(65),     a16(95),    a16(96),   a16(98),  a16(127),   a16(129),
        a16(191),  graph(192),  graph(193), a16(194),  a16(511), graph(512), a16(513),
        a16(1023), graph(1024), a16(1025),  a16(2048),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {5120, 6144, 149U, Comparison::Sampled, false, kN5120K6144});

    // Full-output oracle covers every mechanism this geometry selects and both sides of every
    // switch boundary in the token extent.
    const std::array kN7168K5120Full{
        a16(1),    graph(4),  graph(8),  graph(9),  graph(16),  graph(17),  graph(24),  graph(25),
        graph(64), graph(65), graph(96), graph(97), graph(112), graph(113), graph(128),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {7168, 5120, 109U, Comparison::Full, true, kN7168K5120Full});

    const std::array kN7168K5120{
        a16(2),   a16(3),     a16(5),     a16(6),     a16(7),      a16(10),   a16(12),    a16(15),
        a16(18),  a16(20),    a16(23),    a16(26),    a16(32),     a16(33),   a16(48),    a16(56),
        a16(72),  a16(80),    a16(129),   graph(192), a16(193),    a16(288),  graph(289), a16(320),
        a16(321), a16(384),   graph(385), a16(448),   a16(449),    a16(511),  graph(512), a16(513),
        a16(576), graph(577), a16(640),   a16(832),   graph(1024), a16(1025), a16(2048),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {7168, 5120, 109U, Comparison::Sampled, false, kN7168K5120});

    // Full-output oracle covers every arithmetic mechanism this geometry selects, the capacity
    // tails, the non-full column tiles and both sides of every switch boundary up to the widest
    // routes. Above T = 128 the same mechanisms are re-used across column tiles, so the sampled
    // set carries those extents.
    const std::array kN34816K5120Full{
        a16(1),    a16(2),    graph(4), a16(5),  a16(8),    graph(9), a16(16), graph(17),
        a16(24),   graph(25), a16(32),  a16(33), graph(48), a16(49),  a16(56), graph(57),
        graph(64), a16(65),   a16(80),  a16(96), a16(120),  a16(128),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight,
              {34816, 5120, 113U, Comparison::Full, true, kN34816K5120Full});

    const std::array kN34816K5120{
        a16(3),      a16(6),     a16(7),    a16(12),    a16(15),  a16(18),    a16(22),
        a16(23),     a16(26),    a16(31),   a16(34),    a16(40),  a16(47),    a16(52),
        a16(55),     a16(60),    a16(63),   a16(72),    a16(79),  a16(81),    a16(88),
        a16(95),     graph(97),  a16(104),  a16(112),   a16(113), a16(119),   graph(121),
        a16(127),    graph(129), a16(130),  a16(161),   a16(191), graph(192), a16(193),
        a16(200),    a16(224),   a16(225),  a16(239),   a16(240), a16(241),   a16(248),
        a16(255),    a16(256),   a16(257),  a16(272),   a16(287), graph(288), a16(289),
        a16(320),    a16(384),   a16(511),  graph(512), a16(513), a16(640),   a16(1023),
        graph(1024), a16(1025),  a16(2048),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight,
              {34816, 5120, 113U, Comparison::Sampled, false, kN34816K5120});

    const std::array kN131072K5120{
        a16(1),   a16(2),    a16(3),   a16(4),     a16(5),    a16(6),  a16(7),
        a16(8),   a16(9),    graph(3), graph(7),   graph(16), a16(17), graph(32),
        a16(33),  graph(64), a16(65),  a16(80),    a16(81),   a16(96), a16(97),
        a16(112), a16(113),  a16(128), graph(512), a16(1024),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight,
              {131072, 5120, 127U, Comparison::Sampled, false, kN131072K5120});

    const std::array kN131072K2048{
        a16(1),   a16(2),    a16(3),    a16(4),    a16(5),    a16(7),    a16(8),     a16(9),
        a16(12),  a16(15),   a16(16),   a16(17),   a16(19),   a16(20),   a16(21),    a16(32),
        a16(33),  a16(48),   a16(49),   a16(56),   a16(57),   a16(63),   a16(64),    a16(65),
        a16(72),  a16(73),   a16(80),   a16(81),   a16(96),   a16(97),   a16(103),   a16(104),
        a16(105), a16(111),  a16(112),  a16(113),  a16(119),  a16(120),  a16(121),   a16(128),
        graph(1), graph(3),  graph(13), graph(19), graph(32), graph(64), graph(112), graph(120),
        a16(512), a16(1024),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight,
              {131072, 2048, 131U, Comparison::Sampled, false, kN131072K2048});

    const std::array kN3456K1152{
        a16(4),    a16(20),    a16(36),   a16(40),     a16(44),  a16(128), graph(16),
        graph(32), graph(64),  a16(68),   graph(96),   a16(100), a16(132), graph(192),
        a16(196),  graph(256), a16(260),  a16(320),    a16(324), a16(328), graph(384),
        a16(388),  a16(512),   a16(1024), a16(131072),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {3456, 1152, 137U, Comparison::Sampled, false, kN3456K1152});

    const std::array kN4304K1152{
        a16(4),   a16(8),   a16(12),    a16(16),   a16(20),    a16(24),   a16(28),
        a16(32),  a16(128), graph(16),  graph(32), graph(64),  a16(68),   graph(96),
        a16(100), a16(132), graph(192), a16(196),  graph(256), a16(260),  a16(320),
        a16(324), a16(328), graph(384), a16(388),  a16(512),   a16(1024), a16(131072),
    };
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {4304, 1152, 139U, Comparison::Sampled, false, kN4304K1152});

    const std::array kVisionFull{graph(16), graph(36), graph(68), graph(132), graph(388)};
    add_shape(suite, ninfer::QType::Q4_G64_FP16, ActivationRecipe::TokenBlocks,
              make_q4_g64_fp16_weight, {4304, 1152, 139U, Comparison::Full, true, kVisionFull});
}

} // namespace

void ninfer::test::linear::add_q4_cases(Suite& suite) { q4_a16_conformance(suite); }
