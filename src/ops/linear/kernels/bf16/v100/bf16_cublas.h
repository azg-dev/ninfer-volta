#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace ninfer::ops::detail::v100_bf16_cublas {

bool launch_v100_bf16_cublas_f32(const __nv_bfloat16* x, const __nv_bfloat16* w, float* out,
                                 int rows, int tokens, int k, int out_ld, void* scratch,
                                 std::size_t scratch_bytes, int max_slice, cudaStream_t stream);

} // namespace ninfer::ops::detail::v100_bf16_cublas
