#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void launch_q4_volta_qpn_projection(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream);

} // namespace ninfer::ops::detail
