#pragma once

#include "ninfer/ops/qsa.h"

namespace ninfer::ops::detail::qsa {

void launch_prepare_i4(const QsaProjectionView& projected, const QsaPrepareParameters& parameters,
                       const QsaBatchView& batch, const Tensor& rope_positions,
                       const ConstQsaTailStateView& before, QsaCacheView cache,
                       QsaRawRecordWriteView records, Tensor& query, Tensor& index_query,
                       CudaExecutionView execution, const QsaTailStateView* after = nullptr,
                       const Tensor& live_rows = {});

void launch_prepare_kv_i4(const QsaKvProjectionView& projected,
                          const QsaKvPrepareParameters& parameters, const QsaBatchView& batch,
                          const Tensor& rope_positions, const ConstQsaTailStateView& before,
                          QsaCacheView cache, QsaRawRecordWriteView records,
                          CudaExecutionView execution, const QsaTailStateView* after = nullptr,
                          const Tensor& live_rows = {});

void launch_prepare_update_i4(const QsaProjectionView& p, const QsaPrepareParameters& params,
                              const QsaRaggedBatchView& batch, const Tensor& rope,
                              const ConstQsaTailStateView& before, QsaCacheView cache,
                              QsaTailStateView after, Tensor& query, Tensor& index_query,
                              CudaExecutionView execution);

void launch_prepare_kv_update_i4(const QsaKvProjectionView& p, const QsaKvPrepareParameters& params,
                                 const QsaRaggedBatchView& batch, const Tensor& rope,
                                 const ConstQsaTailStateView& before, QsaCacheView cache,
                                 QsaTailStateView after, CudaExecutionView execution);

} // namespace ninfer::ops::detail::qsa
