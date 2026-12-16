target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/tail_extract.cu"
  "${CMAKE_CURRENT_LIST_DIR}/prepare/prepare.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prepare/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/indexer/indexer.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/indexer/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/sparse_gqa.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/launch.cu"
)
if(NOT NINFER_TARGET STREQUAL "v100")
  target_sources(ninfer_ops_non_rdc PRIVATE "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/block_union.cu")
endif()

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/indexer/${NINFER_TARGET}/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/${NINFER_TARGET}/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/${NINFER_TARGET}/launch.cu"
)

if(NINFER_TARGET STREQUAL "dgx_spark")
  target_sources(ninfer_ops_non_rdc PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/indexer/dgx_spark/launch.cu"
    "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/dgx_spark/grouped.cu"
    "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/dgx_spark/split_d.cu")
elseif(NINFER_TARGET STREQUAL "rtx5090")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/indexer/rtx5090/launch.cu")
  target_sources(ninfer_ops_non_rdc PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/rtx5090/split_d.cu")
elseif(NINFER_TARGET STREQUAL "v100")
  target_sources(ninfer_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/indexer/v100/launch.cu"
    "${CMAKE_CURRENT_LIST_DIR}/prepare/v100/launch_i4.cu")
  target_sources(ninfer_ops_non_rdc PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/v100/volta_hmma_q16.cu"
    "${CMAKE_CURRENT_LIST_DIR}/sparse_gqa/v100/volta_hmma_q16_i4.cu")
endif()
