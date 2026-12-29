#include "pto/pto-inst.hpp"
using namespace pto;

template <typename Tensor>
static AICORE inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static AICORE inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static AICORE inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

extern "C" __global__ AICORE void TADD_f32_32x32(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v4 = 8192;
  const int64_t v5 = 4096;
  const int64_t v6 = 0;
  // pto: %1
  const int64_t v7 = 1;
  const int64_t v8 = 32;
  // pto: %4
  const int64_t v9 = 1024;
  // pto: %5
  pto::Shape<1, 1, 1, 32, 32> v10 = pto::Shape<1, 1, 1, 32, 32>(v7, v7, v7, v8, v8);
  // pto: %5
  pto::Stride<-1, -1, -1, -1, -1> v11 = pto::Stride<-1, -1, -1, -1, -1>(v9, v9, v9, v8, v7);
  // pto: %5
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v12 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v10, v11);
  // pto: %6
  pto::Shape<1, 1, 1, 32, 32> v13 = pto::Shape<1, 1, 1, 32, 32>(v7, v7, v7, v8, v8);
  // pto: %6
  pto::Stride<-1, -1, -1, -1, -1> v14 = pto::Stride<-1, -1, -1, -1, -1>(v9, v9, v9, v8, v7);
  // pto: %6
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v15 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v13, v14);
  // pto: %7
  pto::Shape<1, 1, 1, 32, 32> v16 = pto::Shape<1, 1, 1, 32, 32>(v7, v7, v7, v8, v8);
  // pto: %7
  pto::Stride<-1, -1, -1, -1, -1> v17 = pto::Stride<-1, -1, -1, -1, -1>(v9, v9, v9, v8, v7);
  // pto: %7
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v18 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v16, v17);
  // pto: %8
  __gm__ float* v19 = PTOAS__GLOBAL_TENSOR_DATA(v12);
  // pto: %8
  pto::Shape<1, 1, 1, 32, 32> v20 = pto::Shape<1, 1, 1, 32, 32>();
  // pto: %8
  pto::Stride<1024, 1024, 1024, 32, 1> v21 = pto::Stride<1024, 1024, 1024, 32, 1>();
  // pto: %8
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND> v22 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND>(v19, v20, v21);
  // pto: %9
  __gm__ float* v23 = PTOAS__GLOBAL_TENSOR_DATA(v15);
  // pto: %9
  pto::Shape<1, 1, 1, 32, 32> v24 = pto::Shape<1, 1, 1, 32, 32>();
  // pto: %9
  pto::Stride<1024, 1024, 1024, 32, 1> v25 = pto::Stride<1024, 1024, 1024, 32, 1>();
  // pto: %9
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND> v26 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND>(v23, v24, v25);
  // pto: %10
  __gm__ float* v27 = PTOAS__GLOBAL_TENSOR_DATA(v18);
  // pto: %10
  pto::Shape<1, 1, 1, 32, 32> v28 = pto::Shape<1, 1, 1, 32, 32>();
  // pto: %10
  pto::Stride<1024, 1024, 1024, 32, 1> v29 = pto::Stride<1024, 1024, 1024, 32, 1>();
  // pto: %10
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND> v30 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND>(v27, v28, v29);
  // pto: %11
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v31;
  // pto: %11
  uint64_t v32 = (uint64_t) v6;
  TASSIGN(v31, v32);
  // pto: %12
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v33;
  // pto: %12
  uint64_t v34 = (uint64_t) v5;
  TASSIGN(v33, v34);
  // pto: %13
  Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v35;
  // pto: %13
  uint64_t v36 = (uint64_t) v4;
  TASSIGN(v35, v36);
  TLOAD(v31, v22);
  TLOAD(v33, v26);
  TADD(v35, v31, v33);
  TSTORE(v30, v35);
  #endif // __DAV_VEC__

  return;
}