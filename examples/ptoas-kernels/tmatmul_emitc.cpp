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

extern "C" __global__ AICORE void RunTMATMULSplitK(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, bool v5) {
  using T = float;
  const int64_t v6 = 8192;
  const int64_t v7 = 4096;
  const int64_t v8 = 0;
  // pto: %c0
  const int64_t v9 = 0;
  const int64_t v10 = 1;
  const int64_t v11 = 32;
  // pto: %c256
  const int64_t v12 = 256;
  // pto: %c8
  const int64_t v13 = 8;
  // pto: %0
  const int64_t v14 = 1;
  // pto: %0
  const int64_t v15 = 1;
  // pto: %0
  const int64_t v16 = 1;
  // pto: %0
  int64_t v17 = v11 * v12;
  // pto: %0
  int64_t v18 = v16 * v17;
  // pto: %0
  pto::Shape<1, 1, 1, -1, -1> v19 = pto::Shape<1, 1, 1, -1, -1>(v14, v15, v16, v11, v12);
  // pto: %0
  pto::Stride<-1, -1, -1, -1, -1> v20 = pto::Stride<-1, -1, -1, -1, -1>(v15 * v18, v18, v17, v12, v10);
  // pto: %0
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v21 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v19, v20);
  // pto: %1
  const int64_t v22 = 1;
  // pto: %1
  const int64_t v23 = 1;
  // pto: %1
  const int64_t v24 = 1;
  // pto: %1
  int64_t v25 = v12 * v11;
  // pto: %1
  int64_t v26 = v24 * v25;
  // pto: %1
  pto::Shape<1, 1, 1, -1, -1> v27 = pto::Shape<1, 1, 1, -1, -1>(v22, v23, v24, v12, v11);
  // pto: %1
  pto::Stride<-1, -1, -1, -1, -1> v28 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v26, v26, v25, v11, v10);
  // pto: %1
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v29 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v27, v28);
  // pto: %2
  const int64_t v30 = 1;
  // pto: %2
  const int64_t v31 = 1;
  // pto: %2
  const int64_t v32 = 1;
  // pto: %2
  int64_t v33 = v11 * v11;
  // pto: %2
  int64_t v34 = v32 * v33;
  // pto: %2
  pto::Shape<1, 1, 1, -1, -1> v35 = pto::Shape<1, 1, 1, -1, -1>(v30, v31, v32, v11, v11);
  // pto: %2
  pto::Stride<-1, -1, -1, -1, -1> v36 = pto::Stride<-1, -1, -1, -1, -1>(v31 * v34, v34, v33, v11, v10);
  // pto: %2
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v37 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v35, v36);
  // pto: %3
  const int64_t v38 = 1;
  // pto: %3
  const int64_t v39 = 1;
  // pto: %3
  const int64_t v40 = 1;
  // pto: %3
  int64_t v41 = v10 * v11;
  // pto: %3
  int64_t v42 = v40 * v41;
  // pto: %3
  pto::Shape<1, 1, 1, -1, -1> v43 = pto::Shape<1, 1, 1, -1, -1>(v38, v39, v40, v10, v11);
  // pto: %3
  pto::Stride<-1, -1, -1, -1, -1> v44 = pto::Stride<-1, -1, -1, -1, -1>(v39 * v42, v42, v41, v11, v10);
  // pto: %3
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v45 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v43, v44);
  // pto: %4
  Tile<TileType::Mat, float, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v46;
  // pto: %4
  uint64_t v47 = (uint64_t) v8;
  TASSIGN(v46, v47);
  // pto: %5
  Tile<TileType::Mat, float, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v48;
  // pto: %5
  uint64_t v49 = (uint64_t) v7;
  TASSIGN(v48, v49);
  // pto: %6
  Tile<TileType::Mat, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v50;
  // pto: %6
  uint64_t v51 = (uint64_t) v6;
  TASSIGN(v50, v51);
  // pto: %7
  Tile<TileType::Left, float, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v52;
  // pto: %7
  uint64_t v53 = (uint64_t) v8;
  TASSIGN(v52, v53);
  // pto: %8
  Tile<TileType::Right, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v54;
  // pto: %8
  uint64_t v55 = (uint64_t) v8;
  TASSIGN(v54, v55);
  // pto: %9
  Tile<TileType::Acc, float, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v56;
  // pto: %9
  uint64_t v57 = (uint64_t) v8;
  TASSIGN(v56, v57);
  // pto: %10
  Tile<TileType::Bias, float, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v58;
  // pto: %10
  uint64_t v59 = (uint64_t) v8;
  TASSIGN(v58, v59);
  for (int64_t v60 = v9; v60 < v13; v60 += v10) {
    // pto: %12
    ;
    int64_t v61 = (int64_t) ((uint64_t) v60 * (uint64_t) v11);
    // pto: %13
    ;
    __gm__ float* v62 = PTOAS__GLOBAL_TENSOR_DATA(v21);
    // pto: %13
    ;
    const int64_t v63 = 0;
    // pto: %13
    ;
    pto::Shape<1, 1, 1, 32, 32> v64 = pto::Shape<1, 1, 1, 32, 32>();
    // pto: %13
    ;
    pto::Stride<8192, 8192, 8192, 256, 1> v65 = pto::Stride<8192, 8192, 8192, 256, 1>();
    // pto: %13
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<8192, 8192, 8192, 256, 1>, pto::Layout::ND> v66 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<8192, 8192, 8192, 256, 1>, pto::Layout::ND>(v62 + (v63 + v61), v64, v65);
    // pto: %14
    ;
    __gm__ float* v67 = PTOAS__GLOBAL_TENSOR_DATA(v29);
    // pto: %14
    ;
    const int64_t v68 = 0;
    // pto: %14
    ;
    const int64_t v69 = 32;
    // pto: %14
    ;
    pto::Shape<1, 1, 1, 32, 32> v70 = pto::Shape<1, 1, 1, 32, 32>();
    // pto: %14
    ;
    pto::Stride<1024, 1024, 1024, 32, 1> v71 = pto::Stride<1024, 1024, 1024, 32, 1>();
    // pto: %14
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND> v72 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND>(v67 + (v68 + v61 * v69), v70, v71);
    // pto: %15
    ;
    __gm__ float* v73 = PTOAS__GLOBAL_TENSOR_DATA(v45);
    // pto: %15
    ;
    pto::Shape<1, 1, 1, 1, 32> v74 = pto::Shape<1, 1, 1, 1, 32>();
    // pto: %15
    ;
    pto::Stride<32, 32, 32, 32, 1> v75 = pto::Stride<32, 32, 32, 32, 1>();
    // pto: %15
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v76 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v73, v74, v75);
    TLOAD(v46, v66);
    TLOAD(v48, v72);
    if (v5) {
      TLOAD(v50, v76);
    };
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TMOV(v52, v46);
    TMOV(v54, v48);
    if (v5) {
      TMOV(v58, v50);
    };
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    // pto: %16
    ;
    if (v60 == v9) {
      if (v5) {
        TMATMUL_BIAS(v56, v52, v54, v58);
      } else {
        TMATMUL(v56, v52, v54);
      };
    } else {
      TMATMUL_ACC(v56, v56, v52, v54);
    };
    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID0);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  // pto: %11
  __gm__ float* v77 = PTOAS__GLOBAL_TENSOR_DATA(v37);
  // pto: %11
  pto::Shape<1, 1, 1, 32, 32> v78 = pto::Shape<1, 1, 1, 32, 32>();
  // pto: %11
  pto::Stride<1024, 1024, 1024, 32, 1> v79 = pto::Stride<1024, 1024, 1024, 32, 1>();
  // pto: %11
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND> v80 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 32>, pto::Stride<1024, 1024, 1024, 32, 1>, pto::Layout::ND>(v77, v78, v79);
  TSTORE(v80, v56);
  return;
}