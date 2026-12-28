#pragma once
#include "common.hpp"

typedef struct CUstream_st* cudaStream_t;

namespace densil {

// 計算するトークンの範囲。x は [群][stride][256] のうち first から count 個、結果は [行][out]。
struct Span {
  int first, count, stride, out;
};
// 行列積を投入して、すぐ戻る。計算できない形式なら false。投入の失敗は、呼び出し側が cudaGetLastError で調べる。
bool matmul(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out);
bool matmul_iq(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out);  // IQ 系だけ
bool matmul_block(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out);  // 短いブロックの形式だけ
bool matmul_open(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out);  // RAM 用に開いた並びだけ
// Tensor Core を使う(RTX 30 シリーズ以降)。結果は matmul と同じ。計算できない形式なら false
bool matmul_tensor(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out);
// matmul_tensor が使うブロックの数
int tensor_blocks(int rows, int count);
bool matmul_tensor_open(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out);

}  // namespace densil
