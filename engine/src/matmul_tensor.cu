// 行列積: Tensor Core を使う。係数が群に 1 つの形式だけ。
#include "matmul_tensor.cuh"

namespace densil {

int tensor_blocks(int rows, int count) { return (rows + TR - 1) / TR * ((count + TN - 1) / TN); }
bool matmul_tensor(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out) {
  if (opened(m.enc)) return matmul_tensor_open(s, m, x, t, out);
  switch (m.enc) {
    TENSOR(Enc::Int4);
    TENSOR(Enc::Q4K);
    TENSOR(Enc::Q2K);
    TENSOR(Enc::Q3K);
    TENSOR(Enc::Q5K);
    TENSOR(Enc::Iq2Xxs);
    TENSOR(Enc::Iq2Xs);
    TENSOR(Enc::Iq2S);
    TENSOR(Enc::Iq3Xxs);
    TENSOR(Enc::Iq3S);
    TENSOR(Enc::Iq4Xs);
    default: return false;
  }
}

}  // namespace densil
