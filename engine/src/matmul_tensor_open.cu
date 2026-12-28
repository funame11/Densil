// 行列積: Tensor Core を使う。RAM 用に開いた並び。
#include "matmul_tensor.cuh"

namespace densil {

bool matmul_tensor_open(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out) {
  switch (original(m.enc)) {
    TENSOR_OPEN(Enc::Q2K);
    TENSOR_OPEN(Enc::Q3K);
    TENSOR_OPEN(Enc::Q5K);
    TENSOR_OPEN(Enc::Q6K);
    TENSOR_OPEN(Enc::Iq1S);
    TENSOR_OPEN(Enc::Iq1M);
    TENSOR_OPEN(Enc::Iq2Xxs);
    TENSOR_OPEN(Enc::Iq2Xs);
    TENSOR_OPEN(Enc::Iq2S);
    TENSOR_OPEN(Enc::Iq3Xxs);
    TENSOR_OPEN(Enc::Iq3S);
    TENSOR_OPEN(Enc::Iq4Xs);
    default: return false;
  }
}

}  // namespace densil
