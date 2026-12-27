// 行列積: ggml の IQ 系。形の表を引いて値に直す。
#include "matmul.cuh"

namespace densil {

bool matmul_iq(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out) {
  switch (m.enc) {
    LAUNCH(Enc::Iq1S, 32, (k_matmul_ggml<n(), Enc::Iq1S>));
    LAUNCH(Enc::Iq1M, 32, (k_matmul_ggml<n(), Enc::Iq1M>));
    LAUNCH(Enc::Iq2Xxs, 32, (k_matmul_ggml<n(), Enc::Iq2Xxs>));
    LAUNCH(Enc::Iq2Xs, 32, (k_matmul_ggml<n(), Enc::Iq2Xs>));
    LAUNCH(Enc::Iq2S, 32, (k_matmul_ggml<n(), Enc::Iq2S>));
    LAUNCH(Enc::Iq3Xxs, 32, (k_matmul_ggml<n(), Enc::Iq3Xxs>));
    LAUNCH(Enc::Iq3S, 32, (k_matmul_ggml<n(), Enc::Iq3S>));
    LAUNCH(Enc::Iq4Xs, 32, (k_matmul_ggml<n(), Enc::Iq4Xs>));
    LAUNCH(Enc::Iq4Nl, 32, (k_matmul_ggml<n(), Enc::Iq4Nl>));
    default: return false;
  }
}

}  // namespace densil
