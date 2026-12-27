// 行列積: 係数を 16〜64 要素ごとに持つ、短いブロックの形式。
#include "matmul.cuh"

namespace densil {

bool matmul_block(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out) {
  switch (m.enc) {
    LAUNCH(Enc::Q80, 32, (k_matmul_ggml<n(), Enc::Q80>));
    LAUNCH(Enc::Q20, 32, (k_matmul_ggml<n(), Enc::Q20>));
    LAUNCH(Enc::Q40, 32, (k_matmul_ggml<n(), Enc::Q40>));
    LAUNCH(Enc::Q41, 32, (k_matmul_ggml<n(), Enc::Q41>));
    LAUNCH(Enc::Q50, 32, (k_matmul_ggml<n(), Enc::Q50>));
    LAUNCH(Enc::Q51, 32, (k_matmul_ggml<n(), Enc::Q51>));
    LAUNCH(Enc::Mxfp4, 32, (k_matmul_ggml<n(), Enc::Mxfp4>));
    LAUNCH(Enc::Nvfp4, 16, (k_matmul_ggml<n(), Enc::Nvfp4>));
    default: return false;
  }
}

}  // namespace densil
