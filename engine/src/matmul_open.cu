// 行列積: RAM 用に開いた並び。入力をまとめて読むときに、RAM 側の層の重みをこの並びのまま送って計算する。
// トークンが多いときだけに使うので、端数も同じ大きさの組で計算する。
#include "matmul.cuh"

namespace densil {

bool matmul_open(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out) {
#define OPEN(e, most)                                                                                                                                                     \
  case e:                                                                                                                                                                 \
    k_matmul_ggml<most, ram_form(e)><<<(m.rows + MB - 1) / MB * ((t.count + most - 1) / most), MB, 0, s>>>(                                                                \
        m.codes, m.aux, m.mul, m.rows, m.groups(), t.stride, t.first, (t.count + most - 1) / most, t.count, x.q, x.sub, x.scale, m.factor, out, t.out);                   \
    return true
  switch (original(m.enc)) {
    OPEN(Enc::Q2K, 32);
    OPEN(Enc::Q3K, 32);
    OPEN(Enc::Q5K, 32);
    OPEN(Enc::Q6K, 32);
    OPEN(Enc::Q80, 32);
    OPEN(Enc::Q20, 32);
    OPEN(Enc::Q40, 32);
    OPEN(Enc::Q41, 32);
    OPEN(Enc::Q50, 32);
    OPEN(Enc::Q51, 32);
    OPEN(Enc::Mxfp4, 32);
    OPEN(Enc::Nvfp4, 16);
    OPEN(Enc::Iq1S, 32);
    OPEN(Enc::Iq1M, 32);
    OPEN(Enc::Iq2Xxs, 32);
    OPEN(Enc::Iq2Xs, 32);
    OPEN(Enc::Iq2S, 32);
    OPEN(Enc::Iq3Xxs, 32);
    OPEN(Enc::Iq3S, 32);
    OPEN(Enc::Iq4Xs, 32);
    OPEN(Enc::Iq4Nl, 32);
    default: return false;
  }
}

}  // namespace densil
