#pragma once
#include "common.hpp"

#include <new>
#include <vector>

namespace densil {

// AVX2、FMA、F16C を使えるか。使えなければ計算できない。
bool cpu_supported();
bool cpu_has_vnni();

// 活性値を、CPU のカーネルが使う順に並べ替えたもの。1 つの行列に 1 度だけ作り、全スレッドで使い回す。
class Lanes {
 public:
  // e の行列に使う準備をする。並べ替えが要らなければ false。要れば、すべての群を fill する
  bool reset(Enc e, int groups, int T, bool vnni);
  void fill(const Act& x, int g0, int g1);
  bool fits(Enc e) const;  // e の行列にも、そのまま使えるか
  const int8_t* q() const { return q_.data(); }
  const int* low() const { return low_.data(); }

 private:
  // 32 バイトずつ読むので、キャッシュの行をまたがない位置に置く
  template <class T>
  struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U>
    Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <class U>
    bool operator==(const Aligned<U>&) const { return true; }
  };
  std::vector<int8_t, Aligned<int8_t>> q_;  // [群][トークン][256]
  std::vector<int, Aligned<int>> low_;      // [群][トークン][16]
  int T_ = 0, by_ = 0;
};

// 行 [r0, r1) と T 本の活性値の積。out は [行][T]。vnni が偽なら AVX2 だけを使う。結果は同じになる。
// m は RAM 用の並び。uses_sum と uses_sub の形式では、x.sum と x.sub も使う。x.sum と x.scale の後ろには、8 個分の読める領域が要る。
// ready は x を並べ替えたもの。なければ、呼ぶたびに作る。
void cpu_matmul(const Mat& m, int r0, int r1, int T, const Act& x, float* out, bool vnni, const Lanes* ready = nullptr);
// n は 8 の倍数。
void cpu_activate(size_t n, const float* g, const float* u, float* p, bool gelu);
// p は [要素][T]。群 [g0, g1) を INT8 にする。
void cpu_quantize(int g0, int g1, int T, const float* p, const Act& x);
// ファイルの並びの 1 行を単精度へ戻して、間隔 stride で書く。eps があれば、二乗平均が 1 になるよう正規化する。
void cpu_embed(const Mat& m, int row, const float* eps, float* out, int stride);
// ドラフターの候補の相性。out[c] = bias[c] + Σ before[i] * gate[i] * after[c][i]。表は BF16 で、rank は 8 の倍数。
void cpu_pair_scores(const uint16_t* before, const uint16_t* const* after, int n, const float* gate, int rank, const float* bias, float* out);
// ファイルの並びの行 [r0, r1) を、同じ行の RAM 用の並びへ書く。
void to_ram_layout(const Mat& src, int r0, int r1, const Mat& dst);
// ファイルの並びか、RAM 用に開いた並びの行 [r0, r1) を、GPU 用の並びの行 r0 + at から先へ書く。r0 と at は 32 の倍数。r1 が端数なら、組の残りを 0 で埋める。
void to_gpu_layout(const Mat& src, int r0, int r1, const Mat& dst, int at);

}  // namespace densil
