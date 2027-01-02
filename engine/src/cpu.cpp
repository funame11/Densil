// FFN の CPU カーネル。計算の順序は docs/NUMERICS.md で決めている。
// このファイルと formats.cpp だけを AVX2 向けにコンパイルする。AVX-VNNI の命令は、対応を確かめた場合だけ通る。
#include "cpu.hpp"

#include "formats.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#  include <intrin.h>
#else
#  include <cpuid.h>
#endif

namespace densil {
namespace {

std::array<int, 4> cpuid(int leaf, int sub) {
  std::array<int, 4> r{};
#ifdef _MSC_VER
  __cpuidex(r.data(), leaf, sub);
#else
  unsigned a = 0, b = 0, c = 0, d = 0;
  __get_cpuid_count(leaf, sub, &a, &b, &c, &d);
  r = {int(a), int(b), int(c), int(d)};
#endif
  return r;
}

// 1 行の計算に渡すもの。活性値は、どれも先頭のトークンを指す。
struct Args {
  int G, T;
  const int8_t* x;
  const float *sum, *xs;
  const int* sub;
  const float *scale, *min;  // Int4 だけ。群ごとの係数
  Enc enc;
  const uint8_t* aux = nullptr;    // 開いた並びだけ。その行の係数
  const int16_t* pairs = nullptr;  // min か low のある開いた並びだけ。sums16 の結果
  const int8_t* table = nullptr;   // 開いた並びだけ。番号が表す値。lane_kernel では lift を足してある
  ptrdiff_t ahead = 1024;          // 先に読んでおく重みまでの距離
  __m256 acc;                      // 前の群までの和
};

// 活性値の、16 要素ごとの和 [群][トークン][16]。前半に偶数番目、後半に奇数番目の和を置く。
void sums16(int groups, int T, const int8_t* q, int16_t* out) {
  const __m256i ones = _mm256_set1_epi8(1);
  for (int i = 0; i < groups * T; ++i, q += GROUP, out += 16) {
    __m256i p[8];
    for (int k = 0; k < 8; ++k) p[k] = _mm256_maddubs_epi16(ones, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + k * 32)));
    for (int n = 8; n > 1; n /= 2)
      for (int k = 0; k < n; k += 2) p[k / 2] = _mm256_hadd_epi16(p[k], p[k + 1]);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), p[0]);
  }
}

// 1 行と N 本(1〜8)の活性値の積。
template <bool VNNI, int N>
__m256 row_kernel(const uint8_t* w, const Args& args) {
  auto [G, T, x, sum, xs, sub, scale, min, enc, aux, pairs, table, ahead, acc] = args;
  const __m256i mask = _mm256_set1_epi8(15);
  for (int g = 0; g < G; ++g, w += 128, x += size_t(T) * GROUP, sum += T, xs += T) {
    _mm_prefetch(reinterpret_cast<const char*>(w + ahead), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(w + ahead + 64), _MM_HINT_T0);
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    for (int k = 0; k < 4; ++k) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k * 32));
      const __m256i lo = _mm256_and_si256(v, mask), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
      const auto one = [&](__m256i& s, int j) {
        const auto* p = reinterpret_cast<const __m256i*>(x + j * GROUP + k * 64);
        const __m256i a = _mm256_loadu_si256(p), b = _mm256_loadu_si256(p + 1);
        if constexpr (VNNI) {
          s = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(s, lo, a), hi, b);
        } else {
          // 16 ビットのまま 1 群を足しても 8 * 2 * 15 * 127 = 30480 で、あふれない
          s = _mm256_add_epi16(s, _mm256_add_epi16(_mm256_maddubs_epi16(lo, a), _mm256_maddubs_epi16(hi, b)));
        }
      };
      one(s0, 0);
      if constexpr (N > 1) one(s1, 1);
      if constexpr (N > 2) one(s2, 2);
      if constexpr (N > 3) one(s3, 3);
      if constexpr (N > 4) one(s4, 4);
      if constexpr (N > 5) one(s5, 5);
      if constexpr (N > 6) one(s6, 6);
      if constexpr (N > 7) one(s7, 7);
    }
    if constexpr (!VNNI) {
      const __m256i ones = _mm256_set1_epi16(1);
      for (__m256i* s : {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7}) *s = _mm256_madd_epi16(*s, ones);
    }
    const __m256i each[8] = {s0, s1, s2, s3, s4, s5, s6, s7}, s = sum_each<N>(each);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_loadu_ps(xs)), _mm256_broadcast_ss(scale + g), acc);
    acc = _mm256_fnmadd_ps(_mm256_loadu_ps(sum), _mm256_broadcast_ss(min + g), acc);
  }
  return acc;
}

// 先頭の N 本の 8 要素を、それぞれ足し合わせる。残りの要素には意味がない。
template <int N>
__m256i sum_each(const __m256i* s) {
  if constexpr (N == 1) {
    const __m128i a = _mm_add_epi32(_mm256_castsi256_si128(s[0]), _mm256_extracti128_si256(s[0], 1));
    const __m128i b = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm256_castsi128_si256(_mm_add_epi32(b, _mm_shuffle_epi32(b, 0xB1)));
  } else if constexpr (N <= 4) {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), N == 2 ? s[0] : _mm256_hadd_epi32(s[2], s[3]));
    return _mm256_castsi128_si256(_mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
  } else {
    const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
    const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(s[4], s[5]), _mm256_hadd_epi32(s[6], s[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
  }
}

// Q4_K の 1 行と N 本の活性値の積。AVX-VNNI がないときに使う。32 要素ごとの内積に 6 ビットの係数を掛け、整数のまま 1 群分を足す。
template <int N>
__m256 q4k_kernel(const uint8_t* w, const Args& args) {
  auto [G, T, x, sum, xs, sub, scales, mins, enc, aux, pairs, table, ahead, acc] = args;
  const __m256i mask = _mm256_set1_epi8(15);
  for (int g = 0; g < G; ++g, w += 144, x += size_t(T) * GROUP, sub += size_t(T) * 8, xs += T) {
    _mm_prefetch(reinterpret_cast<const char*>(w + ahead), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(w + ahead + 64), _MM_HINT_T0);
    uint32_t h[4];
    std::memcpy(h, w, 16);
    const uint32_t ls[2] = {h[1] & 0x3F3F3F3F, (h[3] & 0x0F0F0F0F) | (h[1] >> 2 & 0x30303030)};
    const uint32_t lm[2] = {h[2] & 0x3F3F3F3F, (h[3] >> 4 & 0x0F0F0F0F) | (h[2] >> 2 & 0x30303030)};
    alignas(16) int16_t scale[8];
    _mm_store_si128(reinterpret_cast<__m128i*>(scale), _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ls))));
    __m256i s[8], m[8];
    for (int j = 0; j < 8; ++j) s[j] = m[j] = _mm256_setzero_si256();
    for (int k = 0; k < 4; ++k) {
      const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16 + k * 32));
      const __m256i lo = _mm256_and_si256(v, mask), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
      const __m256i a = _mm256_set1_epi16(scale[k * 2]), b = _mm256_set1_epi16(scale[k * 2 + 1]);
      const auto one = [&](__m256i& s, int j) {
        const auto* p = reinterpret_cast<const __m256i*>(x + j * GROUP + k * 64);
        const __m256i c = _mm256_maddubs_epi16(lo, _mm256_loadu_si256(p)), d = _mm256_maddubs_epi16(hi, _mm256_loadu_si256(p + 1));
        s = _mm256_add_epi32(s, _mm256_add_epi32(_mm256_madd_epi16(a, c), _mm256_madd_epi16(b, d)));
      };
      one(s[0], 0);
      if constexpr (N > 1) one(s[1], 1);
      if constexpr (N > 2) one(s[2], 2);
      if constexpr (N > 3) one(s[3], 3);
      if constexpr (N > 4) one(s[4], 4);
      if constexpr (N > 5) one(s[5], 5);
      if constexpr (N > 6) one(s[6], 6);
      if constexpr (N > 7) one(s[7], 7);
    }
    // 32 要素の和は 16 ビットに収まり、係数の上位 16 ビットは 0 なので、16 ビットどうしの積で足りる
    const __m256i low = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lm)));
    for (int j = 0; j < N; ++j) m[j] = _mm256_madd_epi16(low, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sub + j * 8)));
    const __m128 d = _mm_cvtph_ps(_mm_cvtsi32_si128(int(h[0])));
    const __m256 f = _mm256_loadu_ps(xs);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<N>(s)), f), _mm256_broadcastss_ps(d), acc);
    acc = _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<N>(m)), f), _mm256_broadcastss_ps(_mm_movehdup_ps(d)), acc);
  }
  return acc;
}

// 開いた並びの 1 行と N 本の活性値の積。重みの符号を活性値の側へ移し、符号なし × 符号付きの積にする。
// AVX-VNNI があれば、係数が群に 1 つの形式は lane_kernel が計算する。
template <bool VNNI, int N, Form F>
__m256 open_kernel(const uint8_t* w, const Args& args) {
  constexpr bool NIBBLES = nibbles(F), FLOATS = many_floats(F), MIN = has_min(F), LOW = has_low(F), TREE = F == Form::F4Half;
  const auto [G, T, x0, sum, xs0, sub, scales, mins, enc, aux, pairs, values, ahead, before] = args;
  constexpr size_t HEAD = FLOATS ? 0 : MIN ? 32 : 16, STEP = HEAD + (NIBBLES ? 128 : 256), COEFS = LOW ? 16 : FLOATS ? 8 : MIN ? 2 : 1;
  const float* d = reinterpret_cast<const float*>(aux);
  const __m256i mask = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  __m256i table = mask, sizes = mask;
  if constexpr (NIBBLES) table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(values))), sizes = _mm256_abs_epi8(table);
  const int8_t* x = x0;
  const float* xs = xs0;
  __m256 acc = before;
  for (int g = 0; g < G; ++g, w += STEP, d += COEFS, x += size_t(T) * GROUP, xs += T) {
    for (size_t p = 0; p < STEP; p += 64) _mm_prefetch(reinterpret_cast<const char*>(w + ahead + p), _MM_HINT_T0);
    if constexpr (FLOATS) _mm_prefetch(reinterpret_cast<const char*>(d + 8 * COEFS), _MM_HINT_T0);
    alignas(32) int16_t scale[16];
    if constexpr (!FLOATS) _mm256_store_si256(reinterpret_cast<__m256i*>(scale), _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w))));
    const __m256 f = _mm256_loadu_ps(xs);
    __m256i s[8], m[8];
    for (int j = 0; j < 8; ++j) s[j] = m[j] = _mm256_setzero_si256();
    __m256i parts[8];  // T = 1 の F だけで使う、32 要素ごとの積
    __m256 d16[2], tree[4];  // F4Half の、16 要素ごとの係数と、足し終わっていない部分和
    if constexpr (TREE)
      for (int i = 0; i < 2; ++i) d16[i] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d) + i));
    const auto sum32 = [&](int k) {  // N 本の、k 番目の 32 要素の和
      alignas(32) float v[8]{};
      for (int j = 0; j < N; ++j) {
        const int16_t* p = pairs + (size_t(g) * T + j) * 16 + k;
        v[j] = float(p[0] + p[8]);
      }
      return _mm256_load_ps(v);
    };
    for (int k = 0; k < 8; ++k) {
      __m256i v, a;
      if constexpr (NIBBLES) {
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + HEAD + k / 2 * 32));
        const __m256i code = _mm256_and_si256(k % 2 ? _mm256_srli_epi16(b, 4) : b, mask);
        v = _mm256_shuffle_epi8(table, code), a = _mm256_shuffle_epi8(sizes, code);
      } else {
        v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + HEAD + k * 32)), a = _mm256_abs_epi8(v);
      }
      const auto each16 = [&](const int16_t* c) { return _mm256_inserti128_si256(_mm256_set1_epi16(c[2 * k]), _mm_set1_epi16(c[2 * k + 1]), 1); };
      const __m256i c = FLOATS ? ones : each16(scale);
      const auto add = [](__m256i to, __m256i p, __m256i q) {
        if constexpr (VNNI) return _mm256_dpwssd_avx_epi32(to, p, q);
        else return _mm256_add_epi32(to, _mm256_madd_epi16(p, q));
      };
      const auto one = [&](int j) {
        const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j * GROUP + k * 32));
        s[j] = add(FLOATS ? _mm256_setzero_si256() : s[j], c, _mm256_maddubs_epi16(a, _mm256_sign_epi8(y, v)));
      };
      one(0);
      if constexpr (N > 1) one(1);
      if constexpr (N > 2) one(2);
      if constexpr (N > 3) one(3);
      if constexpr (N > 4) one(4);
      if constexpr (N > 5) one(5);
      if constexpr (N > 6) one(6);
      if constexpr (N > 7) one(7);
      if constexpr (FLOATS && N == 1) parts[k] = s[0];
      else if constexpr (TREE) {
        // 前半と後半の 16 要素の和を、別々に求める
        const __m256i lo = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
        const __m256i hi = N > 4 ? _mm256_hadd_epi32(_mm256_hadd_epi32(s[4], s[5]), _mm256_hadd_epi32(s[6], s[7])) : lo;
        alignas(32) float each[16];
        _mm256_store_ps(each, d16[0]), _mm256_store_ps(each + 8, d16[1]);
        __m256 t = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x20)), _mm256_broadcast_ss(each + 2 * k));
        t = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x31)), _mm256_broadcast_ss(each + 2 * k + 1), t);
        if (k % 2 == 1) t = _mm256_add_ps(tree[0], t);
        if (k % 4 == 3) t = _mm256_add_ps(tree[1], t);
        if (k == 7) acc = _mm256_fmadd_ps(_mm256_add_ps(tree[2], t), f, acc);
        else tree[k % 4 == 3 ? 2 : k % 2] = t;
      } else if constexpr (FLOATS) acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<N>(s)), f), _mm256_broadcast_ss(d + k), acc);
      if constexpr (LOW && N > 1) acc = _mm256_fmadd_ps(_mm256_mul_ps(sum32(k), f), _mm256_broadcast_ss(d + 8 + k), acc);
    }
    if constexpr (TREE && N == 1) {
      const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(parts[0], parts[1]), _mm256_hadd_epi32(parts[2], parts[3]));
      const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(parts[4], parts[5]), _mm256_hadd_epi32(parts[6], parts[7]));
      // a は {前半 0〜3, 後半 0〜3}。交互に並べると、係数と同じ順になる
      const auto mix = [](__m256i v) { return _mm256_cvtepi32_ps(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))); };
      const __m256 h = _mm256_hadd_ps(_mm256_mul_ps(mix(a), d16[0]), _mm256_mul_ps(mix(b), d16[1])), t = _mm256_hadd_ps(h, h);
      __m128 v = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
      v = _mm_add_ss(v, _mm_movehdup_ps(v));
      acc = _mm256_castps128_ps256(_mm_fmadd_ss(v, _mm_load_ss(xs), _mm256_castps256_ps128(acc)));
    } else if constexpr (FLOATS && N == 1) {
      alignas(32) float v[8];
      _mm256_store_ps(v, _mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<8>(parts)), _mm256_broadcast_ss(xs)));
      __m128 a = _mm256_castps256_ps128(acc);
      for (int k = 0; k < 8; ++k) {
        a = _mm_fmadd_ss(_mm_load_ss(v + k), _mm_load_ss(d + k), a);
        if constexpr (LOW) a = _mm_fmadd_ss(_mm_mul_ss(_mm256_castps256_ps128(sum32(k)), _mm_load_ss(xs)), _mm_load_ss(d + 8 + k), a);
      }
      acc = _mm256_castps128_ps256(a);
    }
    if constexpr (!FLOATS) acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<N>(s)), f), _mm256_broadcast_ss(d), acc);
    if constexpr (MIN) {
      const __m128i order = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
      const __m256i low = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)), order));
      for (int j = 0; j < N; ++j) m[j] = _mm256_madd_epi16(low, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pairs + (size_t(g) * T + j) * 16)));
    }
    if constexpr (MIN) acc = _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<N>(m)), f), _mm256_broadcast_ss(d + 1), acc);
  }
  return acc;
}

// ---- 係数を群の最後に 1 度だけ掛けるカーネル。AVX-VNNI が要る ----
//
// 32 バイトを、4 要素ずつの 8 つのレーンとして扱う。重みと活性値を同じように並べ替え、1 つのレーンに、係数が同じ要素だけを
// 集める。積和の間は係数を掛けなくてよいので、32 要素ごとに掛けるより、命令が 4 割ほど少ない。
// 前半(half = 0)のレーン (h, m) には 16 要素の組 4m + h、後半には 4m + 2 + h の要素が入る。
//
// 積和の片方は符号なしなので、重みには lift を足しておく。足した分は、レーンごとの活性値の和から引く。
constexpr bool by_lanes(Enc e) { return e == Enc::Q4K || (opened(e) && !many_floats(form(e))); }
constexpr int lift(Enc e) {
  const Form f = form(e);
  if (f == Form::W8) return 32;  // Q6_K
  int low = 0;
  if (f == Form::W4)
    for (int i = 0; i < 16; ++i) low = std::min(low, level(e, i));
  return -low;
}
// 32 要素ごとに係数が 1 つの形式
constexpr bool paired(Enc e) {
  const Enc o = original(e);
  return o == Enc::Q4K || o == Enc::Q5K || o == Enc::Iq1S || o == Enc::Iq2Xxs || o == Enc::Iq3Xxs || o == Enc::Iq3S || o == Enc::Iq4Xs;
}
void turn(__m256i* v) {  // 128 ビットごとに、4 × 4 の 4 バイトを転置する
  const __m256i a = _mm256_unpacklo_epi32(v[0], v[1]), b = _mm256_unpackhi_epi32(v[0], v[1]);
  const __m256i c = _mm256_unpacklo_epi32(v[2], v[3]), d = _mm256_unpackhi_epi32(v[2], v[3]);
  v[0] = _mm256_unpacklo_epi64(a, c), v[1] = _mm256_unpackhi_epi64(a, c), v[2] = _mm256_unpacklo_epi64(b, d), v[3] = _mm256_unpackhi_epi64(b, d);
}
// 活性値を並べ替える。q は [群][トークン][256]、low は -by * (レーンごとの和) で [群][トークン][16]
void to_lanes(int n, int by, const int8_t* x, int8_t* q, int* low) {
  const __m256i ones = _mm256_set1_epi8(1), down = _mm256_set1_epi32(-by);
  for (int i = 0; i < n; ++i, x += GROUP, q += GROUP, low += 16)
    for (int half = 0; half < 2; ++half) {
      __m256i v[4], sum = _mm256_setzero_si256();
      for (int m = 0; m < 4; ++m) v[m] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + (2 * m + half) * 32));
      turn(v);
      for (int m = 0; m < 4; ++m) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + (4 * half + m) * 32), v[m]);
        sum = _mm256_dpbusd_avx_epi32(sum, ones, v[m]);
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(low + half * 8), _mm256_mullo_epi32(sum, down));
    }
}
// 1 行を計算するときに使い回す、1 群分の係数。lo と hi は、前半と後半のレーンに掛ける
struct Coefs {
  __m256i lo, hi, min;
  __m256 d, dmin;
};
// 開いた 1 群 v と、N 本(1〜8)の活性値の積を、acc に足す
template <int N, Form F, bool PAIRED>
__m256 lane_group(const __m256i* v, const Coefs& c, const int8_t* x, const int* low, const void* sums, const float* xs, __m256 acc) {
  constexpr bool Q4 = F == Form::Same, MIN = !Q4 && has_min(F);
  // 呼び出しのまま残ると、レジスターの退避に、積和の数割の時間がかかる
#ifdef _MSC_VER
  const auto half = [&](int h, __m256i* out) [[msvc::forceinline]] {
#else
  const auto half = [&](int h, __m256i* out) __attribute__((always_inline)) {
#endif
    const auto start = [&](int j) { return Q4 || MIN ? _mm256_setzero_si256() : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low + j * 16 + h * 8)); };
    __m256i s0 = start(0), s1, s2, s3, s4, s5, s6, s7;
    s1 = s2 = s3 = s4 = s5 = s6 = s7 = _mm256_setzero_si256();
    if constexpr (N > 1) s1 = start(1);
    if constexpr (N > 2) s2 = start(2);
    if constexpr (N > 3) s3 = start(3);
    if constexpr (N > 4) s4 = start(4);
    if constexpr (N > 5) s5 = start(5);
    if constexpr (N > 6) s6 = start(6);
    if constexpr (N > 7) s7 = start(7);
    for (int m = 0; m < 4; ++m) {
      const __m256i a = v[h * 4 + m];
      const int8_t* const p = x + (h * 4 + m) * 32;
      const auto one = [&](__m256i& s, int j) { s = _mm256_dpbusd_avx_epi32(s, a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j * GROUP))); };
      one(s0, 0);
      if constexpr (N > 1) one(s1, 1);
      if constexpr (N > 2) one(s2, 2);
      if constexpr (N > 3) one(s3, 3);
      if constexpr (N > 4) one(s4, 4);
      if constexpr (N > 5) one(s5, 5);
      if constexpr (N > 6) one(s6, 6);
      if constexpr (N > 7) one(s7, 7);
    }
    out[0] = s0;
    if constexpr (N > 1) out[1] = s1;
    if constexpr (N > 2) out[2] = s2;
    if constexpr (N > 3) out[3] = s3;
    if constexpr (N > 4) out[4] = s4;
    if constexpr (N > 5) out[5] = s5;
    if constexpr (N > 6) out[6] = s6;
    if constexpr (N > 7) out[7] = s7;
  };
  __m256i a[N], b[N], s[8];
  half(0, a), half(1, b);
  for (int j = 0; j < N; ++j) {
    // 同じ係数を 2 つずつのレーンが持つなら、先に足す
    if constexpr (PAIRED) s[j] = _mm256_mullo_epi32(c.lo, _mm256_add_epi32(_mm256_permute2x128_si256(a[j], b[j], 0x20), _mm256_permute2x128_si256(a[j], b[j], 0x31)));
    else s[j] = _mm256_add_epi32(_mm256_mullo_epi32(c.lo, a[j]), _mm256_mullo_epi32(c.hi, b[j]));
  }
  for (int j = N; j < 8; ++j) s[j] = _mm256_setzero_si256();
  const __m256 f = _mm256_loadu_ps(xs);
  acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<N>(s)), f), c.d, acc);
  if constexpr (Q4 || MIN) {
    for (int j = 0; j < N; ++j) s[j] = _mm256_madd_epi16(c.min, _mm256_loadu_si256(static_cast<const __m256i*>(sums) + j));
    acc = _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum_each<N>(s)), f), c.dmin, acc);
  }
  return acc;
}
// 1 行と、全 T トークンの活性値の積を、acc[T を 8 の倍数に切り上げた数] に足す。重みは 1 度だけ開く
template <Form F, bool PAIRED>
void lane_kernel(const uint8_t* w, const Args& args, const int* low, float* acc) {
  constexpr bool Q4 = F == Form::Same, NIBBLES = Q4 || nibbles(F), MIN = !Q4 && has_min(F);
  constexpr size_t HEAD = MIN ? 32 : 16, STEP = HEAD + (NIBBLES ? 128 : 256), COEFS = MIN ? 2 : 1;
  const int T = args.T;
  const int8_t* x = args.x;
  const float *xs = args.xs, *d = reinterpret_cast<const float*>(args.aux);
  const __m256i* sums = Q4 ? reinterpret_cast<const __m256i*>(args.sub) : reinterpret_cast<const __m256i*>(args.pairs);
  const __m256i mask = _mm256_set1_epi8(15), up = _mm256_set1_epi8(32);
  const __m256i table = NIBBLES && !Q4 ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(args.table))) : mask;
  // 16 要素ごとの係数 16 個を、前半のレーンの順、後半のレーンの順に並べる。PAIRED では、先頭の 8 個に、両方から 1 つずつを置く
  const __m128i order = PAIRED ? _mm_setr_epi8(0, 4, 8, 12, 2, 6, 10, 14, -1, -1, -1, -1, -1, -1, -1, -1) : _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  const __m128i even_odd = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);  // sums16 の並び
  for (int g = 0; g < args.G; ++g, w += STEP, d += COEFS) {
    for (size_t p = 0; p < STEP; p += 64) _mm_prefetch(reinterpret_cast<const char*>(w + args.ahead + p), _MM_HINT_T0);
    const auto load = [&](int i) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + HEAD) + i); };
    __m256i v[8];
    if constexpr (NIBBLES) {
      __m256i b[4] = {load(0), load(1), load(2), load(3)};
      turn(b);
      for (int m = 0; m < 4; ++m) {
        v[m] = _mm256_and_si256(b[m], mask), v[4 + m] = _mm256_and_si256(_mm256_srli_epi16(b[m], 4), mask);
        if constexpr (!Q4) v[m] = _mm256_shuffle_epi8(table, v[m]), v[4 + m] = _mm256_shuffle_epi8(table, v[4 + m]);
      }
    } else {
      for (int m = 0; m < 4; ++m) v[m] = load(2 * m), v[4 + m] = load(2 * m + 1);
      turn(v), turn(v + 4);
      if constexpr (!MIN)
        for (auto& b : v) b = _mm256_add_epi8(b, up);
    }
    Coefs c;
    if constexpr (Q4) {
      uint32_t h[4];
      std::memcpy(h, w, 16);
      const auto six = [](uint32_t a, uint32_t b) { return _mm_insert_epi32(_mm_cvtsi32_si128(int(a & 0x3F3F3F3F)), int((b & 0x0F0F0F0F) | (a >> 2 & 0x30303030)), 1); };
      c.lo = c.hi = _mm256_cvtepi8_epi32(_mm_shuffle_epi8(six(h[1], h[3]), _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1)));
      c.min = _mm256_cvtepi8_epi32(six(h[2], h[3] >> 4));
      const __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128(int(h[0])));
      c.d = _mm256_broadcastss_ps(f), c.dmin = _mm256_broadcastss_ps(_mm_movehdup_ps(f));
    } else {
      const __m128i all = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)), order);
      c.lo = _mm256_cvtepi8_epi32(all), c.hi = _mm256_cvtepi8_epi32(_mm_srli_si128(all, 8)), c.d = _mm256_broadcast_ss(d);
      if constexpr (MIN) c.min = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)), even_odd)), c.dmin = _mm256_broadcast_ss(d + 1);
    }
    for (int t = 0; t < T; t += 8, x += 8 * GROUP, low += 8 * 16, sums += 8, xs += 8) {
      const auto run = [&]<int N>(std::integral_constant<int, N>) { _mm256_storeu_ps(acc + t, lane_group<N, F, PAIRED>(v, c, x, low, sums, xs, _mm256_loadu_ps(acc + t))); };
      const int n = T - t;
      if (n >= 8) {
        run(std::integral_constant<int, 8>{});
        continue;
      }
      switch (n) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        default: run(std::integral_constant<int, 7>{});
      }
      x -= (8 - n) * GROUP, low -= (8 - n) * 16, sums -= 8 - n, xs -= 8 - n;
    }
  }
}

// F16 と BF16 の 1 行と N 本の活性値の積。
template <int N, bool BF16>
__m256 half_kernel(const uint8_t* w, const Args& args) {
  const auto [G, T, x0, sum, xs0, sub, scales, mins, enc, aux, pairs, values, ahead, before] = args;
  const int8_t* x = x0;
  const float* xs = xs0;
  __m256 acc = before;
  for (int g = 0; g < G; ++g, w += 512, x += size_t(T) * GROUP, xs += T) {
    _mm_prefetch(reinterpret_cast<const char*>(w + 2048), _MM_HINT_T0);
    __m256 s[8];
    for (auto& v : s) v = _mm256_setzero_ps();
    for (int i = 0; i < GROUP; i += 8) {
      const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i * 2));
      const __m256 v = BF16 ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)) : _mm256_cvtph_ps(h);
      for (int j = 0; j < N; ++j) s[j] = _mm256_fmadd_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + j * GROUP + i)))), s[j]);
    }
    __m128 h[8];
    for (int j = 0; j < 8; ++j) h[j] = _mm_add_ps(_mm256_castps256_ps128(s[j]), _mm256_extractf128_ps(s[j], 1));
    const __m128 a = _mm_hadd_ps(_mm_hadd_ps(h[0], h[1]), _mm_hadd_ps(h[2], h[3])), b = _mm_hadd_ps(_mm_hadd_ps(h[4], h[5]), _mm_hadd_ps(h[6], h[7]));
    acc = _mm256_fmadd_ps(_mm256_set_m128(b, a), _mm256_loadu_ps(xs), acc);
  }
  return acc;
}

using Kernel = __m256 (*)(const uint8_t*, const Args&);
using Kernels = std::array<Kernel, 8>;
using LaneKernel = void (*)(const uint8_t*, const Args&, const int*, float*);
LaneKernel lane_kernel_of(Enc e) {
  switch (form(e)) {
    case Form::Same: return lane_kernel<Form::Same, true>;
    case Form::W4: return paired(e) ? lane_kernel<Form::W4, true> : lane_kernel<Form::W4, false>;
    case Form::W4Min: return lane_kernel<Form::W4Min, false>;
    case Form::W8: return lane_kernel<Form::W8, false>;
    default: return lane_kernel<Form::W8Min, true>;
  }
}
template <bool VNNI, int... I>
Kernels kernels(Enc e, std::integer_sequence<int, I...>) {
  if (e == Enc::Int4) return {row_kernel<VNNI, I + 1>...};
  if (e == Enc::Q4K) return {q4k_kernel<I + 1>...};
  if (e == Enc::F16) return {half_kernel<I + 1, false>...};
  if (e == Enc::Bf16) return {half_kernel<I + 1, true>...};
  switch (form(e)) {
    case Form::W4: return {open_kernel<VNNI, I + 1, Form::W4>...};
    case Form::W4Min: return {open_kernel<VNNI, I + 1, Form::W4Min>...};
    case Form::W8: return {open_kernel<VNNI, I + 1, Form::W8>...};
    case Form::W8Min: return {open_kernel<VNNI, I + 1, Form::W8Min>...};
    case Form::F4: return {open_kernel<VNNI, I + 1, Form::F4>...};
    case Form::F8: return {open_kernel<VNNI, I + 1, Form::F8>...};
    case Form::F4Low: return {open_kernel<VNNI, I + 1, Form::F4Low>...};
    case Form::F8Low: return {open_kernel<VNNI, I + 1, Form::F8Low>...};
    case Form::F4Half: return {open_kernel<VNNI, I + 1, Form::F4Half>...};
    case Form::Same: break;
  }
  return {};
}

// 1 行の、群 [from, to) の係数を単精度にする。
void row_aux(const Mat& m, int row, int from, int to, float* scale, float* min) {
  const int G = m.groups();
  const uint8_t *a = m.aux + size_t(row) * G * 4, *b = m.mul + size_t(row) * G;
  for (int g = from; g < to; ++g) {
    int32_t pair;
    std::memcpy(&pair, a + g * 4, 4);
    const __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128(pair));
    scale[g] = _mm_cvtss_f32(f);
    min[g] = _mm_cvtss_f32(_mm_movehdup_ps(f)) * float(b[g]);
  }
}

__m256 exp8(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(87.f));
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.42860677e-6f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145752f), x));
  __m256 p = _mm256_set1_ps(1.f / 720);
  for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
  const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

}  // namespace

bool cpu_supported() {
  const auto a = cpuid(1, 0), b = cpuid(7, 0);
  const int need = 1 << 12 | 1 << 27 | 1 << 28 | 1 << 29;  // FMA、OSXSAVE、AVX、F16C
  return (a[2] & need) == need && (b[1] >> 5 & 1) && (_xgetbv(0) & 6) == 6;
}
bool cpu_has_vnni() { return cpu_supported() && cpuid(7, 0)[0] >= 1 && (cpuid(7, 1)[0] >> 4 & 1); }

bool Lanes::fits(Enc e) const { return T_ && by_lanes(e) && lift(e) == by_; }
bool Lanes::reset(Enc e, int groups, int T, bool vnni) {
  T_ = vnni && by_lanes(e) ? T : 0;
  if (!T_) return false;
  by_ = lift(e);
  const size_t n = size_t(groups) * T;
  q_.resize(n * GROUP), low_.resize(n * 16);
  return true;
}
void Lanes::fill(const Act& x, int g0, int g1) {
  const size_t at = size_t(g0) * T_;
  to_lanes((g1 - g0) * T_, by_, x.q + at * GROUP, q_.data() + at * GROUP, low_.data() + at * 16);
}

void cpu_matmul(const Mat& m, int r0, int r1, int T, const Act& x, float* out, bool vnni, const Lanes* ready) {
  constexpr int ROWS = 32;
  constexpr auto SEQ = std::make_integer_sequence<int, 8>{};
  const int G = m.groups(), wide = (T + 7) / 8 * 8;
  const Mat::Parts z = Mat::parts(m.enc);
  const size_t each = m.enc == Enc::Int4 || opened(m.enc) ? z.codes : z.all(), line = G * each;
  thread_local std::vector<float> aux, acc;
  thread_local std::vector<int16_t> pairs;
  thread_local Lanes own;
  aux.resize(size_t(G) * 2), acc.resize(size_t(ROWS) * wide);
  float *scale = aux.data(), *min = scale + G;
  const Form f = form(m.enc);
  const bool min16 = opened(m.enc) && (has_min(f) || has_low(f));
  if (min16) pairs.resize(size_t(G) * T * 16), sums16(G, T, x.q, pairs.data());
  const Lanes* const lanes = !vnni || !by_lanes(m.enc) ? nullptr : ready && ready->fits(m.enc) ? ready : &own;
  if (lanes == &own) own.reset(m.enc, G, T, vnni), own.fill(x, 0, G);
  const LaneKernel lane = lanes ? lane_kernel_of(m.enc) : nullptr;
  const Kernels run = vnni ? kernels<true>(m.enc, SEQ) : kernels<false>(m.enc, SEQ);
  int8_t table[16];
  for (int i = 0; i < 16; ++i) table[i] = int8_t(level(m.enc, i) + (lanes ? lift(m.enc) : 0));
  // 1 行を端まで計算すると、活性値が L1 キャッシュに収まらず、毎回 L2 から読むことになる。群を区切り、32 行ずつ計算する
  const int step = std::clamp((lanes ? 16384 : 32768) / (GROUP * T), 4, std::max(G, 4));
  for (int top = r0; top < r1; top += ROWS) {
    const int end = std::min(top + ROWS, r1);
    std::fill(acc.begin(), acc.end(), 0.f);
    for (int g = 0; g < G; g += step) {
      const int n = std::min(step, G - g);
      const size_t at = size_t(g) * T;
      for (int r = top; r < end; ++r) {
        if (m.enc == Enc::Int4) row_aux(m, r, g, g + n, scale, min);
        const uint8_t* const w = m.codes + size_t(r) * line + g * each;
        float* const sum = &acc[size_t(r - top) * wide];
        Args a{n, T, x.q + at * GROUP, x.sum ? x.sum + at : nullptr, x.scale + at, x.sub ? x.sub + at * 8 : nullptr, scale + g, min + g, m.enc, m.aux + (size_t(r) * G + g) * z.aux, min16 ? pairs.data() + at * 16 : nullptr, table};
        // 次に読むのは、次の行の同じ群。最後の行の次は、先頭の行の続き
        if (step < G) a.ahead = r + 1 < end ? ptrdiff_t(line) : ptrdiff_t(n * each) - ptrdiff_t(size_t(r - top) * line);
        if (lane) {
          a.x = lanes->q() + at * GROUP;
          lane(w, a, lanes->low() + at * 16, sum);
          continue;
        }
        for (int t = 0; t < T; t += 8) {
          a.acc = _mm256_loadu_ps(sum + t);
          _mm256_storeu_ps(sum + t, run[std::min(8, T - t) - 1](w, a));
          a.x += 8 * GROUP, a.xs += 8;
          if (a.sum) a.sum += 8;
          if (a.sub) a.sub += 8 * 8;
          if (a.pairs) a.pairs += 8 * 16;
        }
      }
    }
    for (int r = top; r < end; ++r)
      for (int t = 0; t < T; ++t) out[size_t(r) * T + t] = acc[size_t(r - top) * wide + t] * m.factor;
  }
}

void cpu_activate(size_t n, const float* g, const float* u, float* p, bool gelu) {
  const __m256 one = _mm256_set1_ps(1.f), sign = _mm256_set1_ps(-0.f);
  for (size_t i = 0; i < n; i += 8) {
    const __m256 x = _mm256_loadu_ps(g + i);
    const __m256 y = gelu ? _mm256_mul_ps(x, _mm256_fmadd_ps(_mm256_mul_ps(x, x), _mm256_set1_ps(GELU_CUBIC), _mm256_set1_ps(GELU_LINEAR))) : x;
    const __m256 s = _mm256_div_ps(x, _mm256_add_ps(one, exp8(_mm256_xor_ps(y, sign))));
    _mm256_storeu_ps(p + i, _mm256_mul_ps(s, _mm256_loadu_ps(u + i)));
  }
}

void cpu_quantize(int g0, int g1, int T, const float* p, const Act& x) {
  alignas(32) float v[GROUP];
  const __m256 abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (int g = g0; g < g1; ++g)
    for (int t = 0; t < T; ++t) {
      const float* src = p + size_t(g) * GROUP * T + t;
      for (int i = 0; i < GROUP; ++i) v[i] = src[size_t(i) * T];
      __m256 a = _mm256_set1_ps(1e-20f);
      for (int i = 0; i < GROUP; i += 8) a = _mm256_max_ps(a, _mm256_and_ps(_mm256_load_ps(v + i), abs));
      alignas(32) float peak[8];
      _mm256_store_ps(peak, a);
      const float m = *std::max_element(peak, peak + 8), xs = m / 127.f;
      const __m256 inv = _mm256_set1_ps(127.f / m);
      int total = 0;
      int8_t* q = x.q + (size_t(g) * T + t) * GROUP;
      for (int i = 0; i < GROUP; i += 32) {
        __m256i r[4], sum = _mm256_setzero_si256();
        for (int k = 0; k < 4; ++k) {
          r[k] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(v + i + k * 8), inv));
          sum = _mm256_add_epi32(sum, r[k]);
        }
        const __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + i), _mm256_permutevar8x32_epi32(b, order));
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
        const int part = _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1)));
        if (x.sub) x.sub[(size_t(g) * T + t) * 8 + i / 32] = part;
        total += part;
      }
      x.scale[size_t(g) * T + t] = xs;
      x.sum[size_t(g) * T + t] = float(total) * xs;
    }
}

void cpu_embed(const Mat& m, int row, const float* eps, float* out, int stride) {
  const int G = m.groups();
  std::vector<float> aux(size_t(G) * 2), v(size_t(m.cols));
  if (m.enc == Enc::Int4) {
    row_aux(m, row, 0, G, aux.data(), aux.data() + G);
    for (int i = 0; i < m.cols; ++i) {
      const int g = i / GROUP, e = i % GROUP;
      const uint8_t b = m.codes[(size_t(row) * G + g) * 128 + e / 64 * 32 + e % 32];
      v[i] = aux[g] * float(e % 64 < 32 ? b & 15 : b >> 4) - aux[G + g];
    }
  } else if (m.enc == Enc::F16 || m.enc == Enc::Bf16) {
    for (int i = 0; i < m.cols; i += 8) {
      const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(m.codes + (size_t(row) * m.cols + i) * 2));
      _mm256_storeu_ps(&v[i], m.enc == Enc::F16 ? _mm256_cvtph_ps(h) : _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)));
    }
  } else {
    const size_t n = Mat::parts(m.enc).all();
    Group o;
    for (int g = 0; g < G; ++g) {
      decode(m.enc, m.codes + (size_t(row) * G + g) * n, o);
      to_floats(o, &v[size_t(g) * GROUP]);
    }
  }
  double s = 0;
  for (float x : v) s += double(x) * x;
  const auto r = eps ? float(1 / std::sqrt(s / m.cols + *eps)) : 1.f;
  for (int i = 0; i < m.cols; ++i) out[size_t(i) * stride] = v[i] * r;
}

void cpu_pair_scores(const uint16_t* before, const uint16_t* const* after, int n, const float* gate, int rank, const float* bias, float* out) {
  const auto load = [](const uint16_t* p) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16)); };
  for (int c = 0; c < n; ++c) {
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < rank; i += 8) s = _mm256_fmadd_ps(_mm256_mul_ps(load(before + i), _mm256_loadu_ps(gate + i)), load(after[c] + i), s);
    alignas(32) float v[8];
    _mm256_store_ps(v, s);
    out[c] = bias[c] + ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
  }
}

void to_ram_layout(const Mat& src, int r0, int r1, const Mat& dst) {
  const size_t G = src.groups(), from = Mat::parts(src.enc).all();
  if (src.enc == dst.enc) {
    const auto copy = [&](const uint8_t* a, uint8_t* b, size_t n) { std::memcpy(b + r0 * G * n, a + r0 * G * n, size_t(r1 - r0) * G * n); };
    if (src.enc != Enc::Int4) return copy(src.codes, dst.codes, from);
    const Mat::Parts z = Mat::parts(src.enc);
    return copy(src.codes, dst.codes, z.codes), copy(src.aux, dst.aux, z.aux), copy(src.mul, dst.mul, z.mul);
  }
  open_blocks(src.enc, src.codes + r0 * G * from, size_t(r1 - r0) * G, dst.codes + r0 * G * Mat::parts(dst.enc).codes, dst.aux + r0 * G * Mat::parts(dst.enc).aux);
}

// RAM 用の並びの 32 行を、GPU 用の並びに変える。入力をまとめて読むときは、これを PCIe の速さより速く続ける必要がある。
// 書いた後は CPU から読まないので、キャッシュを通さずに書く。
static void interleave(const Mat& src, size_t row, const Mat& dst, size_t to) {
  const Mat::Parts z = Mat::parts(src.enc);
  const bool block = src.enc == Enc::Q4K;  // 係数 16 バイトの後に、値が続く
  const size_t G = size_t(src.groups()), step = block ? z.all() : z.codes, line = G * step;
  const uint8_t* const from = src.codes + row * line + (block ? 16 : 0);
  uint8_t* out = dst.codes + to * G * z.codes;
  for (size_t at = 0; at < line; at += step)
    for (size_t u = at; u < at + z.codes; u += 16)
      for (size_t r = 0; r < 32; r += 2, out += 32) {
        const uint8_t* const p = from + r * line + u;
        _mm_prefetch(reinterpret_cast<const char*>(p + 256), _MM_HINT_T0), _mm_prefetch(reinterpret_cast<const char*>(p + line + 256), _MM_HINT_T0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out), _mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(p + line), reinterpret_cast<const __m128i*>(p)));
      }
  const auto rest = [&](const uint8_t* p, size_t every, uint8_t* q, size_t n) {
    for (size_t g = 0; n && g < G; ++g)
      for (size_t r = 0; r < 32; ++r, q += n) std::memcpy(q, p + ((row + r) * G + g) * every, n);
  };
  rest(block ? src.codes : src.aux, block ? step : z.aux, dst.aux + to * G * z.aux, z.aux);
  rest(src.mul, z.mul, dst.mul + to * G * z.mul, z.mul);
}

void to_gpu_layout(const Mat& src, int r0, int r1, const Mat& dst, int at) {
  const Mat::Parts z = Mat::parts(src.enc);
  const int G = src.groups(), units = int(z.codes / 16);
  const bool flat = opened(src.enc) || ram_form(src.enc) == src.enc;  // RAM 用の並びでもあるか
  for (int b = r0 / 32; b * 32 < r1; ++b) {
    if (flat && b * 32 + 32 <= r1) {
      interleave(src, size_t(b) * 32, dst, size_t(b * 32 + at));
      continue;
    }
    for (int g = 0; g < G; ++g) {
      const size_t d = size_t(b + at / 32) * G + g;
      for (int r = 0; r < 32; ++r) {
        uint8_t* const aux = dst.aux + (d * 32 + r) * z.aux;
        uint8_t* const mul = dst.mul + (d * 32 + r) * z.mul;
        const auto unit = [&](int u) { return dst.codes + ((d * units + u) * 32 + r) * 16; };
        if (b * 32 + r >= r1) {
          for (int u = 0; u < units; ++u) std::memset(unit(u), 0, 16);
          std::memset(aux, 0, z.aux), std::memset(mul, 0, z.mul);
          continue;
        }
        const size_t s = size_t(b * 32 + r) * G + g;
        uint8_t block[512];
        const uint8_t *codes = block, *a = block + z.codes, *m = a + z.aux;
        if (src.enc == Enc::Int4 || opened(src.enc)) codes = src.codes + s * z.codes, a = src.aux + s * z.aux, m = src.mul + s * z.mul;
        else gpu_block(src.enc, src.codes + s * z.all(), block);
        for (int u = 0; u < units; ++u) std::memcpy(unit(u), codes + u * 16, 16);
        std::memcpy(aux, a, z.aux), std::memcpy(mul, m, z.mul);
      }
    }
  }
  _mm_sfence();
}

}  // namespace densil
