// Tensor Core による行列積。matmul_tensor.cu と matmul_tensor_open.cu だけが読み込む。
// 整数の部分だけを Tensor Core に任せ、単精度の足し算は docs/NUMERICS.md の順のまま行う。整数の和は順序によらないので、
// 結果はほかのカーネルとビット単位で一致する。
#pragma once
#include "matmul.cuh"

namespace densil {
namespace {

// 1 ブロックは TR 行 × TN トークンを、1 ワープはそのうち 32 行 × TW トークンを受け持つ。
// 128 要素(半群)ずつ、重みを INT8 に直して共有メモリに置き、すべてのワープで使い回す。
// 1 スレッドのレジスターを 128 個までにして、GPU の 1 つの演算器群で 2 ブロックを同時に動かす。片方が読み込みを待つ間に、もう片方が計算する。
constexpr int TR = 128, TN = 64, TW = 32, TB = TR / 32 * (TN / TW) * 32;

// 絶対値が 2^22 未満の整数を単精度にする。変換の命令より速い
__device__ float small(int v) { return __int_as_float(0x4B400000 + v) - 12582912.f; }

// D = A × B + D。first なら D を 0 から始める。A は 16 行 × 16、B は 16 × 8 トークン。要素の配り方は PTX の mma.m16n8k16 の表のとおり
__device__ void mma(int* d, unsigned a0, unsigned a1, unsigned b, bool first = false) {
#if __CUDA_ARCH__ >= 800
  if (first) d[0] = d[1] = d[2] = d[3] = 0;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(b));
#endif
}

template <Enc E>
struct Kind {
  static constexpr Enc FROM = original(E);
  static constexpr bool PLAIN = E == Enc::Int4, Q4 = E == Enc::Q4K;  // Row で扱わない形式
  // 整数の係数を掛ける間隔(16 要素が単位)。値だけを Tensor Core で積和し、係数は後から掛ける。0 なら係数はない
  static constexpr int STEP = PLAIN ? 0 : Q4 || FROM == Enc::Q5K || FROM == Enc::Iq1S || FROM == Enc::Iq2Xxs || FROM == Enc::Iq3Xxs || FROM == Enc::Iq3S || FROM == Enc::Iq4Xs ? 2 : 1;
  static constexpr bool MIN = Q4 || E == Enc::Q2K || E == Enc::Q5K || E == ram_form(Enc::Q2K) || E == ram_form(Enc::Q5K);
};

// 1 行の、半群 half の重みを共有メモリに置く。w は [16 要素の組][行][4 語]
template <Enc E>
__device__ void unpack(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, size_t at, int lane, int half, const unsigned* table, int r, unsigned* w, float* d, float* dmin, unsigned* mins, int* late) {
  const auto put = [&](int word, unsigned v, int s) {
    const int i = (word / 4 * TR + r) * 4 + word % 4;
    w[i] = v;
    if constexpr (Kind<E>::STEP > 0)
      if (word % (4 * Kind<E>::STEP) == 0) late[word / (4 * Kind<E>::STEP) * TR + r] = s;
  };
  if constexpr (E == Enc::Int4 || E == Enc::Q4K) {
    const uint4* c = reinterpret_cast<const uint4*>(codes) + at * 256 + lane;
    unsigned ls[2], lm[2];
    if constexpr (E == Enc::Int4) {
      const float2 f = __half22float2(reinterpret_cast<const half2*>(aux)[at * 32 + lane]);
      d[r] = f.x, dmin[r] = f.y * float(mul[at * 32 + lane]);
    } else {
      const uint4 a = reinterpret_cast<const uint4*>(aux)[at * 32 + lane];
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&a.x));
      d[r] = f.x, dmin[r] = f.y;
      ls[0] = a.y & 0x3F3F3F3F, ls[1] = (a.w & 0x0F0F0F0F) | (a.y >> 2 & 0x30303030);
      lm[0] = a.z & 0x3F3F3F3F, lm[1] = (a.w >> 4 & 0x0F0F0F0F) | (a.z >> 2 & 0x30303030);
      // 32 要素ごとの下限を、16 要素ごとに並べ直す
#pragma unroll
      for (int i = 0; i < 4; ++i) mins[r * 4 + i] = (byte_of(lm[i / 2], i % 2 * 2) | byte_of(lm[i / 2], i % 2 * 2 + 1) << 16) * 0x0101;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint4 v = c[(half * 4 + u) * 32];
      const unsigned x[4] = {v.x, v.y, v.z, v.w};
      const int e = (u >> 1) * 16 + (u & 1) * 4;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const unsigned lo = x[k] & 0x0F0F0F0F, hi = x[k] >> 4 & 0x0F0F0F0F;
        if constexpr (E == Enc::Int4) {
          w[((e + k) / 4 * TR + r) * 4 + k] = lo, w[((e + k + 8) / 4 * TR + r) * 4 + k] = hi;
        } else {
          const int p = (u >> 1) * 2;
          put(e + k, lo, byte_of(ls[half], p)), put(e + k + 8, hi, byte_of(ls[half], p + 1));
        }
      }
    }
  } else {
    using R = RowOf<E>;
    R row(codes, aux, mul, at, lane, table);
    d[r] = row.d, dmin[r] = row.dmin;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned v[8];
      int f[2];
      const int by = row.words(half * 4 + k, v, f);
      if constexpr (!R::HALVES) f[1] = f[0];
#pragma unroll
      for (int i = 0; i < 8; ++i) put(k * 8 + i, by ? minus(v[i], unsigned(by) * 0x01010101) : v[i], f[i / 4]);  // by のある形式の値は負にならない
    }
    if constexpr (R::MIN)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned b = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (E == Enc::Q5K) b |= unsigned(row.six(1, (4 * i + j) / 2)) << 8 * j;
          else b |= unsigned(row.min16(4 * i + j) & 255) << 8 * j;
        }
        mins[r * 4 + i] = b;
      }
  }
}

template <Enc E>
__global__ __launch_bounds__(TB, 2) void k_matmul_tensor(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, int rows, int G, int T, int t0, int passes, int count,
                                const int8_t* x, const float* xsum, const float* xs, float factor, float* out, int To) {
  constexpr int STEP = Kind<E>::STEP;
  constexpr bool MIN = Kind<E>::MIN, PLAIN = Kind<E>::PLAIN;
  // w は [16 要素の組][行][4 語]、sx は [16 要素の組][トークン][4 語]。1 ワープが 1 度に読む 32 語を続けて置く
  __shared__ unsigned w[8 * TR * 4], sx[8 * TN * 4];
  __shared__ unsigned mins[MIN ? TR * 4 : 1], sums[MIN ? 2 * TN * 4 : 1];  // sums は [下位、上位][トークン][16 要素ごとの和 16 個]
  __shared__ float d[TR], dmin[TR], sc[TN], ss[PLAIN ? TN : 1];
  __shared__ int late[STEP ? 8 / STEP * TR : 1];  // [係数の組][行]
  __shared__ unsigned table[GRID_WORDS<E> + 1];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int top = blockIdx.x / passes * TR, from = int(blockIdx.x) % passes * TN, valid = min(TN, count - from);
  const int wr = warp % (TR / 32) * 32, wt = warp / (TR / 32) * TW;  // このワープの、行とトークン
  if constexpr (GRID_WORDS<E> > 0)
    for (int i = tid; i < GRID_WORDS<E>; i += TB) table[i] = grid_of<E>()[i];
  const unsigned* xw = reinterpret_cast<const unsigned*>(x);
  float acc[TW];
  constexpr int SUMS = MIN ? 2 : 1;
  int s[SUMS][2 * TW / 8][4];  // [下位、上位][16 行 × 8 トークンの組]
  int part[STEP ? 2 * TW / 8 : 1][4];
#pragma unroll
  for (int j = 0; j < TW; ++j) acc[j] = 0;
  const auto clear = [&](int parts) {
#pragma unroll
    for (int p = 0; p < parts; ++p)
#pragma unroll
      for (int b = 0; b < 2 * TW / 8; ++b)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[p][b][i] = 0;
  };
  // 手元の i 番目の要素の、行とトークン
  const auto row_of = [&](int b, int i) { return wr + b / (TW / 8) * 16 + lane / 4 + i / 2 * 8; };
  const auto token_of = [&](int b, int i) { return wt + b % (TW / 8) * 8 + lane % 4 * 2 + i % 2; };
  for (int g = 0; g < G; ++g) {
    clear(1);
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      __syncthreads();
      if (tid < TR) {
        const int row = top + tid;
        if (row < rows) unpack<E>(codes, aux, mul, size_t(row / 32) * G + g, row % 32, half, table, tid, w, d, dmin, mins, late);
      } else {
        for (int i = tid - TR; i < TN * 8; i += TB - TR) {
          const int j = i / 8, k = i % 8;
          const uint4 v = j < valid ? reinterpret_cast<const uint4*>(xw + (size_t(g) * T + t0 + from + j) * 64)[half * 8 + k] : make_uint4(0, 0, 0, 0);
          reinterpret_cast<uint4*>(sx)[k * TN + j] = v;
          if constexpr (MIN) {
            const int sum = __dp4a(0x01010101, int(v.x), __dp4a(0x01010101, int(v.y), __dp4a(0x01010101, int(v.z), __dp4a(0x01010101, int(v.w), 0))));
            auto* const p = reinterpret_cast<uint8_t*>(sums) + j * 16 + half * 8 + k;
            p[0] = uint8_t(sum & 63), p[TN * 16] = uint8_t(sum >> 6);
          }
          if (k == 0 && half == 0) {
            sc[j] = j < valid ? xs[size_t(g) * T + t0 + from + j] : 0;
            if constexpr (PLAIN) ss[j] = j < valid ? xsum[size_t(g) * T + t0 + from + j] : 0;
          }
        }
      }
      __syncthreads();
#pragma unroll 2
      for (int k = 0; k < 8; ++k) {
        unsigned a[2][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i / 2][i % 2] = w[(k * TR + wr + i * 8 + lane / 4) * 4 + lane % 4];
#pragma unroll
        for (int j = 0; j < TW / 8; ++j) {
          const unsigned b = sx[(k * TN + wt + j * 8 + lane / 4) * 4 + lane % 4];
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if constexpr (STEP > 0) mma(part[r * (TW / 8) + j], a[r][0], a[r][1], b, k % STEP == 0);
            else mma(s[0][r * (TW / 8) + j], a[r][0], a[r][1], b);
          }
        }
        if constexpr (STEP > 0)
          if (k % STEP == STEP - 1) {
            int f[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) f[i] = late[k / STEP * TR + wr + i * 8 + lane / 4];
#pragma unroll
            for (int b = 0; b < 2 * TW / 8; ++b)
#pragma unroll
              for (int i = 0; i < 4; ++i) s[0][b][i] += part[b][i] * f[b / (TW / 8) * 2 + i / 2];
          }
      }
    }
    // 手元の 4 行と TW / 4 トークンの係数
    float dr[4], dm[4], st[TW / 4], sm[TW / 4];
#pragma unroll
    for (int i = 0; i < 4; ++i) dr[i] = d[wr + i * 8 + lane / 4], dm[i] = dmin[wr + i * 8 + lane / 4];
#pragma unroll
    for (int i = 0; i < TW / 4; ++i) {
      st[i] = sc[token_of(i / 2, i % 2)];
      if constexpr (PLAIN) sm[i] = ss[token_of(i / 2, i % 2)];
    }
    const auto of_row = [&](int b, int i) { return b / (TW / 8) * 2 + i / 2; };
    const auto of_token = [&](int b, int i) { return b % (TW / 8) * 2 + i % 2; };
#pragma unroll
    for (int b = 0; b < 2 * TW / 8; ++b)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = of_row(b, i), t = of_token(b, i);
        float& y = acc[b * 4 + i];
        if constexpr (PLAIN) y = fmaf(-sm[t], dm[r], fmaf(small(s[0][b][i]) * st[t], dr[r], y));
        else y = fmaf(float(s[0][b][i]) * st[t], dr[r], y);
      }
    if constexpr (MIN) {
      clear(2);
      unsigned a[2][2];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i / 2][i % 2] = mins[(wr + i * 8 + lane / 4) * 4 + lane % 4];
#pragma unroll
      for (int j = 0; j < TW / 8; ++j)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const unsigned b = sums[(p * TN + wt + j * 8 + lane / 4) * 4 + lane % 4];
#pragma unroll
          for (int r = 0; r < 2; ++r) mma(s[p][r * (TW / 8) + j], a[r][0], a[r][1], b);
        }
#pragma unroll
      for (int b = 0; b < 2 * TW / 8; ++b)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float& y = acc[b * 4 + i];
          y = fmaf(-(small(s[1][b][i] * 64 + s[0][b][i]) * st[of_token(b, i)]), dm[of_row(b, i)], y);
        }
    }
  }
#pragma unroll
  for (int b = 0; b < 2 * TW / 8; ++b)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = top + row_of(b, i), t = token_of(b, i);
      if (r < rows && t < valid) out[size_t(r) * To + from + t] = acc[b * 4 + i] * factor;
    }
}

template <Enc E>
void launch_tensor(cudaStream_t s, const Mat& m, const Act& x, const Span& t, float* out) {
  const int passes = (t.count + TN - 1) / TN;
  k_matmul_tensor<E><<<(m.rows + TR - 1) / TR * passes, TB, 0, s>>>(m.codes, m.aux, m.mul, m.rows, m.groups(), t.stride, t.first, passes, t.count, x.q, x.sum, x.scale, m.factor, out, t.out);
}
#define TENSOR(e) \
  case e: launch_tensor<e>(s, m, x, t, out); return true
#define TENSOR_OPEN(e) \
  case e: launch_tensor<ram_form(e)>(s, m, x, t, out); return true

}  // namespace
}  // namespace densil
