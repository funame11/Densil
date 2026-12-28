// Attention の計算。gpu.cu だけが読み込む。
#pragma once
#include "floats.cuh"
#include "gpu.hpp"

#include <cuda_fp16.h>

namespace densil {
namespace {

struct KvArgs {
  uint8_t *k, *v, *tk, *tv;
  float *ks, *vs, *tks, *tvs;
  int kv_heads, window;
};
// 1 ブロック = 同じ KV を使う NQ ヘッド × 続いた NT トークン。256 位置ずつ読み、softmax は途中の最大値で補正しながら進める。
// 確定した位置はブロックから、同じステップの祖先は scratch から読む。順序はどちらにあっても変わらない。
//
// NT が 2 以上なら、KV を 1 度読む間に NT トークンを計算する。まとめて読む入力のように、トークンが 1 列に並ぶときだけ使える。
// 値ごとの足す順序は NT によらないので、結果はビット単位で一致する。
//
// 内積は、スレッドを NT 組に分け、1 スレッドが 1 トークンの NT 行ずつを受け持つ。V の和は、全スレッドで全トークンの分を進める。
// ローカル層では見える範囲がトークンごとに 1 つずつずれるので、行を 8 で割った余りごとの部分和の番号も、その分だけずらす。
//
// 部分和が少なければ、1 スレッドのレジスターを 128 個までにして、2 ブロックを同時に動かす。片方が読み込みを待つ間に、もう片方が計算する。
template <bool Q8, int NQ, int HD, int NT>
__global__ __launch_bounds__(256, NT * NQ * HD <= 4096 ? 2 : 1) void k_attend(const float* qo, KvArgs c, const Batch* batch, const uint32_t* tables, int stride, const float* gate, int S, float scale, int heads, int per_kv, int T, float* out) {
  constexpr int PT = 256 / NT, W = HD / 128, FOURS = (NQ + 3) / 4;
  constexpr int AHEAD = 4;  // 先に読んでおく V の行数
  static_assert(PT % 32 == 0);
  alignas(16) __shared__ float q[NT][NQ][HD];
  __shared__ float4 sc[NT][256][FOURS];
  __shared__ float rd[NT][NQ][8], fs[NT][NQ];
  const int passes = (T + NT - 1) / NT, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int t0 = blockIdx.x % passes * NT, h0 = blockIdx.x / passes * NQ, kh = h0 / per_kv, valid = min(NT, T - t0);
  const int mine = tid / PT, first = tid % PT;  // 内積で受け持つトークンと、最初の行
  const TokenRef ref = batch->token[t0];
  const uint32_t* table = tables + size_t(ref.seq) * stride;
  const uint8_t* path = batch->path[t0 + valid - 1];  // 1 列に並ぶなら、最後のトークンの祖先が、ほかのトークンの祖先を含む
  // トークン j から見える先頭の位置と、見える数
  const auto low = [&](int j) { return c.window ? max(0, ref.pos + j - c.window + 1) : 0; };
  const auto seen = [&](int j) { return j < valid ? ref.length + ref.visible + j - low(j) : 0; };
  const auto row_of = [&](int p, bool& fresh) {
    fresh = p >= ref.length;
    return fresh ? size_t(kh) * MAX_BATCH + path[p - ref.length] : (size_t(table[p / KV_BLOCK]) * c.kv_heads + kh) * KV_BLOCK + p % KV_BLOCK;
  };
  using Raw = std::conditional_t<Q8, int, uint2>;  // 4 要素
  const auto four = [](Raw x) {
    if constexpr (Q8) {
      return floats(unsigned(x));
    } else {
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(&x.x)), b = __half22float2(*reinterpret_cast<const half2*>(&x.y));
      return make_float4(a.x, a.y, b.x, b.y);
    }
  };
  for (int i = tid; i < valid * NQ * HD; i += 256) (&q[0][0][0])[i] = qo[(size_t(t0 + i / (NQ * HD)) * heads + h0) * HD + i % (NQ * HD)] * scale;
  __syncthreads();
  float M[NQ], Z[NQ];
  float4 acc[NT * NQ * W];
#pragma unroll
  for (int h = 0; h < NQ; ++h) M[h] = -1e30f, Z[h] = 0;
#pragma unroll
  for (int a = 0; a < NT * NQ * W; ++a) acc[a] = make_float4(0, 0, 0, 0);
  const int base = low(0), lo = low(mine), n = seen(mine), rows = max(seen(0), seen(valid - 1));
  int shift[NT], count[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) shift[j] = low(j) - base, count[j] = seen(j);
  for (int b = 0; b < rows; b += 256) {
    float s[NT][NQ], ks[NT];
    const uint4* row[NT];
#pragma unroll
    for (int r = 0; r < NT; ++r) {
      const int i = b + first + r * PT;
      bool fresh;
      const size_t at = row_of(lo + (i < n ? i : 0), fresh);
      row[r] = reinterpret_cast<const uint4*>((fresh ? c.tk : c.k) + at * HD * (Q8 ? 1 : 2));
      if constexpr (Q8) ks[r] = (fresh ? c.tks : c.ks)[at];
#pragma unroll
      for (int h = 0; h < NQ; ++h) s[r][h] = 0;
    }
    constexpr int PER = Q8 ? 4 : 2;  // 16 バイトに入る、4 要素の組の数
    if (b < n)
      for (int e = 0; e < HD / 4 / PER; ++e) {
        uint4 v[NT];
#pragma unroll
        for (int r = 0; r < NT; ++r) v[r] = row[r][e];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
          float4 f[NT];
#pragma unroll
          for (int r = 0; r < NT; ++r) f[r] = four(reinterpret_cast<const Raw*>(&v[r])[k]);
#pragma unroll
          for (int h = 0; h < NQ; ++h) {
            const float4 a = *reinterpret_cast<const float4*>(&q[mine][h][(e * PER + k) * 4]);
#pragma unroll
            for (int r = 0; r < NT; ++r) s[r][h] = fmaf(f[r].w, a.w, fmaf(f[r].z, a.z, fmaf(f[r].y, a.y, fmaf(f[r].x, a.x, s[r][h]))));
          }
        }
      }
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
      float x = -1e30f;
#pragma unroll
      for (int r = 0; r < NT; ++r) {
        if constexpr (Q8) s[r][h] *= ks[r];
        if (b + first + r * PT >= n) s[r][h] = -1e30f;
        x = fmaxf(x, s[r][h]);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, o));
      if (!lane) rd[mine][h][first / 32] = x;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
      float x = M[h];
#pragma unroll
      for (int i = 0; i < PT / 32; ++i) x = fmaxf(x, rd[mine][h][i]);
      const float f = expf(M[h] - x);
      M[h] = x;
      Z[h] *= f;
      if (!first) fs[mine][h] = f;
#pragma unroll
      for (int r = 0; r < NT; ++r) s[r][h] = expf(s[r][h] - x);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NQ; ++h)
#pragma unroll
      for (int r = 0; r < NT; ++r) {
        float x = s[r][h];
        reinterpret_cast<float*>(sc[mine][first + r * PT])[h] = x;
#pragma unroll
        for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o);
        if (!lane) rd[mine][h][(first + r * PT) / 32] = x;
      }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
#pragma unroll
      for (int i = 0; i < 8; ++i) Z[h] += rd[mine][h][i];
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const float f = fs[j][h];
#pragma unroll
        for (int w = 0; w < W; ++w) {
          float4& a = acc[(j * NQ + h) * W + w];
          a.x *= f, a.y *= f, a.z *= f, a.w *= f;
        }
      }
    }
    const int end = min(256 + low(NT - 1) - base, ref.length + ref.visible + valid - 1 - base - b);  // 範囲のずれの分だけ、次の区間の行も見る
    for (int i0 = warp; i0 < end; i0 += 8 * AHEAD) {
      Raw raw[AHEAD][W];
      float vs[AHEAD];
#pragma unroll
      for (int r = 0; r < AHEAD; ++r) {
        const int i = i0 + r * 8;
        bool fresh;
        const size_t at = row_of(base + b + (i < end ? i : 0), fresh);
        const Raw* const p = reinterpret_cast<const Raw*>((fresh ? c.tv : c.v) + at * HD * (Q8 ? 1 : 2));
#pragma unroll
        for (int w = 0; w < W; ++w) raw[r][w] = p[w * 32 + lane];
        vs[r] = Q8 ? (fresh ? c.tvs : c.vs)[at] : 1;
      }
#pragma unroll
      for (int r = 0; r < AHEAD; ++r) {
        const int i = i0 + r * 8;
        if (i >= end) break;
        float4 v[W];
#pragma unroll
        for (int w = 0; w < W; ++w) v[w] = four(raw[r][w]);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int own = i - shift[j];
          if (own < 0 || own >= 256 || b + own >= count[j]) continue;
#pragma unroll
          for (int k = 0; k < FOURS; ++k) {
            const float4 weights = sc[j][own][k];
            const float x[4] = {weights.x, weights.y, weights.z, weights.w};
#pragma unroll
            for (int h = k * 4; h < NQ && h < k * 4 + 4; ++h) {
              const float y = Q8 ? x[h % 4] * vs[r] : x[h % 4];
#pragma unroll
              for (int w = 0; w < W; ++w) {
                float4& a = acc[(j * NQ + h) * W + w];
                a.x = fmaf(y, v[w].x, a.x), a.y = fmaf(y, v[w].y, a.y), a.z = fmaf(y, v[w].z, a.z), a.w = fmaf(y, v[w].w, a.w);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }
  if (!first)
#pragma unroll
    for (int h = 0; h < NQ; ++h) fs[mine][h] = Z[h];
  for (int k = 0; k < 8; ++k) {  // 8 組の部分和を順に足す
#pragma unroll
    for (int j = 0; j < NT; ++j)
      if (((warp - shift[j]) & 7) == k)
#pragma unroll
        for (int a = 0; a < NQ * W; ++a) {
          float4& to = *reinterpret_cast<float4*>(&q[j][a / W][(a % W * 32 + lane) * 4]);
          const float4 x = acc[j * NQ * W + a];
          to = k ? make_float4(to.x + x.x, to.y + x.y, to.z + x.z, to.w + x.w) : x;
        }
    __syncthreads();
  }
  for (int i = tid; i < valid * NQ * HD; i += 256) {
    const int j = i / (NQ * HD), h = i / HD % NQ;
    const size_t d = size_t((h0 + h) * HD + i % HD), o = d * T + t0 + j;
    const float v = q[j][h][i % HD] / fs[j][h];
    out[o] = gate ? v / (1.f + expf(-gate[d * S + t0 + j])) : v;
  }
}

}  // namespace
}  // namespace densil
