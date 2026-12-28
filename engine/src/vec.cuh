// 正規化、残差、INT8 化。gpu.cu だけが読み込む。
#pragma once
#include "gpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace densil {
namespace {

// ---- 正規化、残差、INT8 化。1 ブロックが 1 トークンを受け持つ ----
constexpr int VB = 512;
__device__ float block_sum(float v, float* sh) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
  __syncthreads();
  v = 0;
  for (int i = 0; i < VB / 32; ++i) v += sh[i];
  __syncthreads();
  return v;
}
// 正規化しない残差は、要素ごとに独立
__global__ void k_plus(const float* add, float scale, float after, float* h, size_t n) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) h[i] = (h[i] + add[i] * scale) * after;
}
__global__ void k_add(const float* add, const float* post, float eps, float scale, float after, float* h, int n, int T) {
  __shared__ float sh[VB / 32];
  const int t = blockIdx.x, tid = threadIdx.x;
  float s = 0;
  for (int i = tid; i < n; i += VB) {
    const float v = add[size_t(i) * T + t];
    s += v * v;
  }
  const float r = rsqrtf(block_sum(s, sh) / n + eps);
  for (int i = tid; i < n; i += VB) h[size_t(i) * T + t] = (h[size_t(i) * T + t] + add[size_t(i) * T + t] * r * post[i] * scale) * after;
}
// 結果は、行の長さ S の並びの、先頭の O トークンに書く
__global__ void k_quantize(const float* h, const float* w, float eps, int n, int T, const uint32_t* map, int O, int S, int8_t* q, float* xsum, float* xs, int* sub) {
  __shared__ float sh[VB / 32];
  const int o = blockIdx.x, t = map ? map[o] : o, tid = threadIdx.x;
  float r = 1;
  if (w) {
    float s = 0;
    for (int i = tid; i < n; i += VB) {
      const float v = h[size_t(i) * T + t];
      s += v * v;
    }
    r = rsqrtf(block_sum(s, sh) / n + eps);
  }
  const int half = tid / 256 * 8;  // 1 ブロックが 2 群を同時に進める
  for (int i = tid; i < n; i += VB) {
    const float v = h[size_t(i) * T + t] * r * (w ? w[i] : 1.f);
    const size_t dst = size_t(i / 256) * S + o;
    float m = fabsf(v);
    for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
    if (tid % 32 == 0) sh[tid / 32] = m;
    __syncthreads();
    m = 1e-20f;
    for (int k = 0; k < 8; ++k) m = fmaxf(m, sh[half + k]);
    __syncthreads();
    int s = __float2int_rn(v * (127.f / m));
    q[dst * 256 + i % 256] = int8_t(s);
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    if (tid % 32 == 0) sh[tid / 32] = float(s);
    if (sub && tid % 32 == 0) sub[dst * 8 + tid / 32 % 8] = s;
    __syncthreads();
    if (tid % 256 == 0) {
      float a = 0;
      for (int k = 0; k < 8; ++k) a += sh[half + k];
      const float c = m / 127.f;
      xs[dst] = c;
      xsum[dst] = a * c;
    }
    __syncthreads();
  }
}

// ---- トークンが多いとき ----
// 上のカーネルは [要素][トークン] の並びを縦に読むので、トークンが多いと、読んだメモリの大半を捨てることになる。
// ここでは、1 ブロックが 32 トークンを受け持ち、1 ワープが 1 度に、1 つの要素の 32 トークン分(続いた 128 バイト)を読む。
// 部分和の分け方と足す順序は上のカーネルと同じなので、結果はビット単位で一致する。
constexpr int WIDE = 32;
__host__ constexpr bool wide(int T) { return T > 2 * WIDE; }  // これより少なければ、上のカーネルのほうが速い
// 32 個の値を、ワープの中で __shfl_xor_sync により 16、8、4、2、1 の順に足すのと同じ組で足す
__device__ float fold(float (&s)[32]) {
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int r = 0; r < o; ++r) s[r] += s[r + o];
  return s[0];
}
// 続いた 32 個を 16 バイトずつ書く。スレッドごとに離れた場所へ書くので、1 つずつでは遅い
__device__ void put(float* to, const float (&x)[32]) {
#pragma unroll
  for (int k = 0; k < 8; ++k) reinterpret_cast<float4*>(to)[k] = make_float4(x[k * 4], x[k * 4 + 1], x[k * 4 + 2], x[k * 4 + 3]);
}
__device__ void put(half* to, const float (&x)[32]) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const half2 v[4] = {__floats2half2_rn(x[k * 8], x[k * 8 + 1]), __floats2half2_rn(x[k * 8 + 2], x[k * 8 + 3]), __floats2half2_rn(x[k * 8 + 4], x[k * 8 + 5]), __floats2half2_rn(x[k * 8 + 6], x[k * 8 + 7])};
    reinterpret_cast<uint4*>(to)[k] = *reinterpret_cast<const uint4*>(v);
  }
}
// 各トークンの 1 / rms。get(i) は、要素 i の値
template <class F>
__device__ float wide_norm(F get, int n, float eps, float (*sh)[32]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float s[32];  // 要素の番号を 512 で割った余り warp * 32 + r ごとの和
#pragma unroll
  for (int r = 0; r < 32; ++r) s[r] = 0;
  for (int i = warp * 32; i < n; i += VB) {
    float v[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) v[r] = get(i + r);
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] += v[r] * v[r];
  }
  sh[warp][lane] = fold(s);
  __syncthreads();
  float v = 0;
#pragma unroll
  for (int i = 0; i < VB / 32; ++i) v += sh[i][lane];
  __syncthreads();
  return rsqrtf(v / n + eps);
}
__global__ __launch_bounds__(VB) void k_add_wide(const float* add, const float* post, float eps, float scale, float after, float* h, int n, int T) {
  __shared__ float sh[VB / 32][32];
  const int t = blockIdx.x * WIDE + threadIdx.x % 32;
  const bool on = t < T;
  const float norm = wide_norm([&](int i) { return on ? add[size_t(i) * T + t] : 0.f; }, n, eps, sh);
  if (!on) return;
  for (int i = threadIdx.x / 32 * 32; i < n; i += VB) {
    float a[32], b[32], w[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) a[r] = add[size_t(i + r) * T + t], b[r] = h[size_t(i + r) * T + t], w[r] = post[i + r];
#pragma unroll
    for (int r = 0; r < 32; ++r) h[size_t(i + r) * T + t] = (b[r] + a[r] * norm * w[r] * scale) * after;
  }
}
__global__ __launch_bounds__(VB) void k_quantize_wide(const float* h, const float* w, float eps, int n, int T, const uint32_t* map, int O, int S, int8_t* q, float* xsum, float* xs, int* sub) {
  __shared__ float sh[VB / 32][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, o = blockIdx.x * WIDE + lane;
  const bool on = o < O;
  const size_t t = on ? map ? map[o] : o : 0;
  const float norm = w ? wide_norm([&](int i) { return h[size_t(i) * T + t]; }, n, eps, sh) : 1;
  const int part = warp % 8, half = warp - part;  // 1 ブロックが 2 群を同時に進める。part は、群の中の 32 要素
  for (int i = warp * 32; i < n; i += VB) {
    float v[32], m = 0;
#pragma unroll
    for (int r = 0; r < 32; ++r) v[r] = h[size_t(i + r) * T + t];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      v[r] = v[r] * norm * (w ? w[i + r] : 1.f);
      m = fmaxf(m, fabsf(v[r]));
    }
    sh[warp][lane] = m;
    __syncthreads();
    m = 1e-20f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, sh[half + k][lane]);
    __syncthreads();
    const float up = 127.f / m;
    const size_t dst = size_t(i / 256) * S + o;
    unsigned c[8];
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      c[k] = 0;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int x = __float2int_rn(v[k * 4 + r] * up);
        s += x, c[k] |= unsigned(x & 255) << r * 8;
      }
    }
    if (on) {
      uint4* const to = reinterpret_cast<uint4*>(q + dst * 256) + part * 2;
      to[0] = make_uint4(c[0], c[1], c[2], c[3]), to[1] = make_uint4(c[4], c[5], c[6], c[7]);
      if (sub) sub[dst * 8 + part] = s;
    }
    sh[warp][lane] = float(s);
    __syncthreads();
    if (!part && on) {
      float a = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) a += sh[half + k][lane];
      const float scale = m / 127.f;
      xs[dst] = scale;
      xsum[dst] = a * scale;
    }
    __syncthreads();
  }
}

}  // namespace
}  // namespace densil
