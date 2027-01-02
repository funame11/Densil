// NVIDIA GPU のカーネルと、その投入。計算の順序は docs/NUMERICS.md で決めている。
//
// 参照した資料(CUDA 13.5):
// - __dp4a(int, int, int): 符号付き 8 ビット 4 組の内積を、32 ビットに足す。
//   https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html
// - fmaf と四則演算は最近接偶数への丸めで誤差 0 ULP。expf、tanhf などは 2 ULP なので、担当によらず
//   一致させる計算には使わない。
//   https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html
// - --fmad=false で自動の縮約を止める。--ftz と --prec-div は既定のまま(非正規化数を保ち、除算は正確)。
//   https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html
// - DeviceRadixSort は安定で、+0 と -0 を同じ値として扱う(cub/device/device_radix_sort.cuh の Stability)。
#include "gpu.hpp"

#include "attend.cuh"
#include "vec.cuh"

#include "cpu.hpp"
#include "matmul.hpp"
#include "vmem.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/std/atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <deque>
#include <immintrin.h>
#include <numeric>
#include <type_traits>

namespace densil {
namespace {

void check(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  const auto s = e == cudaErrorMemoryAllocation ? DENSIL_NO_MEMORY : DENSIL_DEVICE;
  fail(s, std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x)

__device__ float exp_poly(float x) {
  x = fminf(fmaxf(x, -87.f), 87.f);
  const float n = rintf(x * 1.44269504f);
  const float r = fmaf(-n, 1.42860677e-6f, fmaf(-n, 0.693145752f, x));
  float p = 1.f / 720;
  p = fmaf(p, r, 1.f / 120);
  p = fmaf(p, r, 1.f / 24);
  p = fmaf(p, r, 1.f / 6);
  p = fmaf(p, r, .5f);
  p = fmaf(p, r, 1.f);
  p = fmaf(p, r, 1.f);
  return p * __int_as_float((int(n) + 127) << 23);
}
// どちらも x / (1 + e^-y)。SiLU では y = x、GELU では (1 + tanh(z)) / 2 = 1 / (1 + e^-2z) を使って y を決める
template <bool GELU>
__global__ void k_activate(const float* g, const float* u, float* p, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float x = g[i], y = GELU ? x * fmaf(x * x, GELU_CUBIC, GELU_LINEAR) : x;
    p[i] = x / (1.f + exp_poly(-y)) * u[i];
  }
}
__global__ void k_copy(const int* a, int* b, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b[i] = a[i];
}
__global__ void k_signal(volatile int* f, int v) { *f = v; }
// f が v になるまで回り続ける。上限に達したら終わる(Windows は、2 秒を超える計算を打ち切る)。
__global__ void k_hold(int* f, int v) {
  const cuda::atomic_ref<int, cuda::thread_scope_system> flag(*f);
  for (int i = 0; i < 100'000 && flag.load(cuda::memory_order_relaxed) != v; ++i)
    for (const long long t = clock64(); clock64() - t < 1000;) {}
}

// ---- Attention ----
// 1 ブロック = 1 ヘッド × 1 トークン。QK-norm、RoPE(ローカル層だけ)、KV への書き込みを行う。HD はヘッドの次元。
template <int HD>
__device__ void store_q8(float x, int8_t* q, float* scale, float* sh) {
  float m = fabsf(x);
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = m;
  __syncthreads();
  m = 1e-20f;
  for (int i = 0; i < HD / 32; ++i) m = fmaxf(m, sh[i]);
  __syncthreads();
  q[threadIdx.x] = int8_t(__float2int_rn(x * (127.f / m)));
  if (threadIdx.x == 0) *scale = m / 127.f;
}
// 全ヘッドの二乗平均。最初の T ブロックが Q、残りが K
__global__ void k_squares(const float* in, const float* bias, int qn, int kn, int T, int S, float* out) {
  __shared__ float sh[VB / 32];
  const int t = blockIdx.x % T, k = blockIdx.x / T, n = k ? kn : qn, at = k ? qn : 0;
  float s = 0;
  for (int i = threadIdx.x; i < n; i += VB) {
    const float v = in[size_t(at + i) * S + t] + (bias ? bias[at + i] : 0.f);
    s += v * v;
  }
  s = block_sum(s, sh) / n;
  if (!threadIdx.x) out[k * T + t] = s;
}
// 構造によって加わる処理。ないものは空
struct QkvExtra {
  const float *bias, *squares, *temp;
  bool v_norm;
};
// 1 ヘッドの二乗和。1 スレッドが 1 要素を持つ
template <int HD>
__device__ float head_sum(float e, float* sh) {
  for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(~0u, e, o);
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = e;
  __syncthreads();
  e = sh[0];
  for (int i = 1; i < HD / 32; ++i) e += sh[i];
  __syncthreads();
  return e;
}
template <bool Q8, int HD>
__global__ void k_qkv(const float* in, const float* qn, const float* kn, float eps, const float2* rope, int rope_dims, bool halves, QkvExtra more, KvArgs c, int heads, int T, int S, float* q) {
  __shared__ float s[HD], sh[HD / 32];
  const int d = threadIdx.x, t = blockIdx.x % T, h = blockIdx.x / T;
  const bool isq = h < heads;
  // Q、K、V は縦に並ぶので、K のヘッドは Q の続きの番号になる
  float x = in[size_t(h * HD + d) * S + t];
  if (more.bias) x += more.bias[h * HD + d];
  if (qn || kn) {
    const float e = head_sum<HD>(x * x, sh);
    if (more.squares) x *= rsqrtf(more.squares[(isq ? 0 : T) + t] + eps) * (isq ? qn[h * HD + d] : kn[(h - heads) * HD + d]);
    else x *= rsqrtf(e / HD + eps) * (isq ? qn[d] : kn[d]);
  }
  s[d] = x;
  __syncthreads();
  if (rope && d < rope_dims) {
    const int half = rope_dims / 2, gap = halves ? half : 1;  // gap は、組になる要素までの間隔
    const float2 r = rope[t * half + (halves ? d % half : d / 2)];
    x = d & gap ? s[d - gap] * r.y + x * r.x : x * r.x - s[d + gap] * r.y;
  }
  if (isq) {
    q[(size_t(t) * heads + h) * HD + d] = more.temp ? x * more.temp[t] : x;
    return;
  }
  const int kh = h - heads;
  float v = in[size_t((h + c.kv_heads) * HD + d) * S + t];
  if (more.bias) v += more.bias[(h + c.kv_heads) * HD + d];
  if (more.v_norm) v *= rsqrtf(head_sum<HD>(v * v, sh) / HD + eps);
  const size_t at = size_t(kh) * MAX_BATCH + t;
  if constexpr (Q8) {
    store_q8<HD>(x, reinterpret_cast<int8_t*>(c.tk) + at * HD, c.tks + at, sh);
    __syncthreads();
    store_q8<HD>(v, reinterpret_cast<int8_t*>(c.tv) + at * HD, c.tvs + at, sh);
  } else {
    reinterpret_cast<half*>(c.tk)[at * HD + d] = __float2half(x);
    reinterpret_cast<half*>(c.tv)[at * HD + d] = __float2half(v);
  }
}
// 同じ計算を、1 ブロックが 1 ヘッド × 32 トークンについて行う。1 ワープは、32 要素を順に進める
template <bool Q8, int HD>
__global__ void k_qkv_wide(const float* in, const float* qn, const float* kn, float eps, const float2* rope, int rope_dims, bool halves, QkvExtra more, KvArgs c, int heads, int T, int S, float* q) {
  __shared__ float s[HD][32], sh[HD / 32][32];
  const int passes = (T + WIDE - 1) / WIDE, warp = threadIdx.x / 32, lane = threadIdx.x % 32, t = blockIdx.x % passes * WIDE + lane, h = blockIdx.x / passes, first = warp * 32;
  const bool on = t < T, isq = h < heads;
  // 1 ヘッドの二乗和。head_sum と同じ順に足す
  const auto sum = [&](const float (&x)[32]) {
    float e[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) e[r] = x[r] * x[r];
    sh[warp][lane] = fold(e);
    __syncthreads();
    float v = 0;
#pragma unroll
    for (int i = 0; i < HD / 32; ++i) v += sh[i][lane];
    __syncthreads();
    return v;
  };
  const auto load = [&](int row, float (&x)[32]) {
#pragma unroll
    for (int r = 0; r < 32; ++r) x[r] = on ? in[size_t(row * HD + first + r) * S + t] : 0;
    if (more.bias)
#pragma unroll
      for (int r = 0; r < 32; ++r) x[r] += more.bias[row * HD + first + r];
  };
  // KV の 1 行の、このワープの 32 要素を書く
  const auto store = [&](const float (&x)[32], uint8_t* to, float* scale) {
    const size_t at = size_t(h - heads) * MAX_BATCH + t;
    if constexpr (Q8) {
      float m = 0;
#pragma unroll
      for (int r = 0; r < 32; ++r) m = fmaxf(m, fabsf(x[r]));
      sh[warp][lane] = m;
      __syncthreads();
      m = 1e-20f;
#pragma unroll
      for (int i = 0; i < HD / 32; ++i) m = fmaxf(m, sh[i][lane]);
      __syncthreads();
      if (!on) return;
      const float up = 127.f / m;
      unsigned v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[k] = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) v[k] |= unsigned(__float2int_rn(x[k * 4 + r] * up) & 255) << r * 8;
      }
      uint4* const row = reinterpret_cast<uint4*>(to + at * HD) + first / 16;
      row[0] = make_uint4(v[0], v[1], v[2], v[3]), row[1] = make_uint4(v[4], v[5], v[6], v[7]);
      if (!warp) scale[at] = m / 127.f;
    } else if (on) {
      put(reinterpret_cast<half*>(to) + at * HD + first, x);
    }
  };
  float x[32];
  load(h, x);
  if (qn || kn) {
    const float e = sum(x);
    const float norm = more.squares ? rsqrtf(more.squares[(isq ? 0 : T) + (on ? t : 0)] + eps) : rsqrtf(e / HD + eps);
    const float* const w = (isq ? qn : kn) + (more.squares ? (isq ? h : h - heads) * HD : 0);
#pragma unroll
    for (int r = 0; r < 32; ++r) x[r] *= norm * w[first + r];
  }
#pragma unroll
  for (int r = 0; r < 32; ++r) s[first + r][lane] = x[r];
  __syncthreads();
  if (rope && on) {
    const int half = rope_dims / 2, gap = halves ? half : 1;  // gap は、組になる要素までの間隔
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      const int d = first + r;
      if (d >= rope_dims) continue;
      const float2 a = rope[t * half + (halves ? d % half : d / 2)];
      x[r] = d & gap ? s[d - gap][lane] * a.y + x[r] * a.x : x[r] * a.x - s[d + gap][lane] * a.y;
    }
  }
  if (isq) {
    if (!on) return;
    if (more.temp)
#pragma unroll
      for (int r = 0; r < 32; ++r) x[r] *= more.temp[t];
    put(q + (size_t(t) * heads + h) * HD + first, x);
    return;
  }
  store(x, c.tk, c.tks);
  __syncthreads();
  load(h + c.kv_heads, x);
  if (more.v_norm) {
    const float norm = rsqrtf(sum(x) / HD + eps);
#pragma unroll
    for (int r = 0; r < 32; ++r) x[r] *= norm;
  }
  store(x, c.tv, c.tvs);
}
// 1 ブロック = 層 × KV ヘッド × トークン。
template <bool Q8, int HD>
__global__ void k_kv_store(KvArgs c, size_t layer_rows, const TokenRef* token, const uint32_t* table, int stride, const uint32_t* src, int n) {
  const int d = threadIdx.x, i = blockIdx.x % n, h = blockIdx.x / n % c.kv_heads, l = blockIdx.x / n / c.kv_heads;
  const int p = token[i].pos;
  const uint32_t b = table[size_t(token[i].seq) * stride + p / KV_BLOCK];
  if (b == DENSIL_NONE) return;
  const size_t from = (size_t(l) * c.kv_heads + h) * MAX_BATCH + src[i], to = l * layer_rows + (size_t(b) * c.kv_heads + h) * KV_BLOCK + p % KV_BLOCK;
  using E = std::conditional_t<Q8, int, int2>;  // 1 スレッドが 4 要素
  reinterpret_cast<E*>(c.k + to * HD * (Q8 ? 1 : 2))[d] = reinterpret_cast<const E*>(c.tk + from * HD * (Q8 ? 1 : 2))[d];
  reinterpret_cast<E*>(c.v + to * HD * (Q8 ? 1 : 2))[d] = reinterpret_cast<const E*>(c.tv + from * HD * (Q8 ? 1 : 2))[d];
  if (Q8 && !d) c.ks[to] = c.tks[from], c.vs[to] = c.tvs[from];
}

// 層ごとに離れた bytes バイトずつを写す。分けて割り当てた領域をまたぐコピーは、cudaMemcpy2D では断られる。
__global__ void k_copy_layers(uint8_t* to, size_t to_stride, const uint8_t* from, size_t from_stride, size_t bytes, int layers) {
  const size_t each = bytes / sizeof(uint4), all = each * layers;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < all; i += size_t(gridDim.x) * blockDim.x) {
    const size_t l = i / each, k = i % each;
    reinterpret_cast<uint4*>(to + l * to_stride)[k] = reinterpret_cast<const uint4*>(from + l * from_stride)[k];
  }
}

// ---- 線形 Attention(Gated DeltaNet)----
// ヘッドごとに 128 × 128 の行列 S を持ち、トークンごとに次を行う。S の列(V の要素)は互いに独立。
//   S = S * g、δ = (v - Sᵀk) * β、S = S + k δᵀ、出力 = Sᵀq
constexpr int LD = HEAD_DIM;
struct LinearArgs {
  const uint8_t* slots;
  size_t slot, matrix;  // 1 枠の大きさと、層の中で畳み込みの入力が始まる位置
  half *tc, *tk, *td;
  float *tg, *q, *v;
  int heads, keys, kernel, channels;
};
// 1 ブロック = 128 チャンネル × 1 トークン。畳み込みと SiLU。Q と K は長さを 1 にする
__global__ void k_linear_conv(LinearArgs a, const float* conv, float eps, const Batch* batch, const float* in, int T, int S) {
  __shared__ float sh[4];
  const int d = threadIdx.x, t = blockIdx.x % T, c = blockIdx.x / T, ch = c * LD + d, K = a.kernel;
  const TokenRef ref = batch->token[t];
  const half* hist = reinterpret_cast<const half*>(a.slots + batch->state[ref.seq] * a.slot + a.matrix) + size_t(ch) * (K - 1);
  a.tc[size_t(t) * a.channels + ch] = __float2half(in[size_t(ch) * S + t]);
  float s = 0;
  for (int j = 0; j < K; ++j) {
    // いまから back 個前の入力。同じステップの祖先か、確定した列の最後の部分
    const int back = K - 1 - j, own = ref.visible - 1 - back;
    const half x = own >= 0 ? __float2half(in[size_t(ch) * S + batch->path[t][own]]) : hist[K - 1 + own];
    s = fmaf(conv[size_t(ch) * K + j], __half2float(x), s);
  }
  float x = s / (1.f + expf(-s));
  if (c >= 2 * a.keys) {
    a.v[(size_t(t) * a.heads + c - 2 * a.keys) * LD + d] = x;
    return;
  }
  float e = x * x;
  for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(~0u, e, o);
  if (d % 32 == 0) sh[d / 32] = e;
  __syncthreads();
  x *= rsqrtf(sh[0] + sh[1] + sh[2] + sh[3] + eps);
  if (c < a.keys) a.q[(size_t(t) * a.keys + c) * LD + d] = x * 0.08838834764f;  // 1 / sqrt(128)
  else a.tk[(size_t(t) * a.keys + c - a.keys) * LD + d] = __float2half(x);
}
// 同じ計算を、1 ブロックが 32 トークンについて行う。1 ワープは、32 チャンネルを順に進める
__global__ void k_linear_conv_wide(LinearArgs a, const float* conv, float eps, const Batch* batch, const float* in, int T, int S) {
  __shared__ float sh[4][32];
  const int passes = (T + WIDE - 1) / WIDE, warp = threadIdx.x / 32, lane = threadIdx.x % 32, t = blockIdx.x % passes * WIDE + lane, c = blockIdx.x / passes, first = c * LD + warp * 32, K = a.kernel;
  const bool on = t < T;
  const TokenRef ref = batch->token[on ? t : 0];
  const half* const hist = reinterpret_cast<const half*>(a.slots + batch->state[ref.seq] * a.slot + a.matrix) + size_t(first) * (K - 1);
  float x[32];
#pragma unroll
  for (int r = 0; r < 32; ++r) x[r] = 0;
  if (on)
    for (int j = 0; j < K; ++j) {
      const int back = K - 1 - j, own = ref.visible - 1 - back, from = own >= 0 ? batch->path[t][own] : 0;
      float v[32];
#pragma unroll
      for (int r = 0; r < 32; ++r) v[r] = own >= 0 ? in[size_t(first + r) * S + from] : __half2float(hist[r * (K - 1) + K - 1 + own]);
      if (!back) put(a.tc + size_t(t) * a.channels + first, v);  // いまの入力
#pragma unroll
      for (int r = 0; r < 32; ++r) x[r] = fmaf(conv[size_t(first + r) * K + j], __half2float(__float2half(v[r])), x[r]);
    }
#pragma unroll
  for (int r = 0; r < 32; ++r) x[r] = x[r] / (1.f + expf(-x[r]));
  if (c >= 2 * a.keys) {
    if (on) put(a.v + (size_t(t) * a.heads + c - 2 * a.keys) * LD + warp * 32, x);
    return;
  }
  float e[32];
#pragma unroll
  for (int r = 0; r < 32; ++r) e[r] = x[r] * x[r];
  sh[warp][lane] = fold(e);
  __syncthreads();
  if (!on) return;
  const float norm = rsqrtf(sh[0][lane] + sh[1][lane] + sh[2][lane] + sh[3][lane] + eps);
#pragma unroll
  for (int r = 0; r < 32; ++r) x[r] = c < a.keys ? x[r] * norm * 0.08838834764f : x[r] * norm;  // 1 / sqrt(128)
  if (c < a.keys) put(a.q + (size_t(t) * a.keys + c) * LD + warp * 32, x);
  else put(a.tk + (size_t(t) * a.keys + c - a.keys) * LD + warp * 32, x);
}
// S の 8 列分。1 warp が受け持ち、1 スレッドは各列の 4 要素を持つ。16 warp で 1 ヘッドになる
constexpr int LW = 16, LC = LD / LW;
struct Columns {
  float4 s[LC];
  __device__ void load(const float4* p) {
#pragma unroll
    for (int c = 0; c < LC; ++c) s[c] = p[(threadIdx.x / 32 * LC + c) * 32 + threadIdx.x % 32];
  }
  __device__ void store(float4* p) const {
#pragma unroll
    for (int c = 0; c < LC; ++c) p[(threadIdx.x / 32 * LC + c) * 32 + threadIdx.x % 32] = s[c];
  }
  __device__ void scale(float g) {
#pragma unroll
    for (int c = 0; c < LC; ++c) s[c].x *= g, s[c].y *= g, s[c].z *= g, s[c].w *= g;
  }
  // 8 列それぞれの内積を一緒に求める。ワープの中で、隔たりが 16、8、4、2、1 のスレッドの順に足す。
  // 途中から列を半分ずつ受け持つので、1 列ずつ求めるより通信がずっと少ない。戻り値は、列 lane / 4 の値
  __device__ float dots(float4 k) const {
    static_assert(LC == 8);
    const int lane = threadIdx.x % 32;
    float r[LC];
#pragma unroll
    for (int c = 0; c < LC; ++c) r[c] = fmaf(s[c].w, k.w, fmaf(s[c].z, k.z, fmaf(s[c].y, k.y, s[c].x * k.x)));
#pragma unroll
    for (int o = 16, n = LC / 2; n; o >>= 1, n >>= 1) {
      const bool up = lane & o;
#pragma unroll
      for (int c = 0; c < n; ++c) r[c] = (up ? r[c + n] : r[c]) + __shfl_xor_sync(~0u, up ? r[c] : r[c + n], o);
    }
    r[0] += __shfl_xor_sync(~0u, r[0], 2);
    return r[0] + __shfl_xor_sync(~0u, r[0], 1);
  }
  __device__ void add(int c, float4 k, float d) { s[c] = make_float4(fmaf(k.x, d, s[c].x), fmaf(k.y, d, s[c].y), fmaf(k.z, d, s[c].z), fmaf(k.w, d, s[c].w)); }
};
__device__ float4 load_key(const half* k) {
  const half2* p = reinterpret_cast<const half2*>(k) + threadIdx.x % 32 * 2;
  const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}
// scratch にあるトークン t の更新を、もう一度行う。最初に計算したときと同じ値になる
__device__ void replay(Columns& s, const LinearArgs& a, int h, int t) {
  s.scale(a.tg[size_t(t) * a.heads + h]);
  const float4 k = load_key(a.tk + (size_t(t) * a.keys + h % a.keys) * LD);
#pragma unroll
  for (int c = 0; c < LC; ++c) s.add(c, k, __half2float(a.td[(size_t(t) * a.heads + h) * LD + threadIdx.x / 32 * LC + c]));
}
// 1 ブロック = 1 ヘッド × 1 系列。系列のトークンを順に進める。
// keep なら、最後のトークンまで進めた S を記録する。候補の枝がないときだけ使え、k_linear_commit と同じ値になる
// ヘッドの数は演算器群の数より多い。1 スレッドのレジスターを 64 個までにして、2 ヘッドを同時に動かす
__global__ __launch_bounds__(LW * 32, 2) void k_linear(LinearArgs a, const float* decay, const float* bias, const float* norm, float eps, const Batch* batch, const float* gate, int S, const float* ctl, int C, int T, float* out, bool keep) {
  __shared__ float sh[2][LW];  // 続くトークンで交互に使い、ほかのワープが読み終わるのを待たずに書く
  const int h = blockIdx.x % a.heads, seq = blockIdx.x / a.heads, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float4* base = reinterpret_cast<float4*>(const_cast<uint8_t*>(a.slots) + batch->state[seq] * a.slot) + size_t(h) * LD * (LD / 4);
  Columns s;
  int at = -2, side = 0;  // at は、s が表す位置。-1 は確定した列の終わり
  for (int t = 0; t < T; ++t) {
    const TokenRef ref = batch->token[t];
    if (ref.seq != seq) continue;
    const int depth = ref.visible - 1, parent = depth ? batch->path[t][depth - 1] : -1;
    if (parent != at) {
      s.load(base);
      for (int i = 0; i < depth; ++i) replay(s, a, h, batch->path[t][i]);
    }
    const float beta = 1.f / (1.f + expf(-ctl[size_t(h) * C + t])), x = ctl[size_t(a.heads + h) * C + t] + bias[h];
    const float g = expf(decay[h] * (x > 0 ? x + log1pf(expf(-x)) : log1pf(expf(x))));
    if (!threadIdx.x) a.tg[size_t(t) * a.heads + h] = g;
    const float4 k = load_key(a.tk + (size_t(t) * a.keys + h % a.keys) * LD);
    const float4 q = reinterpret_cast<const float4*>(a.q + (size_t(t) * a.keys + h % a.keys) * LD)[lane];
    const size_t row = (size_t(t) * a.heads + h) * LD + warp * LC;
    s.scale(g);
    const half mine = __float2half((a.v[row + lane / 4] - s.dots(k)) * beta);
    if (lane % 4 == 0) a.td[row + lane / 4] = mine;
    const float delta = __half2float(mine);
#pragma unroll
    for (int c = 0; c < LC; ++c) s.add(c, k, __shfl_sync(~0u, delta, c * 4));
    const float o = s.dots(q);
    float e = 0;
#pragma unroll
    for (int c = 0; c < LC; ++c) {
      const float v = __shfl_sync(~0u, o, c * 4);
      e += v * v;
    }
    side ^= 1;
    if (!lane) sh[side][warp] = e;
    __syncthreads();
    e = 0;
#pragma unroll
    for (int i = 0; i < LW; ++i) e += sh[side][i];
    const float r = rsqrtf(e / LD + eps);
    if (lane % 4 == 0) {
      const int c = warp * LC + lane / 4;
      const float u = gate[size_t(h * LD + c) * S + t];
      out[size_t(h * LD + c) * T + t] = o * r * norm[c] * (u / (1.f + expf(-u)));
    }
    at = t;
  }
  if (keep && at >= 0) s.store(base);
}
// 1 ブロック = 1 ヘッド × 1 層
__global__ void k_linear_commit(LinearArgs a, size_t layer, uint8_t* slot, const uint32_t* src, int n) {
  const int h = blockIdx.x % a.heads, l = blockIdx.x / a.heads;
  const size_t skip = size_t(l) * MAX_BATCH;
  a.tk += skip * a.keys * LD, a.td += skip * a.heads * LD, a.tg += skip * a.heads;
  float4* p = reinterpret_cast<float4*>(slot + l * layer) + size_t(h) * LD * (LD / 4);
  Columns s;
  s.load(p);
  for (int i = 0; i < n; ++i) replay(s, a, h, int(src[i]));
  s.store(p);
}
__global__ void k_linear_shift(LinearArgs a, size_t layer, uint8_t* slot, const uint32_t* src, int n, int layers) {
  const int H = a.kernel - 1;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < layers * a.channels; i += gridDim.x * blockDim.x) {
    const int l = i / a.channels, ch = i % a.channels;
    half* hist = reinterpret_cast<half*>(slot + l * layer + a.matrix) + size_t(ch) * H;
    // 前から順に詰めるので、まだ読んでいない値を上書きしない
    for (int j = 0; j < H; ++j) hist[j] = n + j < H ? hist[n + j] : a.tc[(size_t(l) * MAX_BATCH + src[n + j - H]) * a.channels + ch];
  }
}

// ---- ドラフター ----
__global__ void k_gather(const float* x, int n, int T, const uint8_t* slots, size_t slot, const uint32_t* from, int O, float* out) {
  const uint32_t t = from[blockIdx.x];
  const float* tail = reinterpret_cast<const float*>(slots + slot * (t & ~Gpu::IN_SLOT));
  for (int i = threadIdx.x; i < n; i += VB) out[size_t(i) * O + blockIdx.x] = t & Gpu::IN_SLOT ? tail[i] : x[size_t(i) * T + t];
}
__global__ void k_keep(const float* x, int n, int T, int t, float* out) {
  for (int i = threadIdx.x; i < n; i += VB) out[i] = x[size_t(i) * T + t];
}
__global__ void k_normalize(const float* x, const float* w, float eps, int n, int T, float* out, int To) {
  __shared__ float sh[VB / 32];
  const int t = blockIdx.x, tid = threadIdx.x;
  float s = 0;
  for (int i = tid; i < n; i += VB) {
    const float v = x[size_t(i) * T + t];
    s += v * v;
  }
  const float r = rsqrtf(block_sum(s, sh) / n + eps);
  for (int i = tid; i < n; i += VB) out[size_t(i) * To + t] = x[size_t(i) * T + t] * r * w[i];
}
// 1 ブロックが 4 行 × 16 トークンを受け持ち、列を 256 スレッドで分ける。
constexpr int BR = 4, BT = 16;
__global__ void k_bf16(const uint16_t* m, int rows, int cols, const float* x, int T, float* out) {
  __shared__ float sh[8];
  const int tid = threadIdx.x, r0 = blockIdx.x / ((T + BT - 1) / BT) * BR, t0 = blockIdx.x % ((T + BT - 1) / BT) * BT;
  float acc[BR][BT];
#pragma unroll
  for (int r = 0; r < BR; ++r)
#pragma unroll
    for (int j = 0; j < BT; ++j) acc[r][j] = 0;
  const int valid = min(BT, T - t0);
  for (int i = tid; i < cols; i += 256) {
    float w[BR];
#pragma unroll
    for (int r = 0; r < BR; ++r) w[r] = r0 + r < rows ? __uint_as_float(unsigned(m[size_t(r0 + r) * cols + i]) << 16) : 0;
#pragma unroll
    for (int j = 0; j < BT; ++j) {
      const float v = j < valid ? x[size_t(i) * T + t0 + j] : 0;
#pragma unroll
      for (int r = 0; r < BR; ++r) acc[r][j] = fmaf(w[r], v, acc[r][j]);
    }
  }
  for (int r = 0; r < BR && r0 + r < rows; ++r)
    for (int j = 0; j < valid; ++j) {
      float v = acc[r][j];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (tid % 32 == 0) sh[tid / 32] = v;
      __syncthreads();
      if (!tid) out[size_t(r0 + r) * T + t0 + j] = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
      __syncthreads();
    }
}
__global__ void k_convolve(const float* x, const float* dyn, const float* base, int kernel, int group, int block, int n, int T, float* out, bool add) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n * T; e += gridDim.x * blockDim.x) {
    const int i = e / T, t = e % T;
    float s = 0;
    for (int tap = 0; tap < kernel && tap <= t % block; ++tap) s = fmaf(base[size_t(tap) * n + i] + dyn[size_t(tap * (n / group) + i / group) * T + t], x[e - tap], s);
    out[e] = add ? out[e] + s : s;
  }
}

// ---- 上位 k 個 ----
// 値と番号を、大きいほど順位が高い 1 つの整数にまとめる。同じ値なら番号の小さいほうが上。0 は候補がない印。
using Key = unsigned long long;
__device__ Key make_key(float v, int id) {
  const unsigned u = __float_as_uint(v + 0.f);
  return Key(u >> 31 ? ~u : u | 0x80000000u) << 32 | (0xFFFFFFFFu - unsigned(id));
}
__device__ float key_value(Key k) {
  const unsigned u = unsigned(k >> 32);
  return __uint_as_float(u >> 31 ? u ^ 0x80000000u : ~u);
}
__device__ uint32_t key_id(Key k) { return 0xFFFFFFFFu - unsigned(k); }
constexpr int TOP_SEG = 4096, TOP_MAX = 64;
__host__ __device__ int top_segments(int V) { return (V + TOP_SEG - 1) / TOP_SEG; }
// 256 スレッドで、get(0) から get(n - 1) の上位 k 個を順に取り出す。
template <class F>
__device__ void take_top(F get, int n, int k, Key* sh, Key* out) {
  const int tid = threadIdx.x;
  Key last = ~Key(0), mine = ~Key(0);
  for (int r = 0; r < k; ++r) {
    if (mine >= last) {  // 自分の候補が選ばれたときだけ、次を探す
      mine = 0;
      for (int i = tid; i < n; i += 256) {
        const Key c = get(i);
        if (c < last && c > mine) mine = c;
      }
    }
    Key m = mine;
    for (int o = 16; o; o >>= 1) {
      const Key c = __shfl_xor_sync(~0u, m, o);
      if (c > m) m = c;
    }
    if (tid % 32 == 0) sh[tid / 32] = m;
    __syncthreads();
    for (int i = 0; i < 8; ++i)
      if (sh[i] > m) m = sh[i];
    __syncthreads();
    if (!tid) out[r] = m;
    last = m;
    if (!m) {
      if (!tid)
        for (int i = r + 1; i < k; ++i) out[i] = 0;
      return;
    }
  }
}

// ---- 出力ヘッドの後処理とサンプリング ----
struct Pick {
  float top;                // マスク適用前の最大のロジット
  float best;               // 許可された中での最大
  int id;                   // その番号。なければ -1
  unsigned long long sum;   // Σ fixed(exp(l - top))
};
constexpr int SEG = 64;
__device__ unsigned long long fixed(float x) { return static_cast<unsigned long long>(double(expf(x)) * 1099511627776.0); }
__device__ bool allowed(const uint32_t* mask, int i) { return !mask || (mask[i / 32] >> (i % 32) & 1); }
__device__ const uint32_t* mask_of(const uint32_t* masks, const Draw* d, int V) { return d->mask == DENSIL_NONE ? nullptr : masks + size_t(d->mask) * ((V + 31) / 32); }

__global__ void k_top_segment(const float* logits, int V, int k, const uint32_t* masks, const Draw* draws, Key* out) {
  __shared__ float v[TOP_SEG];
  __shared__ Key sh[8];
  const int S = top_segments(V), o = blockIdx.x / S, r0 = blockIdx.x % S * TOP_SEG, n = min(TOP_SEG, V - r0);
  const uint32_t* mask = draws ? mask_of(masks, draws + o, V) : nullptr;
  for (int i = threadIdx.x; i < n; i += 256) v[i] = allowed(mask, r0 + i) ? logits[size_t(o) * V + r0 + i] : NAN;
  __syncthreads();
  take_top([&](int i) { return v[i] != v[i] ? 0 : make_key(v[i], r0 + i); }, n, k, sh, out + size_t(blockIdx.x) * k);
}
__global__ void k_top_merge(const Key* in, int S, int k, Key* out) {
  __shared__ Key v[TOP_SEG], sh[8];
  const int n = S * k;
  for (int i = threadIdx.x; i < n; i += 256) v[i] = in[size_t(blockIdx.x) * n + i];
  __syncthreads();
  take_top([&](int i) { return v[i]; }, n, k, sh, out + size_t(blockIdx.x) * k);
}
__global__ void k_top_split(const Key* in, int n, uint32_t* ids, float* values) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) ids[i] = key_id(in[i]), values[i] = key_value(in[i]);
}

__global__ void k_logits(const float* raw, int V, int O, float scale, float cap, float* out) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
    for (int o = 0; o < O; ++o) {
      const float v = raw[size_t(i) * O + o] * scale;
      out[size_t(o) * V + i] = cap > 0 ? cap * tanhf(v / cap) : v;
    }
}
// 1 ブロック = 1 出力 × 語彙の 1/64。
__global__ void k_best(const float* logits, int V, const uint32_t* masks, const Draw* draws, float* top, float* best, int* id) {
  __shared__ float sb[256], st[256];
  __shared__ int si[256];
  const int o = blockIdx.x / SEG, seg = (V + SEG - 1) / SEG, r0 = blockIdx.x % SEG * seg, r1 = min(V, r0 + seg), tid = threadIdx.x;
  const uint32_t* mask = mask_of(masks, draws + o, V);
  float t = -INFINITY, b = -INFINITY;
  int a = -1;
  for (int i = r0 + tid; i < r1; i += 256) {
    const float l = logits[size_t(o) * V + i];
    t = fmaxf(t, l);
    if (allowed(mask, i) && (a < 0 || l > b)) b = l, a = i;
  }
  st[tid] = t;
  sb[tid] = b;
  si[tid] = a;
  __syncthreads();
  if (tid) return;
  for (int i = 1; i < 256; ++i) {
    t = fmaxf(t, st[i]);
    if (si[i] >= 0 && (a < 0 || sb[i] > b || (sb[i] == b && si[i] < a))) b = sb[i], a = si[i];
  }
  top[blockIdx.x] = t;
  best[blockIdx.x] = b;
  id[blockIdx.x] = a;
}
__global__ void k_pick(const float* top, const float* best, const int* id, Pick* p) {
  const int o = blockIdx.x * SEG;
  float t = -INFINITY, b = -INFINITY;
  int a = -1;
  for (int i = o; i < o + SEG; ++i) {
    t = fmaxf(t, top[i]);
    if (id[i] >= 0 && (a < 0 || best[i] > b)) b = best[i], a = id[i];
  }
  p[blockIdx.x] = {t, b, a, 0};
}
__global__ void k_sum(const float* logits, int V, Pick* p) {
  const int o = blockIdx.x / SEG, seg = (V + SEG - 1) / SEG, r0 = blockIdx.x % SEG * seg, r1 = min(V, r0 + seg);
  unsigned long long s = 0;
  for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x) s += fixed(logits[size_t(o) * V + i] - p[o].top);
  atomicAdd(&p[o].sum, s);
}
__global__ void k_emit(const float* logits, int V, const Pick* p, const int* token, densil_output* out) {
  const int o = blockIdx.x, id = token[o];
  out[o].token = uint32_t(id);
  out[o].logprob = id < 0 ? 0.f : float(double(logits[size_t(o) * V + id]) - p[o].top - log(double(p[o].sum) / 1099511627776.0));
}
__global__ void k_keys(const float* logits, int V, const uint32_t* mask, float* key, int* id) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
    key[i] = allowed(mask, i) ? logits[i] : -INFINITY;
    id[i] = i;
  }
}
// 整列した候補の先頭 n 個の重み。n は GPU 上で決まる。
__global__ void k_weights(const float* key, int V, const int* n, float temperature, unsigned long long* w) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
    w[i] = i < *n && key[i] > -INFINITY ? fixed((key[i] - key[0]) / temperature) : 0;
}
// pred が初めて真になる位置。pred は途中から真になり続けること。
template <class F>
__device__ int first(int n, F pred) {
  int lo = 0;
  while (lo < n) {
    const int m = lo + (n - lo) / 2;
    if (pred(m)) n = m;
    else lo = m + 1;
  }
  return lo;
}
__global__ void k_cut(const float* key, const unsigned long long* cum, float top_p, float min_p, int* n) {
  int k = *n;
  if (top_p < 1) {
    const double need = double(top_p) * double(cum[k - 1]);
    k = min(k, first(k, [&](int i) { return double(cum[i]) >= need; }) + 1);
  }
  if (min_p > 0) {
    const float low = key[0] + logf(min_p);
    k = max(1, min(k, first(k, [&](int i) { return key[i] < low; })));
  }
  *n = k;
}
__device__ unsigned long long mix(unsigned long long z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__global__ void k_draw(const unsigned long long* cum, const int* id, const int* n, unsigned long long seed, unsigned position, const Pick* p, int* token) {
  const unsigned long long c = 0x9E3779B97F4A7C15ull, r = mix(mix(seed + c) + (position + 1ull) * c), at = __umul64hi(r, cum[*n - 1]);
  *token = p->id < 0 ? -1 : id[first(*n - 1, [&](int i) { return cum[i] > at; })];
}
__global__ void k_set(int* p, int v) { *p = v; }
// 上位 TOP_MAX 個以内に絞る抽選と greedy。計算は k_weights、k_cut、k_draw と同じ整数で行い、結果も同じになる。
__global__ void k_choose(const Key* keys, int K, const Pick* p, const Draw* draws, int* token) {
  const int o = blockIdx.x;
  const Draw d = draws[o];
  const densil_sampling s = d.sampling;
  token[o] = p[o].id;
  if (s.temperature == 0 || p[o].id < 0 || !s.top_k || s.top_k > TOP_MAX) return;
  float key[TOP_MAX];
  unsigned long long cum[TOP_MAX];
  int n = int(s.top_k);
  for (int i = 0; i < n; ++i) {
    const Key k = i < K ? keys[size_t(o) * K + i] : 0;
    key[i] = k ? key_value(k) : -INFINITY;
  }
  const auto cumulate = [&](float temperature) {
    unsigned long long c = 0;
    for (int i = 0; i < n; ++i) cum[i] = c += key[i] > -INFINITY ? fixed((key[i] - key[0]) / temperature) : 0;
  };
  if (s.top_p < 1) {
    cumulate(1);
    const double need = double(s.top_p) * double(cum[n - 1]);
    n = min(n, first(n, [&](int i) { return double(cum[i]) >= need; }) + 1);
  }
  if (s.min_p > 0) {
    const float low = key[0] + logf(s.min_p);
    n = max(1, min(n, first(n, [&](int i) { return key[i] < low; })));
  }
  cumulate(s.temperature);
  const unsigned long long c = 0x9E3779B97F4A7C15ull, at = __umul64hi(mix(mix(s.seed + c) + (d.position + 1ull) * c), cum[n - 1]);
  token[o] = int(key_id(keys[size_t(o) * K + first(n - 1, [&](int i) { return cum[i] > at; })]));
}

}  // namespace

// 計算や転送の開始と終了の印。終わったものから時間を取り出す。
struct Timer {
  struct Span {
    cudaEvent_t a, b;
    uint64_t bytes;
  };
  std::deque<Span> live;
  std::vector<cudaEvent_t> idle;
  cudaEvent_t open = nullptr;

  cudaEvent_t mark(cudaStream_t s) {
    cudaEvent_t e;
    if (idle.empty()) CK(cudaEventCreate(&e));
    else e = idle.back(), idle.pop_back();
    CK(cudaEventRecord(e, s));
    return e;
  }
  void begin(cudaStream_t s) { open = mark(s); }
  void end(cudaStream_t s, uint64_t bytes = 0) {
    live.push_back({open, mark(s), bytes});
    open = nullptr;
  }
  void take(uint64_t& ns, uint64_t& bytes) {
    for (; !live.empty() && cudaEventQuery(live.front().b) == cudaSuccess; live.pop_front()) {
      const Span& s = live.front();
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, s.a, s.b));
      ns += uint64_t(ms * 1e6);
      bytes += s.bytes;
      idle.push_back(s.a);
      idle.push_back(s.b);
    }
  }
  ~Timer() {
    for (const Span& s : live) cudaEventDestroy(s.a), cudaEventDestroy(s.b);
    for (cudaEvent_t e : idle) cudaEventDestroy(e);
  }
};

struct Gpu::Impl {
  bool tensor = false;  // INT8 を Tensor Core で計算できる
  cudaEvent_t marks[64]{};  // feed の区切り。順に使い回す
  int mark = 0;
  int at_once = 1;  // 同時に動くブロックの数。1 SM に 2 つ
  Device dev;
  cudaStream_t s = nullptr, c = nullptr;  // 計算と転送
  uint8_t* arena = nullptr;
  std::vector<uint8_t*> pinned, single;
  std::vector<HostMem> shared;
  std::vector<std::unique_ptr<Stretch>> stretches;  // 大きさを変えられる KV。1 つの KvPool が、K、V と、q8 ならその係数の順に使う
  uint8_t* stage[2]{};
  cudaEvent_t staged[2]{};  // stage の中身を送り終えた印
  int stage_at = 0;
  Shared<int> flag, go;
  int seq = 0;
  Timer busy, copy;
  // 重みの転送
  std::vector<Gpu::Item> items;
  uint8_t* slot[2]{};
  cudaEvent_t copied[2]{}, used[2]{};
  uint64_t cur = 0;
  // 順に 1 度ずつ送るとき。slot[turn] の room バイト目から先が空いている
  size_t slot_bytes = 0, room = 0;
  int turn = 0;
  // 普通のメモリへ写す途中の値
  struct Saving {
    std::vector<uint8_t*> p;  // 固定メモリ。使い始めるまで空
    size_t bytes = 0;
    cudaEvent_t done[4]{};
    void* to[4]{};
    size_t n[4]{};
    int at = 0;
  } saving;

  void finish_save(int i) {
    if (!saving.to[i]) return;
    CK(cudaEventSynchronize(saving.done[i]));
    std::memcpy(saving.to[i], saving.p[size_t(i)], saving.n[i]);
    saving.to[i] = nullptr;
  }
  void send(int i, uint64_t n) {
    const Gpu::Item& w = items[n % items.size()];
    copy.begin(c);
    CK(cudaMemcpyAsync(slot[i], w.p, w.bytes, cudaMemcpyHostToDevice, c));
    copy.end(c, w.bytes);
    CK(cudaEventRecord(copied[i], c));
    cudaStreamQuery(c);  // Windows では、問い合わせると溜まった命令がすぐ送り出される
  }
};
constexpr size_t STAGE = 16 << 20;

int Gpu::matmul_cost(int n, int step, int count) const {
  const auto one = [&](int rows) { return rows ? 4 * ((tensor_blocks(rows, count) + d->at_once - 1) / d->at_once) + 1 : 0; };  // 投入の手間は、およそ 1/4 回分
  return n / step * one(step) + one(n % step);
}

Gpu::Gpu() : d(new Impl) {
  int n = 0;
  if (const auto e = cudaGetDeviceCount(&n); e != cudaSuccess || !n)
    fail(DENSIL_UNSUPPORTED, std::string(tr("no NVIDIA GPU that supports CUDA was found (", "CUDA に対応した NVIDIA GPU が見つかりません(")) + cudaGetErrorString(e) + ")");
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  if (p.major < 7) fail(DENSIL_UNSUPPORTED, std::string(p.name) + tr(" is not supported (RTX 20 series or newer is required)", " は対応していません(RTX 20 シリーズ以降が必要です)"));
  d->dev = {p.name, p.totalGlobalMem};
  d->tensor = p.major >= 8;
  d->at_once = 2 * p.multiProcessorCount;
  CK(cudaSetDevice(0));
  CK(cudaStreamCreate(&d->s));
  CK(cudaStreamCreate(&d->c));
  d->flag = share<int>(1);
  *d->flag.host = 0;
  d->go = share<int>(1);
  *d->go.host = 0;
  for (auto& s : d->stage) CK(cudaHostAlloc(&s, STAGE, cudaHostAllocDefault));
  for (int i = 0; i < 2; ++i) {
    CK(cudaEventCreate(&d->copied[i]));
    CK(cudaEventCreate(&d->used[i]));
    CK(cudaEventCreate(&d->staged[i]));
  }
  for (auto& e : d->saving.done) CK(cudaEventCreate(&e));
  for (auto& e : d->marks) CK(cudaEventCreate(&e));
}
Gpu::~Gpu() {
  cudaDeviceSynchronize();
  for (int i = 0; i < 2; ++i) {
    if (d->copied[i]) cudaEventDestroy(d->copied[i]);
    if (d->used[i]) cudaEventDestroy(d->used[i]);
    if (d->staged[i]) cudaEventDestroy(d->staged[i]);
    if (d->stage[i]) cudaFreeHost(d->stage[i]);
  }
  for (cudaEvent_t e : d->marks)
    if (e) cudaEventDestroy(e);
  for (cudaEvent_t e : d->saving.done)
    if (e) cudaEventDestroy(e);
  for (auto* p : d->saving.p) cudaFreeHost(p);
  for (auto* p : d->pinned) cudaFreeHost(p);
  for (auto* p : d->single) cudaFree(p);
  for (auto& m : d->shared) cudaHostUnregister(m.data());
  d->stretches.clear();
  if (d->arena) cudaFree(d->arena);
  if (d->s) cudaStreamDestroy(d->s);
  if (d->c) cudaStreamDestroy(d->c);
}
const Device& Gpu::device() const { return d->dev; }
size_t Gpu::free_bytes() const {
  size_t f, t;
  CK(cudaMemGetInfo(&f, &t));
  return f;
}

size_t Gpu::commit(size_t budget) {
  size_t total = 0;
  for (const Want& w : wants_) total += pages(w.n);
  if (total > budget)
    fail(DENSIL_NO_MEMORY, tr("over the VRAM budget (needs ", "VRAM の予算を超えます(必要 ") + std::to_string(total >> 20) + tr(" MiB, budget ", " MiB、予算 ") + std::to_string(budget >> 20) + " MiB)");
  if (const auto e = cudaMalloc(&d->arena, total); e != cudaSuccess)
    fail(DENSIL_NO_MEMORY, tr("could not allocate VRAM: ", "VRAM を ") + std::to_string(total >> 20) + tr(" MiB (", " MiB 確保できません(") + cudaGetErrorString(e) + ")");
  uint8_t* p = d->arena;
  for (const Want& w : wants_) *w.p = p, p += pages(w.n);
  wants_.clear();
  return total;
}
uint8_t* Gpu::alloc(size_t n) {
  uint8_t* p;
  if (const auto e = cudaMalloc(&p, pages(n)); e != cudaSuccess) fail(DENSIL_NO_MEMORY, tr("could not allocate VRAM: ", "VRAM を ") + std::to_string(n >> 20) + tr(" MiB (", " MiB 確保できません(") + cudaGetErrorString(e) + ")");
  d->single.push_back(p);
  return p;
}
void Gpu::free(uint8_t* p) {
  CK(cudaStreamSynchronize(d->s));
  CK(cudaFree(p));
  std::erase(d->single, p);
}
uint8_t* Gpu::pinned(size_t n, size_t budget) {
  if (pinned_used_ + n > budget)
    fail(DENSIL_NO_MEMORY, tr("over the pinned memory limit (needs ", "固定メモリの上限を超えます(必要 ") + std::to_string((pinned_used_ + n) >> 20) + tr(" MiB, limit ", " MiB、上限 ") + std::to_string(budget >> 20) + " MiB)");
  uint8_t* p;
  if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess) fail(DENSIL_NO_MEMORY, tr("could not allocate pinned memory: ", "固定メモリを ") + std::to_string(n >> 20) + tr(" MiB", " MiB 確保できません"));
  d->pinned.push_back(p);
  pinned_used_ += n;
  return p;
}
void* Gpu::share_bytes(size_t n) {
  HostMem m(n);
  CK(cudaHostRegister(m.data(), m.size(), cudaHostRegisterMapped));
  d->shared.push_back(std::move(m));
  return d->shared.back().data();
}
void* Gpu::dev(void* host) const {
  void* p;
  CK(cudaHostGetDevicePointer(&p, host, 0));
  return p;
}
void Gpu::upload(void* dst, const void* src, size_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); }
void Gpu::download(void* dst, const void* src, size_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); }

void Gpu::upload_matrix(const Mat& src, const Mat& dst, int at, Pool& pool) {
  feed(src, 0, (src.rows + 31) / 32 * 32, dst, at, &pool);
  CK(cudaStreamSynchronize(d->c));
  uint64_t time = 0, bytes = 0;
  take_copied(time, bytes);  // ステップの間の転送ではないので、数えない
}
void Gpu::feed(const Mat& src, int from, int rows, const Mat& dst, int at, Pool* pool) {
  const Mat::Parts z = Mat::parts(src.enc);
  const size_t G = size_t(src.groups());
  // GPU 用の並びの m の行 r から n 行を、dst の行 to へ送る
  const auto put = [&](const Mat& m, int r, int to, int n) {
    const size_t a = size_t(r) * G, b = size_t(to) * G, k = size_t(n) * G;
    d->copy.begin(d->c);
    CK(cudaMemcpyAsync(dst.codes + b * z.codes, m.codes + a * z.codes, k * z.codes, cudaMemcpyHostToDevice, d->c));
    if (z.aux) CK(cudaMemcpyAsync(dst.aux + b * z.aux, m.aux + a * z.aux, k * z.aux, cudaMemcpyHostToDevice, d->c));
    if (z.mul) CK(cudaMemcpyAsync(dst.mul + b * z.mul, m.mul + a * z.mul, k * z.mul, cudaMemcpyHostToDevice, d->c));
    d->copy.end(d->c, k * z.all());
  };
  if (!pool) return put(src, from, at, rows);
  const int chunk = int(STAGE / Mat::bytes(32, src.cols, src.enc)) * 32;
  for (int r = 0; r < rows; r += chunk) {
    const int i = d->stage_at, n = std::min(chunk, rows - r), first = from + r;
    d->stage_at ^= 1;
    CK(cudaEventSynchronize(d->staged[i]));
    const Mat m = Mat::at(d->stage[i], n, src.cols, src.enc);
    pool->each(n, 32, [&](int a, int b) { to_gpu_layout(src, first + a, std::min(first + b, src.rows), m, -first); });
    put(m, 0, at + r, n);
    CK(cudaEventRecord(d->staged[i], d->c));
    cudaStreamQuery(d->c);
  }
}

double Gpu::measure_pcie(void* scratch, size_t n) {
  n = std::min(n, STAGE);
  double best = 0;
  // 休んでいたリンクが全速に戻るまで繰り返し、最も速い区間を採る。0.5 秒続けて伸びなければ終える
  const auto start = Clock::now();
  auto grown = start;
  while (Clock::now() - grown < std::chrono::milliseconds(500) && Clock::now() - start < std::chrono::seconds(3)) {
    const auto t = Clock::now();
    for (int i = 0; i < 8; ++i) CK(cudaMemcpyAsync(scratch, d->stage[i % 2], n, cudaMemcpyHostToDevice, d->c));
    CK(cudaStreamSynchronize(d->c));
    const double rate = 8e9 * double(n) / double(ns(t, Clock::now()));
    if (rate > best * 1.02) grown = Clock::now();
    best = std::max(best, rate);
  }
  return best;
}

#define LAUNCHED() CK(cudaGetLastError())
void Gpu::copy_words(const void* src, void* dst, size_t n) {
  const int blocks = int(std::clamp<size_t>(n / 4096, 1, 32));
  k_copy<<<blocks, 512, 0, d->s>>>(static_cast<const int*>(src), static_cast<int*>(dst), int(n));
  LAUNCHED();
}

void Gpu::matmul(const Mat& m, const Act& x, const Span& t, float* out) {
  if (d->tensor && t.count >= tensor_from && densil::matmul_tensor(d->s, m, x, t, out)) {
    LAUNCHED();
    return;
  }
  if (!densil::matmul(d->s, m, x, t, out)) fail(DENSIL_UNSUPPORTED, "format " + std::to_string(uint32_t(m.enc)));
  LAUNCHED();
}
void Gpu::vec(const Vec& v, const Act& x) {
  if (v.add && !v.post) k_plus<<<96, 256, 0, d->s>>>(v.add, v.scale, v.after, v.h, size_t(v.n) * v.T);
  if (v.add && v.post) {
    const auto run = [&](auto kernel, int blocks) { kernel<<<blocks, VB, 0, d->s>>>(v.add, v.post, v.post_eps, v.scale, v.after, v.h, v.n, v.T); };
    wide(v.T) ? run(k_add_wide, (v.T + WIDE - 1) / WIDE) : run(k_add, v.T);
  }
  const int O = v.map ? v.outputs : v.T;
  if (O) {
    const auto run = [&](auto kernel, int blocks) { kernel<<<blocks, VB, 0, d->s>>>(v.h, v.norm, v.eps, v.n, v.T, v.map, O, v.stride ? v.stride : O, x.q, x.sum, x.scale, x.sub); };
    wide(O) ? run(k_quantize_wide, (O + WIDE - 1) / WIDE) : run(k_quantize, O);
  }
  LAUNCHED();
}
void Gpu::activate(const float* gate_up, float* p, int ff, int T, bool gelu) {
  const auto run = [&](auto kernel) { kernel<<<64, 256, 0, d->s>>>(gate_up, gate_up + size_t(ff) * T, p, ff * T); };
  gelu ? run(k_activate<true>) : run(k_activate<false>);
  LAUNCHED();
}
void Gpu::reserve_kv(KvPool& p) {
  const size_t rows = p.layer_rows() * p.layers, scratch = size_t(p.layers) * p.heads * MAX_BATCH;
  reserve(&p.tk, scratch * p.row()), reserve(&p.tv, scratch * p.row());
  if (p.q8) reserve(&p.tks, scratch * 4), reserve(&p.tvs, scratch * 4);
  if (!p.open) {
    reserve(&p.k, rows * p.row()), reserve(&p.v, rows * p.row());
    if (p.q8) reserve(&p.ks, rows * 4), reserve(&p.vs, rows * 4);
    return;
  }
  // 番地はいくらでもあるので、K と V の層の境目を、割り当ての単位にそろえる
  const size_t block = p.block_rows() * p.row(), whole = Stretch::GRAIN / std::gcd(Stretch::GRAIN, block);
  p.stride = int((size_t(p.blocks) + whole - 1) / whole * whole), p.parts = d->stretches.size();
  const auto add = [&](size_t row) {
    d->stretches.push_back(std::make_unique<Stretch>(p.layers, p.layer_rows() * row, p.block_rows() * row));
    return d->stretches.back()->data();
  };
  p.k = add(p.row()), p.v = add(p.row());
  if (p.q8) p.ks = reinterpret_cast<float*>(add(4)), p.vs = reinterpret_cast<float*>(add(4));
  reserve(&p.flat, p.block_bytes());
}
size_t Gpu::kv_more(const KvPool& p, int open) const {
  size_t n = 0;
  for (size_t i = 0; p.stride && i < (p.q8 ? 4u : 2u); ++i) n += d->stretches[p.parts + i]->more(open);
  return n;
}
ptrdiff_t Gpu::kv_open(KvPool& p, int open) {
  if (!p.stride) return 0;
  CK(cudaDeviceSynchronize());
  const size_t n = p.q8 ? 4 : 2;
  const auto at = [&](size_t i) -> Stretch& { return *d->stretches[p.parts + i]; };
  const auto bytes = [&] {
    size_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += at(i).bytes();
    return ptrdiff_t(sum);
  };
  const ptrdiff_t before = bytes();
  // 足りなければ、増やす前に戻す
  try {
    for (size_t i = 0; i < n; ++i) at(i).grow(open);
  } catch (const Error&) {
    for (size_t i = 0; i < n; ++i) at(i).shrink(p.open);
    throw;
  }
  for (size_t i = 0; i < n; ++i) at(i).shrink(open);
  p.open = open;
  return bytes() - before;
}
static KvArgs args(const KvPool& p, int layer, int window, int first = 0) {
  const size_t rows = p.layer_rows() * layer, scratch = size_t(layer) * p.heads * MAX_BATCH + first;
  return {p.k + rows * p.row(), p.v + rows * p.row(), p.tk + scratch * p.row(), p.tv + scratch * p.row(), p.ks + rows, p.vs + rows, p.tks + scratch, p.tvs + scratch, p.heads, window};
}
// ヘッドの次元ごとに作ったカーネルを選ぶ
template <class F>
static void by_dim(int dim, F&& f) {
  if (dim == 512) f(std::integral_constant<int, 512>{});
  else if (dim == 256) f(std::integral_constant<int, 256>{});
  else f(std::integral_constant<int, 128>{});
}
void Gpu::squares(const float* in, const float* bias, int q, int k, int T, int stride, float* out) {
  k_squares<<<2 * T, VB, 0, d->s>>>(in, bias, q, k, T, stride, out);
  LAUNCHED();
}
void Gpu::qkv(const Attn& a, const float* in, int T, float* q) {
  const auto run = [&](auto kernel, int blocks) {
    kernel<<<(a.heads + (a.only_q ? 0 : a.kv->heads)) * blocks, a.kv->dim, 0, d->s>>>(in, a.q_norm, a.k_norm, a.eps, reinterpret_cast<const float2*>(a.rope), a.rope_dims, a.halves, QkvExtra{a.bias, a.squares, a.temp, a.v_norm}, args(*a.kv, a.layer, a.window, a.first), a.heads, T, a.stride ? a.stride : T, q);
  };
  by_dim(a.kv->dim, [&](auto dim) {
    constexpr int N = decltype(dim)::value;
    if constexpr (N <= 256)
      if (T >= WIDE) return a.kv->q8 ? run(k_qkv_wide<true, N>, (T + WIDE - 1) / WIDE) : run(k_qkv_wide<false, N>, (T + WIDE - 1) / WIDE);
    a.kv->q8 ? run(k_qkv<true, N>, T) : run(k_qkv<false, N>, T);
  });
  LAUNCHED();
}
void Gpu::attend(const Attn& a, const Refs& r, const float* q, const float* gate, int T, float* out, bool chain) {
  const int per = a.heads / a.kv->heads, nq = !(per % 8) ? 8 : !(per % 4) ? 4 : !(per % 6) ? 6 : 1;
  const float scale = a.scale > 0 ? a.scale : a.kv->dim == 128 ? 0.08838834764f : a.kv->dim == 256 ? 0.0625f : 0.04419417382f;  // 1 / sqrt(dim)
  const auto run = [&](auto kernel, int each) {
    kernel<<<a.heads / nq * ((T + each - 1) / each), 256, 0, d->s>>>(q, args(*a.kv, a.layer, a.window), r.batch, a.kv->q8 ? r.global : r.local, r.stride, gate, a.stride ? a.stride : T, scale, a.heads, per, T, out);
  };
  by_dim(a.kv->dim, [&](auto dim) {
    constexpr int N = decltype(dim)::value;
    // 要素が多いと、2 トークン分の部分和がレジスターに収まらず、かえって遅い
    const auto many = [&]<bool Q8, int NQ>() {
      if constexpr (NQ * N <= 1024)
        if (chain) return run(k_attend<Q8, NQ, N, 2>, 2);
      run(k_attend<Q8, NQ, N, 1>, 1);
    };
    const auto pick = [&]<bool Q8>() {
      if (nq == 8) many.template operator()<Q8, 8>();
      else if (nq == 6) many.template operator()<Q8, 6>();
      else if (nq == 4) many.template operator()<Q8, 4>();
      else many.template operator()<Q8, 1>();
    };
    a.kv->q8 ? pick.template operator()<true>() : pick.template operator()<false>();
  });
  LAUNCHED();
}
void Gpu::kv_store(const KvPool& p, const Refs& r, const uint32_t* src, int n, int first, int layers) {
  const int blocks = layers * p.heads * n;
  if (!blocks) return;
  by_dim(p.dim, [&](auto dim) {
    constexpr int N = decltype(dim)::value;
    if (p.q8) k_kv_store<true, N><<<blocks, N / 4, 0, d->s>>>(args(p, first, 0), p.layer_rows(), r.batch->token, r.global, r.stride, src, n);
    else k_kv_store<false, N><<<blocks, N / 4, 0, d->s>>>(args(p, first, 0), p.layer_rows(), r.batch->token, r.local, r.stride, src, n);
  });
  LAUNCHED();
}
static void copy_layers(uint8_t* to, size_t to_stride, const uint8_t* from, size_t from_stride, size_t bytes, int layers, cudaStream_t s) {
  const size_t blocks = (bytes / sizeof(uint4) * layers + 255) / 256;
  k_copy_layers<<<unsigned(std::min<size_t>(blocks, 1024)), 256, 0, s>>>(to, to_stride, from, from_stride, bytes, layers);
  LAUNCHED();
}
void Gpu::kv_copy(const KvPool& p, uint32_t from, uint32_t to) {
  const auto copy = [&](uint8_t* base, size_t row) {
    if (!base || !p.layers) return;
    const size_t block = p.block_rows() * row;
    if (p.flat) return copy_layers(base + to * block, p.layer_rows() * row, base + from * block, p.layer_rows() * row, block, p.layers, d->s);
    CK(cudaMemcpy2DAsync(base + to * block, p.layer_rows() * row, base + from * block, p.layer_rows() * row, block, p.layers, cudaMemcpyDeviceToDevice, d->s));
  };
  copy(p.k, p.row()), copy(p.v, p.row());
  copy(reinterpret_cast<uint8_t*>(p.ks), 4), copy(reinterpret_cast<uint8_t*>(p.vs), 4);
}
// 1 つのブロックを、値の種類ごとに (VRAM での先頭, 層の間隔, 1 層分の大きさ, RAM での位置) に分ける
template <class F>
static void kv_parts(const KvPool& p, uint32_t block, F&& f) {
  if (!p.layers) return;
  size_t at = 0;
  const auto part = [&](void* base, size_t row) {
    const size_t n = p.block_rows() * row;
    f(static_cast<uint8_t*>(base) + block * n, p.layer_rows() * row, n, at);
    at += n * p.layers;
  };
  part(p.k, p.row()), part(p.v, p.row());
  if (p.q8) part(p.ks, 4), part(p.vs, 4);
}
void Gpu::kv_save(const KvPool& p, uint32_t from, uint8_t* to) {
  if (p.flat) {
    kv_parts(p, from, [&](uint8_t* v, size_t stride, size_t n, size_t at) { copy_layers(p.flat + at, n, v, stride, n, p.layers, d->s); });
    return CK(cudaMemcpyAsync(to, p.flat, p.block_bytes(), cudaMemcpyDeviceToHost, d->s));
  }
  kv_parts(p, from, [&](uint8_t* v, size_t stride, size_t n, size_t at) { CK(cudaMemcpy2DAsync(to + at, n, v, stride, n, p.layers, cudaMemcpyDeviceToHost, d->s)); });
}
void Gpu::kv_load(const KvPool& p, const uint8_t* from, uint32_t to) {
  if (p.flat) {
    CK(cudaMemcpyAsync(p.flat, from, p.block_bytes(), cudaMemcpyHostToDevice, d->s));
    return kv_parts(p, to, [&](uint8_t* v, size_t stride, size_t n, size_t at) { copy_layers(v, stride, p.flat + at, n, n, p.layers, d->s); });
  }
  kv_parts(p, to, [&](uint8_t* v, size_t stride, size_t n, size_t at) { CK(cudaMemcpy2DAsync(v, stride, from + at, n, n, p.layers, cudaMemcpyHostToDevice, d->s)); });
}

void Gpu::reserve_states(StatePool& p, int slots) {
  const size_t rows = size_t(p.layers) * MAX_BATCH;
  reserve(&p.slots, p.slot_bytes() * slots);
  reserve(&p.tc, rows * p.channels() * 2), reserve(&p.tk, rows * p.keys * LD * 2), reserve(&p.td, rows * p.heads * LD * 2), reserve(&p.tg, rows * p.heads * 4);
  reserve(&p.q, size_t(MAX_BATCH) * p.keys * LD * 4), reserve(&p.v, size_t(MAX_BATCH) * p.heads * LD * 4);
}
static LinearArgs args(const StatePool& p, int layer) {
  const size_t skip = size_t(layer) * MAX_BATCH;
  const auto at = [&](uint8_t* b, size_t each) { return reinterpret_cast<half*>(b) + skip * each; };
  return {p.slots + layer * p.layer_bytes(), p.slot_bytes(), p.matrix(), at(p.tc, p.channels()), at(p.tk, p.keys * LD), at(p.td, p.heads * LD), p.tg + skip * p.heads, p.q, p.v, p.heads, p.keys, p.kernel, p.channels()};
}
void Gpu::linear(const StatePool& p, int layer, const Linear& w, const Refs& r, int seqs, const float* in, const float* ctl, int T, float* out, bool keep) {
  const LinearArgs a = args(p, layer);
  const int S = w.stride ? w.stride : T;
  const auto conv = [&](auto kernel, int blocks) { kernel<<<p.channels() / LD * blocks, LD, 0, d->s>>>(a, w.conv, w.eps, r.batch, in, T, S); };
  T >= WIDE ? conv(k_linear_conv_wide, (T + WIDE - 1) / WIDE) : conv(k_linear_conv, T);
  k_linear<<<p.heads * seqs, LW * 32, 0, d->s>>>(a, w.decay, w.bias, w.norm, w.eps, r.batch, in + size_t(p.channels()) * S, S, ctl, w.ctl_stride ? w.ctl_stride : T, T, out, keep);
  LAUNCHED();
}
void Gpu::linear_commit(const StatePool& p, int slot, const uint32_t* src, int n, int first, int layers, bool matrix) {
  const LinearArgs a = args(p, first);
  uint8_t* to = p.slots + p.slot_bytes() * slot + p.layer_bytes() * first;
  if (matrix) k_linear_commit<<<layers * p.heads, LW * 32, 0, d->s>>>(a, p.layer_bytes(), to, src, n);
  k_linear_shift<<<256, 256, 0, d->s>>>(a, p.layer_bytes(), to, src, n, layers);
  LAUNCHED();
}
void Gpu::copy(void* dst, const void* src, size_t n) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, d->s)); }
void Gpu::clear(void* p, size_t n) { CK(cudaMemsetAsync(p, 0, n, d->s)); }

void Gpu::gather(const float* x, int T, const StatePool& p, const uint32_t* from, int O, float* out) {
  k_gather<<<O, VB, 0, d->s>>>(x, p.extra, T, reinterpret_cast<const uint8_t*>(p.extras(0)), p.slot_bytes(), from, O, out);
  LAUNCHED();
}
void Gpu::keep(const float* x, int T, int t, const StatePool& p, int slot) {
  k_keep<<<1, VB, 0, d->s>>>(x, p.extra, T, t, p.extras(slot));
  LAUNCHED();
}

void Gpu::normalize(const float* x, const float* w, float eps, int n, const Span& t, float* out) {
  k_normalize<<<t.count, VB, 0, d->s>>>(x + t.first, w, eps, n, t.stride, out, t.out);
  LAUNCHED();
}
void Gpu::matmul_bf16(const uint8_t* m, int rows, int cols, const float* x, int T, float* out) {
  k_bf16<<<(rows + BR - 1) / BR * ((T + BT - 1) / BT), 256, 0, d->s>>>(reinterpret_cast<const uint16_t*>(m), rows, cols, x, T, out);
  LAUNCHED();
}
void Gpu::convolve(const float* x, const float* dynamic, const float* base, int kernel, int group, int block, int n, int T, float* out, bool add) {
  k_convolve<<<64, 256, 0, d->s>>>(x, dynamic, base, kernel, group, block, n, T, out, add);
  LAUNCHED();
}
size_t Gpu::top_k_bytes(int O, int k) { return size_t(O) * (TOP_SEG + k) * sizeof(Key); }
void Gpu::top_k(const float* logits, int V, int O, int k, uint8_t* work, uint32_t* ids, float* values) {
  const int S = top_segments(V);
  if (k > TOP_MAX || S * k > TOP_SEG) fail(DENSIL_UNSUPPORTED, tr("number of candidates", "候補の数"));
  auto* keys = reinterpret_cast<Key*>(work);
  auto* top = keys + size_t(O) * TOP_SEG;
  k_top_segment<<<O * S, 256, 0, d->s>>>(logits, V, k, nullptr, nullptr, keys);
  k_top_merge<<<O, 256, 0, d->s>>>(keys, S, k, top);
  k_top_split<<<1, 256, 0, d->s>>>(top, O * k, ids, values);
  LAUNCHED();
}

void Gpu::logits(const float* raw, const Head& h, float* out) {
  k_logits<<<256, 256, 0, d->s>>>(raw, h.vocab, h.outputs, h.scale, h.softcap, out);
  LAUNCHED();
}

namespace {
// サンプリングの作業領域。整列と累積和は、語彙全体を 1 出力ずつ処理する。
struct Work {
  Pick* pick;
  float *top, *best;
  int *id, *n, *token;
  float* key[2];
  int* ids[2];
  unsigned long long *w, *cum;
  Key *segment, *few;
  uint8_t* tmp;
  size_t tmp_bytes, total;

  Work(uint8_t* p, int V, int O) {
    size_t at = 0;
    const auto take = [&](auto*& q, size_t n) {
      q = reinterpret_cast<std::remove_reference_t<decltype(q)>>(p + at);
      at += (n * sizeof(*q) + 255) / 256 * 256;
    };
    take(pick, O), take(top, O * SEG), take(best, O * SEG), take(id, O * SEG), take(n, 1), take(token, O);
    take(segment, size_t(O) * TOP_SEG), take(few, size_t(O) * TOP_MAX);
    for (int i = 0; i < 2; ++i) take(key[i], V), take(ids[i], V);
    take(w, V), take(cum, V);
    size_t sort = 0, scan = 0;
    CK(cub::DeviceRadixSort::SortPairsDescending(nullptr, sort, key[0], key[1], ids[0], ids[1], V));
    CK(cub::DeviceScan::InclusiveSum(nullptr, scan, w, cum, V));
    tmp_bytes = std::max(sort, scan);
    take(tmp, tmp_bytes);
    total = at;
  }
};
}  // namespace
size_t Gpu::sampler_bytes(int V, int O) { return Work(nullptr, V, O).total; }

void Gpu::sample(const Head& h, const float* logits, uint8_t* work, densil_output* out) {
  const int V = h.vocab, O = h.outputs, S = top_segments(V);
  auto s = d->s;
  Work k(work, V, O);
  k_best<<<O * SEG, 256, 0, s>>>(logits, V, h.masks, h.draws.dev, k.top, k.best, k.id);
  k_pick<<<O, 1, 0, s>>>(k.top, k.best, k.id, k.pick);
  k_sum<<<O * SEG, 256, 0, s>>>(logits, V, k.pick);
  // 候補が少ない抽選は、語彙全体を整列せずに済ませる
  int few = 0;
  const auto is_few = [&](const densil_sampling& p) { return p.top_k && p.top_k <= TOP_MAX && int(p.top_k) * S <= TOP_SEG; };
  for (int o = 0; o < O; ++o)
    if (const auto& p = h.draws.host[o].sampling; p.temperature != 0 && is_few(p)) few = std::max(few, int(p.top_k));
  if (few) {
    k_top_segment<<<O * S, 256, 0, s>>>(logits, V, few, h.masks, h.draws.dev, k.segment);
    k_top_merge<<<O, 256, 0, s>>>(k.segment, S, few, k.few);
  }
  k_choose<<<O, 1, 0, s>>>(k.few, few, k.pick, h.draws.dev, k.token);
  LAUNCHED();
  for (int o = 0; o < O; ++o) {
    const Draw& w = h.draws.host[o];
    const auto& p = w.sampling;
    if (p.temperature == 0 || is_few(p)) continue;
    const float* l = logits + size_t(o) * V;
    const auto cumulate = [&](float temperature) {
      k_weights<<<128, 256, 0, s>>>(k.key[1], V, k.n, temperature, k.w);
      size_t n = k.tmp_bytes;
      CK(cub::DeviceScan::InclusiveSum(k.tmp, n, k.w, k.cum, V, s));
    };
    k_keys<<<128, 256, 0, s>>>(l, V, w.mask == DENSIL_NONE ? nullptr : h.masks + size_t(w.mask) * ((V + 31) / 32), k.key[0], k.ids[0]);
    k_set<<<1, 1, 0, s>>>(k.n, p.top_k ? int(std::min<uint32_t>(p.top_k, V)) : V);
    size_t n = k.tmp_bytes;
    CK(cub::DeviceRadixSort::SortPairsDescending(k.tmp, n, k.key[0], k.key[1], k.ids[0], k.ids[1], V, 0, 32, s));
    if (p.top_p < 1) cumulate(1);
    if (p.top_p < 1 || p.min_p > 0) k_cut<<<1, 1, 0, s>>>(k.key[1], k.cum, p.top_p, p.min_p, k.n);
    cumulate(p.temperature);
    k_draw<<<1, 1, 0, s>>>(k.cum, k.ids[1], k.n, p.seed, w.position, k.pick + o, k.token + o);
    LAUNCHED();
  }
  k_emit<<<O, 1, 0, s>>>(logits, V, k.pick, k.token, out);
  LAUNCHED();
}

void Gpu::begin_span() { d->busy.begin(d->s); }
void Gpu::end_span() { d->busy.end(d->s); }
void Gpu::signal() {
  k_signal<<<1, 1, 0, d->s>>>(d->flag.dev, ++d->seq);
  LAUNCHED();
  cudaStreamQuery(d->s);
}
void Gpu::wait() {
  const volatile int* f = d->flag.host;
  const auto t = Clock::now();
  for (uint64_t n = 1; *f != d->seq; ++n) {
    _mm_pause();
    if (n % (1 << 20)) continue;  // 応答がなければ、GPU 側のエラーを確かめる
    const auto e = cudaStreamQuery(d->s);
    if (e != cudaErrorNotReady) CK(e);
    if (ns(t, Clock::now()) > 30'000'000'000ull) fail(DENSIL_DEVICE, tr("the GPU has not responded for 30 seconds", "GPU が 30 秒間応答しません"));
  }
  std::atomic_thread_fence(std::memory_order_acquire);
}
void Gpu::hold() {
  if (!d->items.empty()) return;  // 重みを送り続けていれば、省電力にならない
  k_hold<<<1, 1, 0, d->s>>>(d->go.dev, d->seq);
  LAUNCHED();
  cudaStreamQuery(d->s);
}
void Gpu::release() { std::atomic_ref(*d->go.host).store(d->seq, std::memory_order_release); }
void Gpu::sync() { CK(cudaStreamSynchronize(d->s)); }
void Gpu::flush() { cudaStreamQuery(d->s); }
void Gpu::abort() {
  sync();
  if (d->busy.open) d->busy.idle.push_back(d->busy.open), d->busy.open = nullptr;
}
uint64_t Gpu::take_busy_ns() {
  uint64_t t = 0, b = 0;
  d->busy.take(t, b);
  return t;
}

void Gpu::stream_start(std::vector<Item> items, uint8_t* const slot[2]) {
  CK(cudaStreamSynchronize(d->s));
  CK(cudaStreamSynchronize(d->c));
  d->items = std::move(items);
  d->cur = 0;
  if (d->items.empty()) return;
  for (int i = 0; i < 2; ++i) {
    d->slot[i] = slot[i];
    d->send(i, i);
  }
}
uint8_t* Gpu::stream_acquire() {
  const int i = int(d->cur % 2);
  CK(cudaStreamWaitEvent(d->s, d->copied[i]));
  return d->slot[i];
}
void Gpu::stream_release() {
  const int i = int(d->cur % 2);
  CK(cudaEventRecord(d->used[i], d->s));
  cudaStreamQuery(d->s);
  CK(cudaStreamWaitEvent(d->c, d->used[i]));
  d->send(i, d->cur + 2);
  ++d->cur;
}
void Gpu::take_copied(uint64_t& t, uint64_t& b) { d->copy.take(t, b); }

void Gpu::feed_start(uint8_t* const slot[2], size_t bytes) {
  stream_start({}, slot);
  for (int i = 0; i < 2; ++i) d->slot[i] = slot[i];
  d->slot_bytes = bytes, d->room = 0, d->turn = 0;
  for (auto& to : d->saving.to) to = nullptr;  // 途中でやめた回の残りは捨てる
}
uint8_t* Gpu::feed_room(size_t n) {
  if (n > d->slot_bytes) fail(DENSIL_INVALID, tr("the transfer buffer is too small", "転送用の領域が足りません"));
  if (d->room + n > d->slot_bytes) {
    CK(cudaEventRecord(d->used[d->turn], d->s));  // この段を使う計算は、すべて投入してある
    cudaStreamQuery(d->s);
    d->turn ^= 1, d->room = 0;
    CK(cudaStreamWaitEvent(d->c, d->used[d->turn]));
  }
  uint8_t* const p = d->slot[d->turn] + d->room;
  d->room += pages(n);
  return p;
}
void Gpu::feed(void* dst, const void* pinned, size_t n) {
  d->copy.begin(d->c);
  CK(cudaMemcpyAsync(dst, pinned, n, cudaMemcpyHostToDevice, d->c));
  d->copy.end(d->c, n);
}
int Gpu::feed_mark() {
  const int i = d->mark;
  d->mark = (i + 1) % int(std::size(d->marks));
  CK(cudaEventRecord(d->marks[i], d->c));
  cudaStreamQuery(d->c);
  return i;
}
void Gpu::feed_wait(int mark) {
  end_span();  // 重みを待つ間は、計算時間に数えない
  CK(cudaStreamWaitEvent(d->s, d->marks[mark]));
  begin_span();
}

void Gpu::save(void* to, const void* from, size_t n) {
  auto& v = d->saving;
  if (n > v.bytes) {
    save_end();
    for (auto* p : v.p) cudaFreeHost(p);
    v.p.clear(), v.bytes = 0;
    for (size_t i = 0; i < std::size(v.done); ++i) {
      uint8_t* p;
      if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess) fail(DENSIL_NO_MEMORY, tr("could not allocate pinned memory: ", "固定メモリを ") + std::to_string(n >> 20) + tr(" MiB", " MiB 確保できません"));
      v.p.push_back(p);
    }
    v.bytes = n;
  }
  const int i = v.at;
  v.at = (i + 1) % int(std::size(v.done));
  d->finish_save(i);
  // コピー命令は使わない。Windows では、計算を待つ間、後から投入した重みの転送まで止めてしまう
  copy_words(from, v.p[size_t(i)], n / 4);
  CK(cudaEventRecord(v.done[i], d->s));
  cudaStreamQuery(d->s);
  v.to[i] = to, v.n[i] = n;
}
void Gpu::save_end() {
  for (size_t i = 0; i < std::size(d->saving.done); ++i) d->finish_save(int(i));
}

}  // namespace densil
