#pragma once
#include <cuda_runtime.h>

namespace densil {
namespace {

// 符号付き 8 ビット 4 つを単精度にする。変換の命令は遅いので、仮数の下位に置いてから引く。値は正確
__device__ float4 floats(unsigned x) {
  x ^= 0x80808080;
  constexpr unsigned ONE = 0x4B000000;  // 2^23
  constexpr float BIAS = 8388608.f + 128;
  return make_float4(__uint_as_float(__byte_perm(x, ONE, 0x7440)) - BIAS, __uint_as_float(__byte_perm(x, ONE, 0x7441)) - BIAS, __uint_as_float(__byte_perm(x, ONE, 0x7442)) - BIAS, __uint_as_float(__byte_perm(x, ONE, 0x7443)) - BIAS);
}

}  // namespace
}  // namespace densil
