#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
namespace qwen {
constexpr int hidden = 2048, streams = 4, recurrent_heads = 32, qk_heads = 16, dim = 128;
constexpr int query_heads = 16, kv_heads = 2, head_dim = 256, context = 2048;
constexpr float eps = 1e-6f;
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int i = 16; i; i /= 2) v += __shfl_xor_sync(0xffffffffu, v, i);
  return v;
}
template <int N, bool Max = false>
__device__ __forceinline__ float block(float v) {
  static_assert(N % 32 == 0 && N <= 1024);
  __shared__ float partial[N / 32];
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int i = 16; i; i /= 2) {
    float other = __shfl_xor_sync(0xffffffffu, v, i);
    v = Max ? fmaxf(v, other) : v + other;
  }
  if (lane == 0) partial[threadIdx.x / 32] = v;
  __syncthreads();
  v = lane < N / 32 ? partial[lane] : (Max ? -CUDART_INF_F : 0.f);
#pragma unroll
  for (int i = N / 64; i; i /= 2) {
    float other = __shfl_xor_sync(0xffffffffu, v, i);
    v = Max ? fmaxf(v, other) : v + other;
  }
  // A subsequent call can use the same shared storage.
  __syncthreads();
  return __shfl_sync(0xffffffffu, v, 0);
}
}  // namespace qwen
