// Independent per-row readout. Return the first maximum, preserving signed
// zero and rejecting any non-finite logit, even a losing one.
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
struct Winner {
  unsigned id;
  float logit;
};
constexpr int blocks = 256;
__device__ __forceinline__ Winner pick(Winner a, Winner b) {
  return b.logit > a.logit || (b.logit == a.logit && b.id < a.id) ? b : a;
}
__device__ __forceinline__ Winner warp(Winner v) {
#pragma unroll
  for (int i = 16; i; i /= 2) {
    unsigned id = __shfl_xor_sync(0xffffffffu, v.id, i);
    float logit = __shfl_xor_sync(0xffffffffu, v.logit, i);
    v = pick(v, {id, logit});
  }
  return v;
}
__device__ __forceinline__ void reduce(Winner v, Winner* output) {
  __shared__ Winner partial[8];
  v = warp(v);
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = warp(partial[threadIdx.x % 8]);
    if (!threadIdx.x) *output = v;
  }
}
__global__ void first(const float* logits, int n, Winner* scratch) {
  logits += size_t(blockIdx.y) * n;
  scratch += blockIdx.y * (blocks + 1);
  Winner v = {~0u, -CUDART_INF_F};
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    float x = logits[i];
    v = pick(v, {static_cast<unsigned>(i), isfinite(x) ? x : CUDART_INF_F});
  }
  reduce(v, scratch + 1 + blockIdx.x);
}
__global__ void last(Winner* scratch) {
  scratch += blockIdx.x * (blocks + 1);
  reduce(scratch[1 + threadIdx.x], scratch);
}
}  // namespace
extern "C" int infer_four_best(const float* logits, int n, Winner* scratch, cudaStream_t s,
                               int rows) {
  static_assert(sizeof(Winner) == 8 && blocks == 256);
  first<<<dim3(blocks, rows), 256, 0, s>>>(logits, n, scratch);
  last<<<rows, blocks, 0, s>>>(scratch);
  return cudaGetLastError();
}
