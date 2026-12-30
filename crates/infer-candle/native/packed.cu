// Packed NHD projections, physical KV is [2, pool_rows, kv_heads, 64].
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__global__ void scatter_kv(const half* __restrict__ k, const half* __restrict__ v,
                           const int32_t* __restrict__ slots, half* __restrict__ pool,
                           size_t plane, int width) {
  const size_t src = static_cast<size_t>(blockIdx.x) * width;
  const size_t dst = static_cast<size_t>(slots[blockIdx.x]) * width;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    pool[dst + i] = k[src + i];
    pool[plane + dst + i] = v[src + i];
  }
}
}  // namespace

extern "C" const char* infer_scatter(uint64_t k, uint64_t v, uint64_t slots, uint64_t pool,
                                     size_t plane, int rows, int width, cudaStream_t stream) {
  scatter_kv<<<rows, 128, 0, stream>>>(reinterpret_cast<const half*>(k),
      reinterpret_cast<const half*>(v), reinterpret_cast<const int32_t*>(slots),
      reinterpret_cast<half*>(pool), plane, width);
  const auto err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
