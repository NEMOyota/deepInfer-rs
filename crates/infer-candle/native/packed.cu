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

// One warp rotates a head. Read [token,head,dim] directly, with the same half
// arithmetic expression as Candle. Rounding both products before adding
// would suppress SM86 HFMA2 contraction and drift by one half ULP.
namespace {
__global__ void rope_store(const half* q, const half* k, const half* v,
                           const half* cos, const half* sin, const int32_t* slots,
                           half* qout, half* pool, size_t plane, int rows, int heads,
                           int kv_heads) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const size_t i = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + warp;
  const int stride = heads + kv_heads;
  const size_t row = i / stride;
  if (row >= rows) return;
  const int h = i % stride;
  const bool key = h >= heads;
  const int head = key ? h - heads : h;
  const size_t src = (row * (key ? kv_heads : heads) + head) * 64 + lane;
  const half* in = key ? k : q;
  const half left = in[src], right = in[src + 32];
  const half c = cos[row * 32 + lane], s = sin[row * 32 + lane];
  const size_t dst = key ? (static_cast<size_t>(slots[row]) * kv_heads + head) * 64 + lane : src;
  half* out = key ? pool : qout;
  out[dst] = left * c - right * s;
  out[dst + 32] = left * s + right * c;
  if (key) {
    pool[plane + dst] = v[src];
    pool[plane + dst + 32] = v[src + 32];
  }
}
}  // namespace

extern "C" const char* infer_rotary(uint64_t q, uint64_t k, uint64_t v, uint64_t cos,
                                    uint64_t sin, uint64_t slots, uint64_t out, uint64_t pool,
                                    size_t plane, int rows, int heads, int kv_heads,
                                    cudaStream_t stream) {
  const size_t warps = static_cast<size_t>(rows) * (heads + kv_heads);
  rope_store<<<(warps + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const half*>(q), reinterpret_cast<const half*>(k),
      reinterpret_cast<const half*>(v), reinterpret_cast<const half*>(cos),
      reinterpret_cast<const half*>(sin), reinterpret_cast<const int32_t*>(slots),
      reinterpret_cast<half*>(out), reinterpret_cast<half*>(pool), plane, rows, heads, kv_heads);
  const auto err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
