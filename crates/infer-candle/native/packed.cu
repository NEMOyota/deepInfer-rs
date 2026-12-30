// Packed NHD projections, physical KV is [2, pool_rows, kv_heads, head_dim].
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
template<int D>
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
  const size_t src = (row * (key ? kv_heads : heads) + head) * D + lane;
  const size_t dst = key ? (static_cast<size_t>(slots[row]) * kv_heads + head) * D + lane : src;
  const half* in = key ? k : q;
  half* out = key ? pool : qout;
  constexpr int width = D / 2;
  #pragma unroll
  for (int t = 0; t < width; t += 32) {
    const half left = in[src + t], right = in[src + t + width];
    const half c = cos[row * width + lane + t], s = sin[row * width + lane + t];
    out[dst + t] = left * c - right * s;
    out[dst + t + width] = left * s + right * c;
    if (key) {
      pool[plane + dst + t] = v[src + t];
      pool[plane + dst + t + width] = v[src + t + width];
    }
  }
}
}  // namespace

extern "C" const char* infer_rotary(uint64_t q, uint64_t k, uint64_t v, uint64_t cos,
                                    uint64_t sin, uint64_t slots, uint64_t out, uint64_t pool,
                                    size_t plane, int rows, int heads, int kv_heads, int dim,
                                    cudaStream_t stream) {
  const size_t warps = static_cast<size_t>(rows) * (heads + kv_heads);
  if (dim != 64 && dim != 128) return "unsupported rotary dimension";
  auto launch = dim == 64 ? rope_store<64> : rope_store<128>;
  launch<<<(warps + 3) / 4, 128, 0, stream>>>(
      reinterpret_cast<const half*>(q), reinterpret_cast<const half*>(k),
      reinterpret_cast<const half*>(v), reinterpret_cast<const half*>(cos),
      reinterpret_cast<const half*>(sin), reinterpret_cast<const int32_t*>(slots),
      reinterpret_cast<half*>(out), reinterpret_cast<half*>(pool), plane, rows, heads, kv_heads);
  const auto err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

// Match eager SwiGLU: SiLU uses float intermediates and rounds to half once
// before the product. A half exp loses the entire tail below about -11.09.
namespace {
__global__ void swiglu_f32(const half* gate, const half* up, half* out, size_t length) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < length) {
    const float x = __half2float(gate[i]);
    const half activated = __float2half_rn(x / (1.f + expf(-x)));
    out[i] = __hmul(activated, up[i]);
  }
}
}  // namespace

extern "C" const char* infer_swiglu(uint64_t gate, uint64_t up, uint64_t out, size_t length,
                                    cudaStream_t stream) {
  swiglu_f32<<<(length + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const half*>(gate),
      reinterpret_cast<const half*>(up), reinterpret_cast<half*>(out), length);
  const auto err = cudaGetLastError();
  return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}

namespace {
// Ordered finite IEEE scores in the high word, complemented vocabulary ID
// in the low word. Integer max resolves ties to the lowest global token ID.
// Reserve UINT64_MAX for any invalid logit so one bad lane fails every rank.
__device__ __forceinline__ unsigned long long score_key(float score, unsigned int token) {
  if (!isfinite(score)) return ~0ull;
  const uint32_t raw = score == 0.f ? 0u : __float_as_uint(score);
  const uint32_t ordered = (raw & 0x80000000u) ? ~raw : (raw ^ 0x80000000u);
  return (static_cast<unsigned long long>(ordered) << 32) | ~token;
}

__device__ __forceinline__ unsigned long long best_in_warp(unsigned long long x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const auto other = __shfl_xor_sync(0xffffffff, x, d);
    x = x > other ? x : other;
  }
  return x;
}

__global__ void best_vocab(const float* __restrict__ scores,
                           unsigned long long* __restrict__ result,
                           int width, unsigned int first) {
  constexpr int stride = 256;
  const size_t row = blockIdx.y;
  const size_t col = static_cast<size_t>(blockIdx.x) * (4 * stride) + threadIdx.x;
  unsigned long long key = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const size_t index = col + j * stride;
    if (index < width) {
      auto k = score_key(scores[row * width + index], first + static_cast<unsigned>(index));
      key = key > k ? key : k;
    }
  }
  key = best_in_warp(key);
  __shared__ unsigned long long winners[8];
  if (!(threadIdx.x & 31)) winners[threadIdx.x >> 5] = key;
  __syncthreads();
  if (threadIdx.x < 32) {
    key = best_in_warp(threadIdx.x < 8 ? winners[threadIdx.x] : 0ull);
    if (!threadIdx.x) atomicMax(result + row, key);
  }
}
} // namespace

extern "C" const char* infer_best_vocab(uint64_t scores, uint64_t out, int rows, int width,
                                        unsigned int first, cudaStream_t stream) {
  const dim3 blocks((static_cast<unsigned>(width) + 1023) / 1024, rows);
  best_vocab<<<blocks, 256, 0, stream>>>(reinterpret_cast<const float*>(scores),
      reinterpret_cast<unsigned long long*>(out), width, first);
  const auto status = cudaGetLastError();
  return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
