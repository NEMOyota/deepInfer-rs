#include "common.cuh"

namespace qwen {
namespace {
constexpr int kv_width = kv_heads * head_dim, q_width = query_heads * head_dim;
constexpr int projected = 2 * q_width + 2 * kv_width;

// All blocks in a row index a single cache. The pointer for a sequential
// prompt has already been advanced to its slot. Packed decode always starts
// at the bank base and uses an independently validated (slot, position).
template <typename T>
__device__ __forceinline__ int select_row(T*& kv, const int* start, const int2* rows, int row) {
  if (!rows) return *start + row;
  const int2 item = rows[row];
  kv += item.x * 2 * context * kv_width;
  return item.y;
}

// The text input has one position for all rotary sections. The first 64
// coordinates form 32 pairs. Other head channels only receive RMSNorm.
__global__ void normalize_qk(const half* raw, const float* qnorm, const float* knorm, float* query,
                             half* kv, const int* offset, const int2* rows) {
  const int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
  const int pos = select_row(kv, offset, rows, t);
  const bool key = h >= query_heads;
  const int idx = key ? (2 * q_width + (h - query_heads) * 256) : (512 * h);
  const half* input = raw + t * projected + idx;
  const float* norm = key ? knorm : qnorm;
  const float value = __half2float(input[j]);
  const float inv = rsqrtf(block<256>(value * value) * (1.f / 256) + eps);
  float v = value * inv * norm[j];
  if (j < 64) {
    const float pair = __half2float(input[j ^ 32]) * inv * norm[j ^ 32];
    const float angle = float(pos) * exp2f((-23.253496664211536f / 32.f) * float(j % 32));
    float s, c;
    __sincosf(angle, &s, &c);
    v = v * c + pair * (j < 32 ? -s : s);
  }
  if (key) {
    int vpos = pos * kv_width + (h - query_heads) * 256 + j;
    kv[vpos] = __float2half_rn(v);
    kv[context * kv_width + vpos] = input[kv_width + j];
  } else {
    query[t * q_width + h * 256 + j] = v;
  }
}
// One warp computes a score in a fixed order. On a prompt, share the key
// vector among H adjacent query heads from the same group. At low M, spread
// one row across several CTAs writing disjoint score tiles instead.
template <int H>
__device__ __forceinline__ void dots(const float* q, const half* k, float* scores, int start,
                                     int end) {
  int j = threadIdx.x, lane = j % 32;
  float4 a[H], b[H];
#pragma unroll
  for (int u = 0; u < H; u++) {
    const auto* r = reinterpret_cast<const float4*>(q + u * 256);
    a[u] = r[lane * 2];
    b[u] = r[lane * 2 + 1];
  }
#pragma unroll 2
  for (int t = start + j / 32; t < end; t += 8) {
    const auto* x = reinterpret_cast<const half2*>(k + t * kv_width) + lane * 4;
    float2 k0 = __half22float2(x[0]), k1 = __half22float2(x[1]);
    float2 k2 = __half22float2(x[2]), k3 = __half22float2(x[3]);
#pragma unroll
    for (int u = 0; u < H; u++) {
      float dot = warp_sum(a[u].x * k0.x + a[u].y * k0.y + a[u].z * k1.x + a[u].w * k1.y +
                           b[u].x * k2.x + b[u].y * k2.y + b[u].z * k3.x + b[u].w * k3.y);
      if (lane == 0) scores[u * context + t] = dot * (1.f / 16.f);
    }
  }
}

// Keep the maximum, denominator and value reduction order identical across
// both grids. Splitting a query across time with local softmax rescaling
// would change logits when a request hits a differently sized prompt tile.
template <int H, int Unroll>
__device__ __forceinline__ void weighted(float* z, const half* v, const half* gate, half* out,
                                         int len, int col) {
  int j = threadIdx.x;
  float inv[H];
#pragma unroll
  for (int u = 0; u < H; u++) {
    float* scores = z + u * context;
    float top = -CUDART_INF_F;
    for (int t = j; t < len; t += 256) top = fmaxf(top, scores[t]);
    top = block<256, true>(top);
    float sum = 0;
    for (int t = j; t < len; t += 256) {
      const float x = __expf(scores[t] - top);
      scores[t] = x;
      sum += x;
    }
    inv[u] = 1.f / block<256>(sum);
  }
  if (col < 0) return;
  float y[H] = {};
  int t = 0;
  for (; t + Unroll <= len; t += Unroll) {
#pragma unroll
    for (int i = 0; i < Unroll; i++) {
      float e = __half2float(v[(i + t) * kv_width + col]);
#pragma unroll
      for (int u = 0; u < H; u++) y[u] += z[u * context + t + i] * e;
    }
  }
  for (; t < len; t++) {
    float e = __half2float(v[t * kv_width + col]);
#pragma unroll
    for (int u = 0; u < H; u++) y[u] += z[u * context + t] * e;
  }
#pragma unroll
  for (int u = 0; u < H; u++) {
    out[u * 256 + col] =
        __float2half_rn(y[u] * inv[u] * sigmoid(__half2float(gate[u * 512 + col])));
  }
}

constexpr int factor = query_heads / kv_heads;
template <int H>
__global__ void causal(const float* query, const half* kv, const half* raw, half* out,
                       const int* offset, const int2* rows) {
  static_assert(factor % H == 0);
  __shared__ float scores[H * context];
  const int row = blockIdx.y, h = blockIdx.x * H, len = select_row(kv, offset, rows, row) + 1;
  const half* k = kv + (h / factor) * 256;
  dots<H>(query + row * q_width + h * 256, k, scores, 0, len);
  __syncthreads();
  weighted<H, 16>(scores, k + context * kv_width, raw + row * projected + h * 512 + 256,
                  out + row * q_width + h * 256, len, threadIdx.x);
}

constexpr int key_tile = 64, col_tile = 64;
__global__ void score_rows(const float* query, const half* kv, float* scores, const int* pos,
                           const int2* rows) {
  const int row = blockIdx.y, h = blockIdx.x / (context / key_tile);
  const int len = select_row(kv, pos, rows, row) + 1,
            start = (blockIdx.x % (context / key_tile)) * key_tile;
  if (start >= len) return;
  dots<1>(query + row * q_width + h * 256, kv + (h / factor) * 256,
          scores + (row * query_heads + h) * context, start, min(start + key_tile, len));
}

__global__ void apply_scores(const float* scratch, const half* kv, const half* raw, half* out,
                             const int* pos, const int2* rows) {
  constexpr int slices = 256 / col_tile;
  const int h = blockIdx.x / slices, j = threadIdx.x, row = blockIdx.y,
            len = select_row(kv, pos, rows, row) + 1;
  __shared__ float z[context];
  const auto* g = scratch + (row * query_heads + h) * context;
  for (int p = j; p < len; p += 256) z[p] = g[p];
  // Each thread reads back its own entries in the first reduction.
  const int col = j < col_tile ? j + (blockIdx.x % slices) * col_tile : -1;
  weighted<1, 32>(z, kv + context * kv_width + (h / factor) * 256,
                  raw + row * projected + h * 512 + 256, out + row * q_width + h * 256, len, col);
}
}  // namespace
}  // namespace qwen

extern "C" int infer_four_attention(const half* raw, const float* qnorm, const float* knorm,
                                    float* query, half* kv, half* out, const int* offset, int m,
                                    cudaStream_t s, float* scores, const int2* rows) {
  using namespace qwen;
  normalize_qk<<<dim3(18, m), 256, 0, s>>>(raw, qnorm, knorm, query, kv, offset, rows);
  if (m <= 4) {
    score_rows<<<dim3(query_heads * (context / key_tile), m), 256, 0, s>>>(query, kv, scores,
                                                                           offset, rows);
    apply_scores<<<dim3(query_heads * (256 / col_tile), m), 256, 0, s>>>(scores, kv, raw, out,
                                                                         offset, rows);
  } else if (m < 24) {
    causal<1><<<dim3(query_heads, m), 256, 0, s>>>(query, kv, raw, out, offset, rows);
  } else {
    causal<4><<<dim3(query_heads / 4, m), 256, 0, s>>>(query, kv, raw, out, offset, rows);
  }
  return cudaGetLastError();
}
