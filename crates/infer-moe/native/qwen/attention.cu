#include "common.cuh"

namespace qwen {
namespace {
constexpr int kv_width = kv_heads * head_dim, q_width = query_heads * head_dim;
constexpr int projected = 2 * q_width + 2 * kv_width;

// The text input has one position for all rotary sections. The first 64
// coordinates form 32 pairs. Other head channels only receive RMSNorm.
__global__ void normalize_qk(const half* raw, const float* qnorm, const float* knorm, float* query,
                             half* kv, const int* offset) {
  const int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
  const int pos = *offset + t;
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
// Up to 2048 visible positions all keys fit the model's selection budget.
// Each CTA handles one head of a query row, without materializing a full
// [queries,keys] tensor in global memory.
__global__ void causal(const float* query, const half* kv, const half* raw, half* out,
                       const int* offset) {
  __shared__ float scores[context];
  const int row = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
  const int lane = j % 32;
  const int len = *offset + row + 1;
  const int kh = h / (query_heads / kv_heads);
  const float* q = query + row * q_width + h * 256;
  const half* k = kv + kh * 256;
  const half* v = k + context * kv_width;
  float4 a = reinterpret_cast<const float4*>(q)[lane * 2];
  float4 b = reinterpret_cast<const float4*>(q)[lane * 2 + 1];
  for (int t = j / 32; t < len; t += 8) {
    const auto* x = reinterpret_cast<const half2*>(k + t * kv_width) + lane * 4;
    float2 k0 = __half22float2(x[0]), k1 = __half22float2(x[1]);
    float2 k2 = __half22float2(x[2]), k3 = __half22float2(x[3]);
    float dot = warp_sum(a.x * k0.x + a.y * k0.y + a.z * k1.x + a.w * k1.y + b.x * k2.x +
                         b.y * k2.y + b.z * k3.x + b.w * k3.y);
    if (lane == 0) scores[t] = dot * (1.f / 16.f);
  }
  __syncthreads();
  float top = -CUDART_INF_F;
  for (int t = j; t < len; t += 256) top = fmaxf(top, scores[t]);
  top = block<256, true>(top);
  float sum = 0;
  for (int t = j; t < len; t += 256) {
    const float x = __expf(scores[t] - top);
    scores[t] = x;
    sum += x;
  }
  float inv = 1.f / block<256>(sum);
  float y = 0;
  for (int t = 0; t < len; t++) y += scores[t] * __half2float(v[t * kv_width + j]);
  const float gate = __half2float(raw[row * projected + h * 512 + 256 + j]);
  out[row * q_width + h * 256 + j] = __float2half_rn(y * inv * sigmoid(gate));
}
}  // namespace
}  // namespace qwen
extern "C" int infer_four_attention(const half* raw, const float* qnorm, const float* knorm,
                                    float* query, half* kv, half* out, const int* offset, int m,
                                    cudaStream_t s) {
  using namespace qwen;
  normalize_qk<<<dim3(18, m), 256, 0, s>>>(raw, qnorm, knorm, query, kv, offset);
  causal<<<dim3(16, m), 256, 0, s>>>(query, kv, raw, out, offset);
  return cudaGetLastError();
}
