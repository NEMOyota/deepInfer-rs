#include "common.cuh"
namespace qwen {
namespace {
constexpr int channels = 8192, projected = 12288;
// Both head sets are in GGUF order. The V heads form two adjacent sets
// of 16 heads, so V head h belongs to Q/K head h % 16.
__global__ void filter(const half* qkvz, const float* weight, const half* tail, float* out) {
  int row = blockIdx.y;
  int channel = blockIdx.x * 128 + threadIdx.x;
  const float4 w = reinterpret_cast<const float4*>(weight)[channel];
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int t = row + j - 3;
    float x =
        __half2float(t < 0 ? tail[(t + 3) * channels + channel] : qkvz[t * projected + channel]);
    sum += x * (j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w);
  }
  float a = silu(sum);
  if (blockIdx.x < 32) {
    a *= rsqrtf(block<128>(a * a) + eps);
  }
  out[row * channels + channel] = a;
}
__global__ void tail_update(half* tail, const half* qkvz, int m) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  // Old samples move to smaller offsets, so an in-order update is safe.
#pragma unroll
  for (int j = 0; j < 3; j++) {
    int t = m + j - 3;
    tail[j * channels + c] = t < 0 ? tail[(t + 3) * channels + c] : qkvz[t * projected + c];
  }
}
__global__ void gate(const half* ba, const float* bias, const float* neg_a, float2* gb, int m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 32 * m) return;
  int h = i % 32, off = i / 32 * 64 + h;
  float beta = sigmoid(__half2float(ba[off]));
  float a = __half2float(ba[off + 32]) + bias[h];
  float sp = fmaxf(a, 0.f) + log1pf(__expf(-fabsf(a)));
  gb[i] = make_float2(__expf(sp * neg_a[h]), beta);
}
// A warp keeps one column of the recurrent state resident for the entire
// chunk. A column has 128 elements and is contiguous in key order.
__global__ void update(float4* state, const float* qkv, const float2* gb, float* out, int m) {
  int col = blockIdx.x * 4 + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int h = col / dim;
  float4 s = state[col * 32 + lane];
  for (int i = 0; i < m; i++) {
    const auto* qk = reinterpret_cast<const float4*>(qkv + i * channels);
    int f = (h % 16) * 32 + lane;
    float4 q = qk[f], k = qk[f + 512];
    float v = qkv[i * channels + 4096 + col];
    float2 a = gb[i * 32 + h];
    s.x *= a.x;
    s.y *= a.x;
    s.z *= a.x;
    s.w *= a.x;
    float pred = warp_sum(s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w);
    float diff = (v - pred) * a.y;
    s.x += k.x * diff;
    s.y += k.y * diff;
    s.z += k.z * diff;
    s.w += k.w * diff;
    float y = warp_sum(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w);
    if (lane == 0) out[i * 4096 + col] = y * 0.08838834764831845f;
  }
  state[col * 32 + lane] = s;
}
__global__ void norm_gate(const float* x, const float* w, const half* qkvz, half* out) {
  int i = blockIdx.x * dim + threadIdx.x;
  int row = blockIdx.x / 32;
  float y = x[i];
  float r = rsqrtf(block<128>(y * y) * (1.f / 128) + eps);
  // Qwen4-Exp uses a sigmoid at the output of the delta net.
  float z = __half2float(qkvz[row * projected + channels + (i % 4096)]);
  out[i] = __float2half_rn(y * r * w[threadIdx.x] * sigmoid(z));
}
}  // namespace
}  // namespace qwen
extern "C" int infer_four_recurrent(const half* qkvz, const half* ba, const float* weights,
                                    const float* bias, const float* neg_a, const float* norm,
                                    half* tail, float4* state, float* filtered, float2* gb,
                                    float* pre, half* out, int m, cudaStream_t stream) {
  using namespace qwen;
  filter<<<dim3(64, m), 128, 0, stream>>>(qkvz, weights, tail, filtered);
  tail_update<<<32, 256, 0, stream>>>(tail, qkvz, m);
  gate<<<(m * 32 + 127) / 128, 128, 0, stream>>>(ba, bias, neg_a, gb, m);
  update<<<1024, 128, 0, stream>>>(state, filtered, gb, pre, m);
  norm_gate<<<m * 32, 128, 0, stream>>>(pre, norm, qkvz, out);
  return cudaGetLastError();
}
