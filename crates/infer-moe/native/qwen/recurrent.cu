#include "common.cuh"
namespace qwen {
namespace {
constexpr int channels = 8192, projected = 12288;
// Both head sets are in GGUF order. The V heads form two adjacent sets
// of 16 heads, so V head h belongs to Q/K head h % 16.
__global__ void filter(const half* qkvz, const float* weight, const half* tail, float* out,
                       const int2* rows) {
  int row = blockIdx.y;
  // In a decode group each row continues its own sequence. In a prompt,
  // later rows can instead read earlier rows of the same input.
  if (rows) tail += rows[row].x * 3 * channels;
  int channel = blockIdx.x * 128 + threadIdx.x;
  const float4 w = reinterpret_cast<const float4*>(weight)[channel];
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int t = (rows ? 0 : row) + j - 3;
    float x = __half2float(t < 0 ? tail[(t + 3) * channels + channel]
                                 : qkvz[(rows ? row : t) * projected + channel]);
    sum += x * (j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w);
  }
  float a = silu(sum);
  if (blockIdx.x < 32) {
    a *= rsqrtf(block<128>(a * a) + eps);
  }
  out[row * channels + channel] = a;
}
__global__ void tail_update(half* tail, const half* qkvz, int m, const int2* rows) {
  if (rows) {
    tail += rows[blockIdx.y].x * 3 * channels;
    qkvz += blockIdx.y * projected;
    m = 1;
  }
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
// Two columns per warp. A lane holds keys j..j+3 and j+64..j+67.
// Add their two dot products locally before the 8, 4, 2, 1 shuffles.
// This gives the same sum tree as a full warp starting with XOR 16.
__device__ __forceinline__ float column_dot(const float4 (&a)[2], const float4 (&b)[2]) {
  float t[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    t[i] = a[i].x * b[i].x + a[i].y * b[i].y + a[i].z * b[i].z + a[i].w * b[i].w;
  }
  float x = t[0] + t[1];
#pragma unroll
  for (int d = 8; d; d /= 2) x += __shfl_xor_sync(0xffffffffu, x, d, 16);
  return x;
}

__global__ void update(float4* __restrict__ state, const float* __restrict__ qkv,
                       const float2* __restrict__ gb, float* __restrict__ out, int m,
                       const int2* rows) {
  if (rows) {
    const int row = blockIdx.y;
    state += rows[row].x * (recurrent_heads * dim * dim / 4);
    qkv += row * channels;
    gb += row * recurrent_heads;
    out += row * recurrent_heads * dim;
    m = 1;
  }
  int col = blockIdx.x * 4 + threadIdx.x / 16;
  int lane = threadIdx.x % 16, h = col / dim;
  float4 s[2] = {state[col * 32 + lane], state[col * 32 + lane + 16]};
#pragma unroll 1
  for (int t = 0; t < m; t++) {
    const auto* qk = reinterpret_cast<const float4*>(qkv + t * channels);
    int f = (h % qk_heads) * 32 + lane;
    float4 q[2] = {qk[f], qk[f + 16]};
    float4 k[2] = {qk[f + 512], qk[f + 512 + 16]};
    float2 a = gb[t * 32 + h];
    float v = qkv[t * channels + 4096 + col];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      s[i].x *= a.x;
      s[i].y *= a.x;
      s[i].z *= a.x;
      s[i].w *= a.x;
    }
    float diff = (v - column_dot(s, k)) * a.y;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      s[i].x += k[i].x * diff;
      s[i].y += k[i].y * diff;
      s[i].z += k[i].z * diff;
      s[i].w += k[i].w * diff;
    }
    float y = column_dot(s, q);
    if (lane == 0) out[t * 4096 + col] = y * 0.08838834764831845f;
  }
  state[col * 32 + lane] = s[0];
  state[col * 32 + lane + 16] = s[1];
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
                                    float* pre, half* out, int m, cudaStream_t stream,
                                    const int2* rows) {
  using namespace qwen;
  filter<<<dim3(64, m), 128, 0, stream>>>(qkvz, weights, tail, filtered, rows);
  tail_update<<<dim3(32, rows ? m : 1), 256, 0, stream>>>(tail, qkvz, m, rows);
  gate<<<(m * 32 + 127) / 128, 128, 0, stream>>>(ba, bias, neg_a, gb, m);
  update<<<dim3(1024, rows ? m : 1), 64, 0, stream>>>(state, filtered, gb, pre, m, rows);
  norm_gate<<<m * 32, 128, 0, stream>>>(pre, norm, qkvz, out);
  return cudaGetLastError();
}
