#include "common.cuh"
namespace qwen {
namespace {
// Each residual stream has its own RMS and learned scale. Keep residuals
// in FP32 between layers. Only round at the next projection boundary.
__global__ void init(float* x, const half* emb) {
  const int row = blockIdx.x / 4;
  for (int j = threadIdx.x; j < hidden; j += 256)
    x[blockIdx.x * hidden + j] = __half2float(emb[row * hidden + j]);
}
__global__ void normalize(const float* x, const float* scale, half* out) {
  const int row = blockIdx.x, off = row * hidden, shift = (row % 4) * hidden;
  float tmp[8];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    float v = x[off + j * 256 + threadIdx.x];
    tmp[j] = v;
    sum += v * v;
  }
  float r = rsqrtf(block<256>(sum) / hidden + eps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int i = j * 256 + threadIdx.x;
    out[off + i] = __float2half_rn(tmp[j] * r * scale[shift + i]);
  }
}
__global__ void split(const half* proj, half* low, float* coeff, int stride) {
  const int row = blockIdx.x;
  const int i = threadIdx.x;
  const half* x = proj + row * stride;
  low[row * 256 + i] = __float2half_rn(silu(__half2float(x[i]) * .25f));
  if (i < 4 && stride > 256) coeff[row * 4 + i] = 2.f * sigmoid(__half2float(x[256 + i]) * .25f);
}
__global__ void mix(const half* x, const half* gate, half* y) {
  int row = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
  float v = 0.f;
#pragma unroll
  for (int p = 0; p < 4; p++) {
    int i = (4 * row + p) * hidden + j;
    v += __half2float(x[i]) * sigmoid(__half2float(gate[i]));
  }
  y[row * hidden + j] = __float2half_rn(v * .25f);
}
__global__ void combine(float* x, const float* coeff, const half* y, const float* routed,
                        const float* gate) {
  int row = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
  float value = __half2float(y[row * hidden + j]);
  if (routed) value = routed[row * hidden + j] + value * gate[row];
#pragma unroll
  for (int p = 0; p < 4; p++) {
    int i = (4 * row + p) * hidden + j;
    x[i] += value * coeff[row * 4 + p];
  }
}
__global__ void shared_swiglu(const half* z, half* y) {
  int row = blockIdx.x / 2, j = (blockIdx.x % 2) * 256 + threadIdx.x;
  const half* x = z + row * 1024;
  y[row * 512 + j] = __float2half_rn(silu(__half2float(x[j])) * __half2float(x[j + 512]));
}
// Warp-local stable top-8. Each lane retains eight scores. After each
// election only the winning lane invalidates the corresponding value.
__global__ void select(const float* scores, int* ids, float* prob, float* gate) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* x = scores + row * 257;
  if (lane == 0) gate[row] = sigmoid(x[256]);
  float v[8], winners[8];
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = x[lane + i * 32];
  float total = 0.f, high = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int id = lane;
    float best = v[0];
#pragma unroll
    for (int a = 1; a < 8; a++) {
      if (v[a] > best) {
        best = v[a];
        id = lane + a * 32;
      }
    }
#pragma unroll
    for (int s = 16; s; s /= 2) {
      float b = __shfl_xor_sync(0xffffffffu, best, s);
      int r = __shfl_xor_sync(0xffffffffu, id, s);
      if (b > best || (b == best && r < id)) {
        best = b;
        id = r;
      }
    }
    if (lane == 0) ids[row * 8 + j] = id;
    if (j == 0) high = best;
    winners[j] = __expf(best - high);
    total += winners[j];
#pragma unroll
    for (int a = 0; a < 8; a++)
      if (lane + 32 * a == id) v[a] = -CUDART_INF_F;
  }
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < 8; i++) prob[row * 8 + i] = winners[i] / total;
  }
}
}  // namespace
}  // namespace qwen

extern "C" int infer_four_init(float* x, const half* emb, int m, cudaStream_t s) {
  qwen::init<<<m * 4, 256, 0, s>>>(x, emb);
  return cudaGetLastError();
}
extern "C" int infer_four_norm(const float* x, const float* scale, half* out, int m,
                               cudaStream_t s) {
  qwen::normalize<<<m * 4, 256, 0, s>>>(x, scale, out);
  return cudaGetLastError();
}
extern "C" int infer_four_split(const half* x, half* y, float* coeff, int stride, int m,
                                cudaStream_t s) {
  qwen::split<<<m, 256, 0, s>>>(x, y, coeff, stride);
  return cudaGetLastError();
}
extern "C" int infer_four_mix(const half* x, const half* gate, half* out, int m, cudaStream_t s) {
  qwen::mix<<<dim3(8, m), 256, 0, s>>>(x, gate, out);
  return cudaGetLastError();
}
extern "C" int infer_four_combine(float* x, const float* coeff, const half* y, const float* routed,
                                  const float* gate, int m, cudaStream_t s) {
  qwen::combine<<<dim3(8, m), 256, 0, s>>>(x, coeff, y, routed, gate);
  return cudaGetLastError();
}
extern "C" int infer_four_select(const float* scores, int* ids, float* prob, float* gate, int m,
                                 cudaStream_t s) {
  qwen::select<<<m, 32, 0, s>>>(scores, ids, prob, gate);
  return cudaGetLastError();
}
extern "C" int infer_four_shared(const half* x, half* out, int m, cudaStream_t s) {
  qwen::shared_swiglu<<<2 * m, 256, 0, s>>>(x, out);
  return cudaGetLastError();
}
