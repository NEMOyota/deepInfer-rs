#include "common.cuh"
namespace qwen {
namespace {
// One warp reads one raw 34-byte Q8_0 block. The host already resolved
// the n-gram row IDs, and uploaded only those rows.
__global__ void dequant(const int8_t* blocks, half* out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int8_t* src = blocks + (i / 32) * 34;
  const float w = __half2float(*reinterpret_cast<const half*>(src));
  out[i] = __float2half_rn(w * float(src[2 + i % 32]));
}
__global__ void lookup(const float* kv, float* x, const float* wk, const float* wq, const float* wc,
                       float* convolved) {
  int row = blockIdx.x / 4, branch = blockIdx.x % 4;
  int off = blockIdx.x * hidden;
  const float* k = kv + row * 10240 + branch * hidden;
  const float* v = kv + row * 10240 + 8192;
  float dot = 0, ks = 0, qs = 0, vs = 0;
  float vals[8];
#pragma unroll
  for (int u = 0; u < 8; u++) {
    int i = u * 256 + threadIdx.x;
    float a = k[i], b = x[off + i], c = v[i];
    vals[u] = c;
    dot += a * wk[branch * hidden + i] * b * wq[branch * hidden + i];
    ks += a * a;
    qs += b * b;
    vs += c * c;
  }
  float ki = rsqrtf(block<256>(ks) / hidden + eps);
  float qi = rsqrtf(block<256>(qs) / hidden + eps);
  float prod = block<256>(dot) * ki * qi * 0.02209708691207961f;
  float mag = sqrtf(fmaxf(1e-6f, fabsf(prod)));
  float gate = sigmoid(prod == 0.f ? 0.f : copysignf(mag, prod));
  float vi = rsqrtf(block<256>(vs) * gate * gate / hidden + eps);
#pragma unroll
  for (int u = 0; u < 8; u++) {
    int i = u * 256 + threadIdx.x;
    float value = vals[u] * gate;
    x[off + i] += value;
    convolved[off + i] = value * vi * wc[branch * hidden + i];
  }
}
__global__ void dilated_add(const float* normalized, const half* w, float* x, const float* tail,
                            const int2* rows) {
  const int row = blockIdx.y;
  if (rows) tail += rows[row].x * 9 * 8192;
  const int ch = blockIdx.x * 256 + threadIdx.x;
  float a = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int t = (rows ? 0 : row) + 3 * j - 9;
    a += (t < 0 ? tail[(t + 9) * 8192 + ch] : normalized[(rows ? row : t) * 8192 + ch]) *
         __half2float(w[ch * 4 + j]);
  }
  x[row * 8192 + ch] += silu(a);
}
__global__ void remember(float* tail, const float* x, int m, const int2* rows) {
  if (rows) {
    tail += rows[blockIdx.y].x * 9 * 8192;
    x += blockIdx.y * 8192;
    m = 1;
  }
  int ch = blockIdx.x * 256 + threadIdx.x;
#pragma unroll
  for (int j = 0; j < 9; j++) {
    int t = m + j - 9;
    tail[j * 8192 + ch] = (t < 0 ? tail[(t + 9) * 8192 + ch] : x[t * 8192 + ch]);
  }
}
}  // namespace
}  // namespace qwen

extern "C" int infer_four_dequant(const int8_t* blocks, half* out, int m, cudaStream_t s) {
  qwen::dequant<<<8 * m, 256, 0, s>>>(blocks, out);
  return cudaGetLastError();
}
extern "C" int infer_four_lookup(const float* kv, float* x, const float* wk, const float* wq,
                                 const float* wc, const half* filter, float* normalized,
                                 float* tail, int m, cudaStream_t s, const int2* rows) {
  qwen::lookup<<<m * 4, 256, 0, s>>>(kv, x, wk, wq, wc, normalized);
  qwen::dilated_add<<<dim3(32, m), 256, 0, s>>>(normalized, filter, x, tail, rows);
  qwen::remember<<<dim3(32, rows ? m : 1), 256, 0, s>>>(tail, normalized, m, rows);
  return cudaGetLastError();
}
