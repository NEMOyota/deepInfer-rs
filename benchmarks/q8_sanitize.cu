// Link with crates/infer-q8/native/q8.cu and run under compute-sanitizer.
// Include deterministic dot-product checks for the ordered projections.
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <initializer_list>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>
extern "C" const char* infer_q8_pack(uint64_t raw, uint64_t dst, int n, int k, cudaStream_t stream);
extern "C" const char* infer_q8_linear(uint64_t weights, uint64_t x, uint64_t dst, int m, int n,
                                       int k, cudaStream_t stream);
#define WHEN(X)                                                  \
  if (auto e = (X)) {                                            \
    fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e)); \
    exit(1);                                                     \
  }
extern "C" const char* infer_q8_gather(uint64_t, uint64_t, uint64_t, int, int, int, cudaStream_t);
extern "C" const char* infer_q8_project(uint64_t, uint64_t, uint64_t, int, int, int, cudaStream_t);
extern "C" const char* infer_q8_ordered(uint64_t, uint64_t, uint64_t, int, int, int, cudaStream_t);

// Cross the CTA boundaries with nonuniform inputs and signed quantized weights.
// A row reduced alone must have the same bits as that row in a prefill tile.
// An independent CPU dot on the final row also catches skipped K tails.
void check_order(int n, int k) {
  constexpr int rows = 193;
  std::vector<uint8_t> q(n * k / 32 * 34);
  std::vector<half> x(rows * k);
  for (int i = 0; i < n * k / 32; ++i) {
    const half d = __float2half(float(1 + (i * 13 % 43)) / 8192);
    std::memcpy(q.data() + 34 * i, &d, 2);
    for (int j = 0; j < 32; ++j) q[34 * i + 2 + j] = (i * 137 + j * 17 + i * j) % 251;
  }
  for (int i = 0; i < rows * k; ++i) x[i] = __float2half(float((i * 31) % 139 - 69) / 128);
  uint8_t *raw, *w;
  half *a, *y;
  WHEN(cudaMalloc(&raw, q.size()));
  WHEN(cudaMalloc(&w, q.size()));
  WHEN(cudaMalloc(&a, x.size() * 2));
  WHEN(cudaMalloc(&y, rows * n * 2));
  WHEN(cudaMemcpy(raw, q.data(), q.size(), cudaMemcpyHostToDevice));
  WHEN(cudaMemcpy(a, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  if (infer_q8_pack(uint64_t(raw), uint64_t(w), n, k, 0)) exit(7);
  std::vector<half> expected(rows * n), got(rows * n);
  for (int chunk : {rows, 65, 33, 16, 1}) {
    for (int start = 0; start < rows; start += chunk) {
      int m = std::min(chunk, rows - start);
      if (infer_q8_ordered(uint64_t(w), uint64_t(a + start * k), uint64_t(y + start * n), m, n, k,
                           0))
        exit(8);
    }
    WHEN(cudaMemcpy(got.data(), y, got.size() * 2, cudaMemcpyDeviceToHost));
    if (chunk == rows) expected = got;
    if (std::memcmp(expected.data(), got.data(), got.size() * 2) != 0) {
      fprintf(stderr, "order changed at n=%d k=%d m=%d\\n", n, k, chunk);
      exit(9);
    }
  }
  for (int col : {0, n / 2, n - 1}) {
    double ref = 0;
    for (int i = 0; i < k; ++i) {
      const auto* p = q.data() + 34 * ((col * k + i) / 32);
      half d;
      std::memcpy(&d, p, 2);
      const half weight = __float2half(__half2float(d) * int8_t(p[2 + (i % 32)]));
      ref += double(__half2float(weight)) * __half2float(x[(rows - 1) * k + i]);
    }
    float actual = __half2float(got[(rows - 1) * n + col]);
    if (!std::isfinite(actual) || std::abs(actual - ref) > 0.001 * (1 + std::abs(ref))) {
      fprintf(stderr, "order reference failed n=%d k=%d col=%d %.8f vs %.8f\\n", n, k, col, actual,
              ref);
      exit(10);
    }
  }
  WHEN(cudaFree(raw));
  WHEN(cudaFree(w));
  WHEN(cudaFree(a));
  WHEN(cudaFree(y));
}

int main() {
  for (const auto& [n, k] : {std::pair{4096, 256},
                             {4096, 576},
                             {1056, 384},
                             {1024, 416},
                             {64, 1056},
                             {272, 4128},
                             {4112, 640}}) {
    check_order(n, k);
  }

  for (int n : {1, 15, 16, 17, 65}) {
    const int k = 96;
    int rows = 67, storage = ((n + 15) / 16) * 16;
    uint8_t *raw, *w, *act, *out;
    uint32_t* in;
    WHEN(cudaMalloc(&raw, n * k / 32 * 34));
    WHEN(cudaMalloc(&w, storage * k / 32 * 34));
    WHEN(cudaMalloc(&act, rows * k * 2));
    WHEN(cudaMalloc(&out, rows * n * 4));
    WHEN(cudaMalloc(&in, rows * 4));
    WHEN(cudaMemset(raw, 2, n * k / 32 * 34));
    uint32_t ids[67];
    for (int i = 0; i < rows; ++i) ids[i] = (n - 1 + i) % (n + 1);
    WHEN(cudaMemcpy(in, ids, rows * 4, cudaMemcpyHostToDevice));
    if (infer_q8_pack(uint64_t(raw), uint64_t(w), n, k, 0)) return 4;
    if (infer_q8_gather(uint64_t(w), uint64_t(in), uint64_t(act), rows, n, k, 0)) return 5;
    WHEN(cudaDeviceSynchronize());
    for (int m : {1, 8, 11, 17, 32, 33, 67}) {
      if (infer_q8_project(uint64_t(w), uint64_t(act), uint64_t(out), m, n, k, 0)) return 6;
      WHEN(cudaDeviceSynchronize());
    }
    WHEN(cudaFree(raw));
    WHEN(cudaFree(w));
    WHEN(cudaFree(act));
    WHEN(cudaFree(out));
    WHEN(cudaFree(in));
  }

  for (int n : {64, 1088}) {
    const int k = 384;
    constexpr int M = 513;
    uint8_t *raw, *pack, *act, *y;
    WHEN(cudaMalloc(&raw, n * k / 32 * 34));
    WHEN(cudaMalloc(&pack, n * k / 32 * 34));
    WHEN(cudaMalloc(&act, M * k * 2));
    WHEN(cudaMalloc(&y, M * n * 2));
    WHEN(cudaMemset(raw, 1, n * k / 32 * 34));
    WHEN(cudaMemset(act, 9, M * k * 2));
    if (infer_q8_pack(uint64_t(raw), uint64_t(pack), n, k, 0)) return 2;
    for (int m : {0, 1, 13, 32, 33, 35, 63, 64, 65, 128, 129, 257, 261, M}) {
      if (infer_q8_linear(uint64_t(pack), m ? uint64_t(act) : 0, uint64_t(y), m, n, k, 0)) return 3;
      WHEN(cudaDeviceSynchronize());
    }
    WHEN(cudaFree(raw));
    WHEN(cudaFree(pack));
    WHEN(cudaFree(act));
    WHEN(cudaFree(y));
  }
}
