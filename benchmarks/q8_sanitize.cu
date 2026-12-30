// Link with crates/infer-candle/native/q8.cu and run under compute-sanitizer.
// Memory and synchronization checks only. The Rust tests check actual values.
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
int main() {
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
