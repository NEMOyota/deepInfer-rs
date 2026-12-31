// Minimal synthetic Q6_K buffers for memcheck, synccheck and racecheck.
// Last rank of a 2 x 2 EP/TP grid. Include a partial 256-value superblock,
// empty experts, jobs crossing 256 route IDs, and a final partial row tile.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" int infer_six_pack(const uint8_t*, uint32_t*, int, int, int, int, int, int, int,
                              cudaStream_t);
extern "C" int infer_six_run(const uint32_t*, const uint32_t*, const uint32_t*, const half*,
                             const int*, const float*, int*, half*, half*, void*, int, int, int,
                             int, int, int, int, int, float, cudaStream_t);
extern "C" int infer_six_expand(const half*, float*, int, float, cudaStream_t);
static void ok(int rc) {
  if (rc) {
    fprintf(stderr, "CUDA error %d\n", rc);
    abort();
  }
}
template <typename T>
T* buffer(size_t n) {
  T* p = nullptr;
  ok(cudaMalloc(&p, n * sizeof(T)));
  ok(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}
int main() {
  constexpr int h = 256, d = 128, e = 9, top = 8, max_m = 33;
  auto src = buffer<uint8_t>(e * h * 210);
  auto w = buffer<uint32_t>(e * h * d / 32 * 7);
  auto dw = buffer<uint32_t>(e * h * d / 32 * 7);
  auto x = buffer<half>(max_m * h);
  auto ids = buffer<int>(max_m * top);
  auto prob = buffer<float>(max_m * top);
  auto y = buffer<float>(max_m * h);
  auto mid = buffer<half>(max_m * top * d);
  auto outputs = buffer<half>(max_m * top * h);
  auto tasks = buffer<int>(1 + 9 * max_m * top);
  ok(infer_six_pack(src, w, e, d, h, h, h, d, 0, nullptr));
  ok(infer_six_pack(src, dw, e, h, d, h, h, 0, d, nullptr));
  std::vector<int> selected(max_m * top);
  for (size_t i = 0; i < selected.size(); i++) selected[i] = e + i % top;
  ok(cudaMemcpy(ids, selected.data(), selected.size() * sizeof(int), cudaMemcpyHostToDevice));
  for (int m : {1, 33}) {
    ok(infer_six_run(w, w, dw, x, ids, prob, tasks, mid, outputs, y, m, h, d, top, e, e, m > 1, 0,
                     0.f, nullptr));
    ok(infer_six_run(w, w, dw, x, ids, prob, tasks, mid, outputs, x, m, h, d, top, e, e, m > 1, 0,
                     .25f, nullptr));
    ok(infer_six_expand(x, y, m * h, 4.f, nullptr));
    ok(cudaDeviceSynchronize());
  }
  int count = 0;
  ok(cudaMemcpy(&count, tasks, sizeof(count), cudaMemcpyDeviceToHost));
  assert(count == top * ((max_m + 15) / 16));
  for (void* p : std::vector<void*>{src, w, dw, x, ids, prob, y, mid, outputs, tasks})
    ok(cudaFree(p));
  puts("Q6_K synthetic expert checks passed");
}
