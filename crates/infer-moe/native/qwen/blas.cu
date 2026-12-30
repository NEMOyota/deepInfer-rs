#include <cublas_v2.h>
#include <cuda_fp16.h>
// Unquantized projections share a handle and a user-managed workspace, set
// once before any capture. The row-major weights are stored as [N,K].
extern "C" int infer_four_handle(cublasHandle_t* handle, void* space, size_t bytes,
                                 cudaStream_t stream) {
  auto e = cublasCreate(handle);
  if (e != CUBLAS_STATUS_SUCCESS) return e;
  e = cublasSetStream(*handle, stream);
  if (e == CUBLAS_STATUS_SUCCESS) e = cublasSetWorkspace(*handle, space, bytes);
  if (e != CUBLAS_STATUS_SUCCESS) {
    cublasDestroy(*handle);
    *handle = nullptr;
  }
  return e;
}
extern "C" void infer_four_destroy(cublasHandle_t handle) { cublasDestroy(handle); }
extern "C" int infer_four_mm(cublasHandle_t handle, const half* w, const half* x, float* y, int m,
                             int n, int k) {
  const float alpha = 1.f, beta = 0.f;
  return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha, w, CUDA_R_16F, k, x,
                      CUDA_R_16F, k, &beta, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                      CUBLAS_GEMM_DEFAULT);
}
