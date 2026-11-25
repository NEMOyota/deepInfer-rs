// Thin adapter to FlashInfer v0.2.5 (Apache-2.0), linked at build time.
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>
#include <cstdio>
#include <exception>

extern "C" int infer_paged(uint64_t q, uint64_t k, uint64_t v, uint64_t out,
                           uint64_t metadata, int batch, int indices, int tiles,
                           int heads, int kv_heads, int page_size, cudaStream_t stream,
                           char* error, size_t capacity) noexcept {
  using namespace flashinfer;
  using Params = BatchPrefillPagedParams<half, half, half, int32_t>;
  using Variant = DefaultAttention<false, false, false, false>;
  try {
    auto qo = reinterpret_cast<int32_t*>(metadata);
    auto kv = qo + batch + 1;
    auto last = kv + batch + 1;
    auto pages = last + batch;
    paged_kv_t<half, int32_t> pool(kv_heads, page_size, 64, batch, QKVLayout::kNHD,
        reinterpret_cast<half*>(k), reinterpret_cast<half*>(v), pages, kv, last);
    Params p(reinterpret_cast<half*>(q), pool, nullptr, qo, nullptr, nullptr,
             reinterpret_cast<half*>(out), nullptr, nullptr, heads, heads * 64, 64,
             -1, 0.f, 0.125f, 1.f, 1.f);
    p.request_indices = pages + indices;
    p.qo_tile_indices = p.request_indices + tiles;
    p.kv_tile_indices = p.qo_tile_indices + tiles;
    p.kv_chunk_size_ptr = p.kv_tile_indices + tiles;
    p.o_indptr = qo;
    p.padded_batch_size = tiles;
    auto status = BatchPrefillWithPagedKVCacheDispatched<16, 64, 64, PosEncodingMode::kNone,
        false, MaskMode::kCausal, Variant>(p, static_cast<half*>(nullptr), nullptr, stream);
    if (status == cudaSuccess) return 0;
    std::snprintf(error, capacity, "%s", cudaGetErrorString(status));
  } catch (const std::exception& e) {
    std::snprintf(error, capacity, "%s", e.what());
  } catch (...) {
    std::snprintf(error, capacity, "unknown C++ exception");
  }
  return 1;
}
