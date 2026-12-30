// Thin adapter to FlashInfer v0.2.5 (Apache-2.0), linked at build time.
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>
#include <cmath>
#include <cstdio>
#include <exception>

template<int D>
static int paged(uint64_t q, uint64_t k, uint64_t v, uint64_t out,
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
    paged_kv_t<half, int32_t> pool(kv_heads, page_size, D, batch, QKVLayout::kNHD,
        reinterpret_cast<half*>(k), reinterpret_cast<half*>(v), pages, kv, last);
    Params p(reinterpret_cast<half*>(q), pool, nullptr, qo, nullptr, nullptr,
             reinterpret_cast<half*>(out), nullptr, nullptr, heads, heads * D, D,
             -1, 0.f, 1.f / std::sqrt(static_cast<float>(D)), 1.f, 1.f);
    p.request_indices = pages + indices;
    p.qo_tile_indices = p.request_indices + tiles;
    p.kv_tile_indices = p.qo_tile_indices + tiles;
    p.kv_chunk_size_ptr = p.kv_tile_indices + tiles;
    p.o_indptr = qo;
    p.padded_batch_size = tiles;
    auto status = BatchPrefillWithPagedKVCacheDispatched<16, D, D, PosEncodingMode::kNone,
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

extern "C" int infer_paged(uint64_t q, uint64_t k, uint64_t v, uint64_t out,
                           uint64_t metadata, int batch, int indices, int tiles,
                           int heads, int kv_heads, int dim, int page_size,
                           cudaStream_t stream, char* error, size_t capacity) noexcept {
  if (dim != 64 && dim != 128) {
    std::snprintf(error, capacity, "unsupported attention dimension %d", dim);
    return 1;
  }
  auto launch = dim == 64 ? paged<64> : paged<128>;
  return launch(q, k, v, out, metadata, batch, indices, tiles, heads,
                kv_heads, page_size, stream, error, capacity);
}
