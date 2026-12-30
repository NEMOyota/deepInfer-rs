// Thin adapter to FlashInfer v0.2.5 (Apache-2.0), linked at build time.
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>
#include <cmath>
#include <cstdio>
#include <exception>

// The v0.2.5 causal scheduler floors the end of each packed Q tile
// before choosing how many KV tiles to visit. If the Q tile cuts a GQA
// group, the last partial row can lose its diagonal. Use FlashInfer's
// custom-mask hook on affected batches. This needs no dense mask tensor.
using Standard = flashinfer::DefaultAttention<false, false, false, false>;
struct CausalByIndex : Standard {
  template <typename Params>
  __device__ CausalByIndex(const Params& p, uint32_t batch, uint8_t* memory)
      : Standard(p, batch, memory) {}

  template <typename Params>
  __device__ __forceinline__ bool LogitsMask(const Params&, uint32_t, uint32_t q_idx,
                                              uint32_t kv_idx, uint32_t, uint32_t) const {
    return kv_idx <= kv_len - qo_len + q_idx;
  }
};

template<int D, int TILE_Q>
static int paged(uint64_t q, uint64_t k, uint64_t v, uint64_t out,
                           uint64_t metadata, int batch, int indices, int tiles, int explicit_causal,
                           int heads, int kv_heads, int page_size, cudaStream_t stream,
                           char* error, size_t capacity) noexcept {
  using namespace flashinfer;
  using Params = BatchPrefillPagedParams<half, half, half, int32_t>;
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
    auto status = explicit_causal
        ? BatchPrefillWithPagedKVCacheDispatched<TILE_Q, D, D, PosEncodingMode::kNone,
              false, MaskMode::kCustom, CausalByIndex>(p, static_cast<half*>(nullptr), nullptr, stream)
        : BatchPrefillWithPagedKVCacheDispatched<TILE_Q, D, D, PosEncodingMode::kNone,
              false, MaskMode::kCausal, Standard>(p, static_cast<half*>(nullptr), nullptr, stream);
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
                           uint64_t metadata, int batch, int indices, int tiles, int explicit_causal,
                           int tile_q, int heads, int kv_heads, int dim, int page_size,
                           cudaStream_t stream, char* error, size_t capacity) noexcept {
  if (dim != 64 && dim != 128) {
    std::snprintf(error, capacity, "unsupported attention dimension %d", dim);
    return 1;
  }
  decltype(&paged<64, 16>) launch = nullptr;
  switch (tile_q) {
    case 16: launch = dim == 64 ? paged<64, 16> : paged<128, 16>; break;
    case 64: launch = dim == 64 ? paged<64, 64> : paged<128, 64>; break;
    case 128: launch = dim == 64 ? paged<64, 128> : paged<128, 128>; break;
    default:
      std::snprintf(error, capacity, "unsupported query tile %d", tile_q);
      return 1;
  }
  return launch(q, k, v, out, metadata, batch, indices, tiles, explicit_causal, heads,
                kv_heads, page_size, stream, error, capacity);
}
