// Shared CPU/GPU placement and KV precision for the two llama.cpp checks.
#pragma once
#include "llama.h"
#include "ggml-cpu.h"
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace q4 {
inline void require(bool ok, const std::string& reason) {
  if (!ok) throw std::runtime_error(reason);
}
inline std::vector<llama_token> tokens(std::istream& f, int vocab) {
  std::string line;
  std::getline(f, line);
  std::istringstream input(line);
  std::vector<llama_token> result;
  for (int n; input >> n;) {
    require(n >= 0 && n < vocab, "invalid input token");
    result.push_back(n);
  }
  require(input.eof(), "invalid input line");
  return result;
}
inline auto load(const char* path) {
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
  static const llama_model_tensor_buft_override host[] = {
      {"per_layer_token_embd.*", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
  mp.tensor_buft_overrides = host;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(path, mp), llama_model_free);
  require(bool(model), "load failed");
  return model;
}

inline llama_context_params options(uint32_t n_batch, uint32_t ubatch) {
  auto cp = llama_context_default_params();
  cp.n_ctx = 2048;
  cp.n_batch = n_batch;
  cp.n_ubatch = ubatch;
  cp.n_threads = cp.n_threads_batch = 4;
  cp.n_seq_max = 1;
  cp.kv_unified = true;
  cp.offload_kqv = true;
  cp.type_k = cp.type_v = GGML_TYPE_F16;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.no_perf = true;
  return cp;
}
}  // namespace q4
