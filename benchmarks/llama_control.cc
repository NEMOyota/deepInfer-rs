// Engine-level control, built against the exact llama.cpp headers of the runtime.
// The caller freezes the order and token counts of each scheduler step. Nothing
// from a competing backend's generated text is consumed, even after a fork.
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

struct Session {
  llama_model *model = nullptr;
  llama_context *ctx = nullptr;
  llama_batch batch{};
  int budget = 0;
  int capacity = 0;
  bool backend_sampling = false;
  std::vector<llama_sampler_seq_config> samplers;

  ~Session() {
    if (batch.token) llama_batch_free(batch);
    if (ctx) llama_free(ctx);
    for (auto &entry : samplers) llama_sampler_free(entry.sampler);
    if (model) llama_model_free(model);
    llama_backend_free();
  }

  void init(const char *path, int gpus, int sequences, int context, int work, int ubatch,
            bool backend) {
    require(gpus >= 1 && sequences >= 1 && context >= 1 && work >= 1 && ubatch >= 1,
            "bad geometry");
    ggml_backend_load_all();
    llama_backend_init();
    require(llama_supports_gpu_offload(), "no GPU offload support");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode = gpus == 1 ? LLAMA_SPLIT_MODE_NONE : LLAMA_SPLIT_MODE_TENSOR;
    model = llama_model_load_from_file(path, mp);
    require(model, "llama.cpp failed to load model");
    for (int i = 0; i < sequences; ++i) {
      auto chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
      llama_sampler_chain_add(chain, llama_sampler_init_greedy());
      samplers.push_back({i, chain});
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_batch = work;
    cp.n_ubatch = ubatch;
    cp.n_seq_max = sequences;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.kv_unified = true;
    cp.offload_kqv = true;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    if (backend) {
      cp.samplers = samplers.data();
      cp.n_samplers = samplers.size();
    }
    ctx = llama_init_from_model(model, cp);
    require(ctx, "failed to create llama.cpp context");
    batch = llama_batch_init(work, 0, 1);
    budget = work;
    capacity = sequences;
    backend_sampling = backend;
    fprintf(stderr,
            "control version=%s sequences=%d n_ctx=%u n_batch=%u n_ubatch=%u backend_sampling=%d\n",
            llama_version(), sequences, llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx),
            backend);
  }
};
}  // namespace

extern "C" void *control_open(const char *path, int gpus, int sequences, int context, int work,
                              int ubatch, int backend) {
  try {
    auto s = std::make_unique<Session>();
    s->init(path, gpus, sequences, context, work, ubatch, backend);
    return s.release();
  } catch (const std::exception &e) {
    fprintf(stderr, "control_open: %s\n", e.what());
    return nullptr;
  }
}
extern "C" void control_close(void *ptr) { delete static_cast<Session *>(ptr); }

// Each packet begins with its number of rows, followed by (sequence, start,
// tokens, sample). Prompts are flattened in sequence order.
extern "C" int64_t control_run(void *ptr, int count, int length, const int *sizes,
                               const int *prompts, const int *plan, int elements, int *tokens,
                               int64_t *stamps) {
  try {
    auto &s = *static_cast<Session *>(ptr);
    require(count > 0 && count <= s.capacity && length > 0, "invalid batch");
    auto &b = s.batch;
    std::vector<int> offsets(count + 1, 0), produced(count, 0), positions(count, 0);
    std::vector<std::pair<int, int>> samples;
    samples.reserve(count);
    llama_synchronize(s.ctx);
    llama_memory_clear(llama_get_memory(s.ctx), false);
    for (int i = 0; i < count; ++i) {
      llama_sampler_reset(s.samplers[i].sampler);
      offsets[i + 1] = offsets[i] + sizes[i];
    }
    const auto begin = Clock::now();
    auto us = [&]() {
      return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - begin).count();
    };
    for (int p = 0; p < elements;) {
      const int rows = plan[p++];
      require(rows > 0 && rows <= count && rows <= (elements - p) / 4, "bad packet");
      b.n_tokens = 0;
      samples.clear();
      for (int r = 0; r < rows; ++r) {
        const int id = plan[p++], start = plan[p++], n = plan[p++], sample = plan[p++];
        require(
            id >= 0 && id < count && positions[id] == start && n > 0 && n <= s.budget - b.n_tokens,
            "bad row");
        const bool decode = start >= sizes[id];
        require(decode ? (n == 1 && produced[id] > 0 && sample)
                       : (n <= sizes[id] - start && (sample != 0) == (start + n == sizes[id])),
                "bad prefix");
        positions[id] += n;
        for (int j = 0; j < n; ++j) {
          const int i = b.n_tokens++;
          b.token[i] =
              decode ? tokens[id * length + produced[id] - 1] : prompts[offsets[id] + start + j];
          b.pos[i] = start + j;
          b.n_seq_id[i] = 1;
          b.seq_id[i][0] = id;
          b.logits[i] = sample && j == n - 1;
          if (b.logits[i]) samples.emplace_back(id, i);
        }
      }
      require(llama_decode(s.ctx, b) == 0, "llama_decode failed");
      for (auto [id, i] : samples) {
        require(produced[id] < length, "decode too long");
        auto *chain = s.samplers[id].sampler;
        int token;
        if (s.backend_sampling) {
          token = llama_get_sampled_token_ith(s.ctx, i);
          require(token != LLAMA_TOKEN_NULL, "backend sampler did not return a token");
          llama_sampler_accept(chain, token);
        } else {
          token = llama_sampler_sample(chain, s.ctx, i);
        }
        require(token >= 0 && token < llama_vocab_n_tokens(llama_model_get_vocab(s.model)),
                "invalid token");
        tokens[id * length + produced[id]] = token;
      }
      const auto now = us();
      for (auto [id, i] : samples) stamps[id * length + produced[id]++] = now;
    }
    const auto duration = us();
    for (int i = 0; i < count; ++i) require(produced[i] == length, "incomplete run");
    return duration;
  } catch (const std::exception &e) {
    fprintf(stderr, "control_run: %s\n", e.what());
    return -1;
  }
}
