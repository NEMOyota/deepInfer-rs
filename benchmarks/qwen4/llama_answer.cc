// Greedy reference for independent, pretokenized single turns.
#include "llama_common.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <string_view>

namespace {
using namespace std;
using q4::require;
using q4::tokens;
int run(int argc, char** argv) {
  require(argc == 4, "answer MODEL TURNS.ids MAX_NEW");
  int limit = stoi(argv[3]);
  require(limit > 0 && limit <= 2048, "bad limit");
  ggml_backend_load_all();
  llama_backend_init();
  require(llama_supports_gpu_offload(), "GPU offload unavailable");
  auto model = q4::load(argv[1]);
  int nv = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
  ifstream f(argv[2]);
  require(bool(f), "token file missing");
  auto cp = q4::options(2048, 512);
  unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp),
                                                       llama_free);
  require(bool(ctx), "context creation failed");

  auto v = llama_model_get_vocab(model.get());
  for (int id = 0; f.peek() != EOF; id++) {
    auto ids = tokens(f, nv);
    require(!ids.empty() && ids.size() + limit - 1 <= 2048, "invalid input");
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    vector<llama_token> out;
    out.reserve(limit);
    string why = "length";
    llama_token stop = -1;
    for (int j = 0; j < limit; j++) {
      auto b = j == 0 ? llama_batch_get_one(ids.data(), ids.size())
                      : llama_batch_get_one(&out.back(), 1);
      require(!llama_decode(ctx.get(), b), "decode");
      const auto* logits = llama_get_logits_ith(ctx.get(), -1);
      require(logits != nullptr, "missing logits");
      int best = 0;
      for (int i = 0; i < nv; i++) {
        require(isfinite(logits[i]), "invalid score");
        if (logits[i] > logits[best]) best = i;
      }
      if (llama_vocab_is_control(v, best) || llama_vocab_is_eog(v, best)) {
        stop = best;
        why = best == llama_vocab_eos(v) ||
                      std::string_view(llama_vocab_get_text(v, best)) == "<|endoftext|>"
                  ? "stop"
                  : "control";
        break;
      }
      out.push_back(best);
    }
    cout << "{\"row\":" << id << ",\"prompt_tokens\":" << ids.size() << ",\"ids\":[";
    string text;
    for (size_t i = 0; i < out.size(); i++) {
      if (i) cout << ",";
      cout << out[i];
      char buf[4096];
      int n = llama_token_to_piece(v, out[i], buf, sizeof(buf), 0, false);
      require(n >= 0, "invalid token piece");
      text.append(buf, n);
    }
    cout << "],\"reason\":\"" << why << "\",\"stop\":" << stop << ",\"hex\":\"";
    constexpr auto hex = "0123456789abcdef";
    for (unsigned char ch : text) cout << hex[ch >> 4] << hex[ch & 15];
    cout << "\"}" << endl;
    require(cout.good(), "write failure");
  }
  return 0;
}
}  // namespace
int main(int argc, char** argv) {
  try {
    auto result = run(argc, argv);
    llama_backend_free();
    return result;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
