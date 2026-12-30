// Reference runner. Only "bench" runs without an evaluation callback.
// Separate processes for activation captures and wall time measurements.
#include "llama.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace std;
void require(bool ok, const string& reason) {
  if (!ok) throw runtime_error(reason);
}
double elapsed(Clock::time_point t) {
  return chrono::duration<double, milli>(Clock::now() - t).count();
}
struct Capture {
  string mode;
  int step = -1;
  ofstream index, data;
  bool want(const string& name) const {
    if (step < 0 || step > 1) return false;
    auto dash = name.rfind('-');
    if (dash == string::npos || name.find(' ') != string::npos) return false;
    string layer = name.substr(dash + 1);
    if (mode == "inspect")
      return layer == "0" || layer == "1" || layer == "2" || layer == "3" || layer == "39";
    if (mode == "selected" && layer != "0" && layer != "1" && layer != "3" && layer != "11" &&
        layer != "17" && layer != "38")
      return false;
    for (const char* tag :
         {"hc_mixed-", "ffn_moe_logits-", "ffn_moe_out-", "ffn_out-", "ffn_moe_weights_norm-",
          "ffn_moe_topk-", "ffn_moe_weights-", "ffn_moe_argsort-"})
      if (name.rfind(tag, 0) == 0) return true;
    return false;
  }
  static bool callback(ggml_tensor* t, bool ask, void* opaque) {
    auto& self = *static_cast<Capture*>(opaque);
    if (ask)
      return self.want(t->name) && ggml_is_contiguous(t) && ggml_nbytes(t) <= 8 * 1024 * 1024;
    vector<char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    self.index << self.step << '\t' << t->name << '\t' << ggml_type_name(t->type);
    for (auto n : t->ne) self.index << '\t' << n;
    self.index << '\t' << self.data.tellp() << '\t' << bytes.size() << '\n';
    self.data.write(bytes.data(), bytes.size());
    if (!self.data || !self.index) abort();
    return true;
  }
};
vector<llama_token> tokens(istream& f, int vocab) {
  string line;
  getline(f, line);
  istringstream input(line);
  vector<llama_token> result;
  for (int n; input >> n;) {
    require(n >= 0 && n < vocab, "invalid input token");
    result.push_back(n);
  }
  require(input.eof(), "invalid input line");
  return result;
}
int run(int argc, char** argv) {
  require(argc == 8,
          "llama_capture MODEL TOKEN_FILE OUTPUT_DIR bench|logits|routes|selected|inspect REPEATS "
          "STEPS UBATCH");
  string mode = argv[4];
  int repeats = stoi(argv[5]), steps = stoi(argv[6]), ub = stoi(argv[7]);
  bool intercept = mode == "routes" || mode == "selected" || mode == "inspect";
  require((intercept || mode == "bench" || mode == "logits") && repeats >= 1 && steps > 0 && ub > 0,
          "bad run parameters");
  require(mode == "bench" || repeats == 1, "use independent output directories for diagnostics");
  filesystem::path out = argv[3];
  require(filesystem::create_directory(out), "output directory exists");
  ggml_backend_load_all();
  llama_backend_init();
  require(llama_supports_gpu_offload(), "GPU offload unavailable");
  auto t0 = Clock::now();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
  llama_model_tensor_buft_override ex[] = {
      {"per_layer_token_embd.*", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
  mp.tensor_buft_overrides = ex;
  unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(argv[1], mp), llama_model_free);
  require(bool(model), "load failed");
  int nv = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
  ifstream f(argv[2]);
  require(bool(f), "token file missing");
  auto prompt = tokens(f, nv), teacher = tokens(f, nv);
  require(!prompt.empty() && prompt.size() + steps - 1 <= 2048 && prompt.size() <= size_t(ub),
          "out of context");
  require(teacher.empty() || teacher.size() == size_t(steps - 1),
          "supply exactly one token per decode call");
  auto cp = llama_context_default_params();
  cp.n_ctx = 2048;
  cp.n_batch = cp.n_ubatch = ub;
  cp.n_threads = cp.n_threads_batch = 4;
  cp.n_seq_max = 1;
  cp.kv_unified = true;
  cp.offload_kqv = true;
  cp.type_k = cp.type_v = GGML_TYPE_F16;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.no_perf = true;
  Capture capture;
  if (intercept) {
    capture.mode = mode;
    capture.index.open(out / "activations.tsv");
    capture.data.open(out / "activations.bin", ios::binary);
    cp.cb_eval = Capture::callback;
    cp.cb_eval_user_data = &capture;
  }
  ofstream logits, log(out / "result.jsonl");
  if (mode != "bench") logits.open(out / "logits.f32", ios::binary);
  unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp),
                                                       llama_free);
  require(bool(ctx), "context creation failed");
  log << "{\"init_ms\":" << elapsed(t0) << ",\"prompt\":" << prompt.size() << ",\"vocab\":" << nv
      << "}\n";
  for (int i = 0; i < repeats; ++i) {
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    vector<double> times(steps);
    vector<int> ids(steps);
    vector<float> scores(steps);
    auto start = Clock::now();
    for (int j = 0; j < steps; ++j) {
      capture.step = j;
      llama_token last = j ? (teacher.empty() ? ids[j - 1] : teacher[j - 1]) : -1;
      auto t = Clock::now();
      auto b =
          j ? llama_batch_get_one(&last, 1) : llama_batch_get_one(prompt.data(), prompt.size());
      require(!llama_decode(ctx.get(), b), "decode failed");
      auto ptr = llama_get_logits_ith(ctx.get(), -1);
      require(ptr != nullptr, "no logits");
      ids[j] = max_element(ptr, ptr + nv) - ptr;
      scores[j] = ptr[ids[j]];
      times[j] = elapsed(t);
      require(isfinite(scores[j]), "invalid top logit");
      if (mode != "bench") {
        logits.write(reinterpret_cast<const char*>(ptr), nv * sizeof(float));
        require(bool(logits), "logit write failed");
      }
    }
    auto wall = elapsed(start);
    for (int j = 0; j < steps; ++j)
      log << "{\"round\":" << i << ",\"step\":" << j << ",\"token\":" << ids[j]
          << ",\"logit\":" << scores[j] << ",\"ms\":" << times[j] << "}\n";
    log << "{\"round\":" << i << ",\"wall_ms\":" << wall << "}" << endl;
    require(bool(log), "log write failed");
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
