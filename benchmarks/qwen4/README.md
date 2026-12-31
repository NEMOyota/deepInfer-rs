# Replaying Qwen4 routed experts on SM86

This benchmark holds the layer input, routing weights and expert IDs fixed. It times the Q6_K gate, up and down projections, the weighted sum and any collective on the critical rank. It excludes the router, shared expert, recurrent state, attention, model loading, graph capture and host copies. A row is a model input row. There is no sequence scheduler in these results.

## Freeze real inputs

I used the two-part Qwen4-35B-A3B UD-Q6_K_XL GGUF with 256 experts, top 8, 2,048 hidden channels, and 512 channels per expert. The per-layer token table stays in host memory. Prepare the CUDA build of [llama.cpp at 627e27c](https://github.com/ggml-org/llama.cpp/tree/627e27c65c9c6aa9f737683cecba7d93dff4b99b), PyTorch with CUDA, NumPy and the matching gguf-py package. The benchmark takes token IDs. Keep the tokenizer and model together when changing checkpoints.

Run these commands from the repository root. Set LLAMA to that checkout, LIB to its shared library directory and WEIGHTS to the directory with just the two GGUF files. Use an empty working directory for RUN.

```bash
set -euo pipefail
Q=benchmarks/qwen4
mkdir -p "$RUN"
export LD_LIBRARY_PATH="$LIB:${LD_LIBRARY_PATH:-}"
shards=("$WEIGHTS"/*.gguf)
g++ -std=c++17 -O3 -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  "$Q/llama_capture.cc" -o "$RUN/capture" -L"$LIB" \
  -lllama -lggml -lggml-base -lggml-cpu
export CUDA_VISIBLE_DEVICES=0,1
"$RUN/capture" "${shards[0]}" "$Q/p128.ids" "$RUN/c128" routes 1 3 256
"$RUN/capture" "${shards[0]}" "$Q/p512.ids" "$RUN/c512" selected 1 2 512
CUDA_VISIBLE_DEVICES=0 python "$Q/freeze.py" "${shards[0]}" \
  "$RUN/c128" "$RUN/c512" "$RUN/frozen"
```

The first row is a decode input after a 128-token prompt. The next 512 rows come from a separate prefill. Width M selects the first M rows. The last stored row is spare. The inputs form a repeatable kernel test, not a contiguous conversation. The final occurrence of `hc_mixed` in each layer feeds the router. The FP32 reference uses dequantized weights and the captured FP32 inputs with TF32 disabled. The CUDA implementation rounds activation inputs and per-16-element scales to half. It keeps the routing coefficients and the local summation in float.

For a diagnostic run, `inspect` records more activations and `logits` saves only logits. The optional second line in the input file gives one forced input ID per decode call. A capture callback may alter graph fusion. Use `bench` in a separate process for wall time without callbacks, for example `"$RUN/capture" "${shards[0]}" "$Q/p128.ids" "$RUN/ref" bench 4 64 256`. Discard the first warmup window.

## Reproduce the layer test

Build with CUDA 13, SM86 and NCCL 2.27. The command arguments after the output directory are EP, TP and dispatch. Use the same GPU order across runs. Choose a fresh output directory for each invocation.

```bash
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export CUDA_COMPUTE_CAP=86
cargo build --release --locked -p infer-moe --features cuda --example moe_replay
BIN=${CARGO_TARGET_DIR:-target}/release/examples/moe_replay
export CUDA_VISIBLE_DEVICES=0,1,2,3
for mode in auto half; do
  "$BIN" "$RUN/frozen" "$RUN/tp4-$mode" 1 4 "$mode" "${shards[@]}"
done
python "$Q/summarize.py" "$RUN/frozen/plan.json" 4 "$RUN"/tp4-*
```

- `direct` assigns one task per route. `grouped` reuses expert weights across two 8-row tiles per task. The last task of each expert masks unused routes before scattering. `auto` uses the direct path for one row and groups larger inputs.
- `half` uses the same dispatch with a scaled FP16 reduction across ranks. It requires nonnegative weights with per-row sum at most 1.001 and two to sixteen ranks. This mode rounds the local sum before the collective. FP32 remains the default.
- EP partitions whole experts, TP partitions intermediate channels. For example, use `2 2` for four GPUs with two disjoint expert ranges and two channel slices per range. Every rank receives the same routing inputs. This is a replicated input layout with an all-reduce, not an all-to-all token exchange.

The runner compares eager and replayed outputs on the original routes, a forced concentration on the last eight experts, and the original routes again. It saves FP32 output arrays and five CUDA event windows per rank. The summarizer takes the slowest rank in each window, then the median of five windows for each layer, then the median across layers. Repeat with the order reversed. Keep profiler and sanitizer runs separate.
