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

## Full model comparison

Use [the two-shard text checkpoint](../../docs/qwen4.md) and the same CUDA build of llama.cpp as above. This is a **single-sequence, two-stage** comparison. The expert-only measurements earlier in this file partition each layer by experts or channels. The full model keeps whole layers on each GPU and moves hidden states between devices.

```bash
set -euo pipefail
Q=benchmarks/qwen4
mkdir -p "$RUN"
export CUDA_VISIBLE_DEVICES=0,1 CUDA_COMPUTE_CAP=86
export LD_LIBRARY_PATH="$LIB:${LD_LIBRARY_PATH:-}"
shards=("$WEIGHTS"/*.gguf)
for kind in capture answer; do
  g++ -O3 -std=c++17 -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
    "$Q/llama_$kind.cc" -L"$LIB" -lllama -lggml -lggml-base -lggml-cpu \
    -o "$RUN/ref-$kind"
done
cargo build --locked --release -p infer-moe --features cuda,text --examples
BIN=${CARGO_TARGET_DIR:-target}/release/examples
python3 "$Q/full.py" --run "$RUN/pairs" --rust "$BIN/qwen4_text" \
  --llama "$RUN/ref-capture" --shards "${shards[@]}" >"$RUN/summary.csv"
python3 "$Q/full.py" --report "$RUN/pairs" | cmp - "$RUN/summary.csv"
```

Use Python 3.10 or later and a fresh output directory. Each length uses four fresh processes in reference, Rust, Rust, reference order. The client passes a fixed history and never stops on an EOS token. Both sides materialize all final-row logits on the host and take the first maximum. `first_ms` covers the prompt forward and first token selection, including lookup and transfers. `decode_tps` is 1,000 divided by the median subsequent step time in ms. `total_tps` divides the number of output steps by median request time, including the first step. Initialization, graph capture, reset, the first warmup request and writing results fall outside the measurements.

| Prompt / outputs | Reference microbatch | Rust chunk | Timed requests per launch |
|---|---:|---:|---:|
| 128 / 64 | 128 | 128 | 5 |
| 512 / 16 | 512 | 256 | 5 |
| 2,040 / 8 | 512 | 512 | 4 |

`history.json` holds the output history from the 128 and 512 token reference runs. The long case repeats the 512-token input and crops it at 2,040, then replays the first seven decode inputs from the 512 case. This is a synthetic timing plan. For every prompt the runner checks the ID file digest before launch and at reporting time. Each process writes the maximum score and selected ID for every step. Compare the same positions across implementations and within repeats. A change in the selected ID cannot change the next input in these runs.

### Replay across chunk boundaries

Run `python3 "$Q/full.py" --prepare "$RUN/inputs"` to generate only the fixed plans. Diagnostic runs use `logits` and fresh output directories. They save 248,320 FP32 entries per step. The following check spans the first chunk, a short tail and subsequent captured decode passes.

```bash
ids="$RUN/inputs/forced512.ids"
"$BIN/qwen4_text" "$ids" "$RUN/serial" 2 fixed logits 1 512 "${shards[@]}"
for cut in 13 256 511; do
  "$BIN/qwen4_text" "$ids" "$RUN/pipe-$cut" 2 fixed-graph logits 1 "$cut" \
    --pipeline "${shards[@]}"
  cmp "$RUN/serial/logits.f32" "$RUN/pipe-$cut/logits.f32"
done
```

### Free generation on GSM8K

Use the unmodified [main test split](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet) at revision `740312a`. Set PARQUET to that local file. Preparation uses DuckDB 1.4.4. The runner checks the Parquet digest, all 1,319 formatted requests, their rendered token IDs and the separate answer key against [the frozen contract](gsm8k.json). Only the inputs are passed to generation. Neither model sees the answer key.

```bash
python3 "$Q/gsm8k.py" prepare "$PARQUET" "$RUN/questions" \
  "$BIN/qwen4_tokenize" "${shards[@]}"
"$RUN/ref-answer" "${shards[0]}" "$RUN/questions/turns.ids" 512 >"$RUN/cpp.jsonl"
"$BIN/qwen4_chat" 2 512 "${shards[@]}" <"$RUN/questions/chat.jsonl" >"$RUN/rust.jsonl"
python3 "$Q/gsm8k.py" score "$RUN/questions" "$RUN/cpp.jsonl" \
  "$RUN/rust.jsonl" "$RUN/comparison"
```

Both sides reset the sequence before every problem and run greedy generation with reasoning effort off. The primary metric requires a final nonempty line containing `####` and a decimal number. Malformed answers and length stops count as incorrect. The last-number comparison is a separate diagnostic. Report exact token agreement, final-answer agreement, both directions of disagreement and finish reasons. The two-sided paired test uses only questions where one implementation answered correctly. This protocol differs from few-shot lm-eval runs.

```bash
python3 -m unittest discover -s benchmarks/qwen4
cargo test --locked -p infer-moe --features text
cargo test --locked --release -p infer-moe --features cuda --lib --test routed \
  -- --ignored --test-threads=1
```

## Pipeline versus data parallel replicas

Use the [multi-request example](../../docs/qwen4.md#多请求流水线和数据并行)
with the same GPU set, prompt history and plan for both arms. In that
example, indices start at zero and input to request `j` starts at
`137*j mod 2040` on the first line of `forced2040.ids`. Each reported choice
is the model's own top token and score. Its next input is teacher forced.
Each repetition starts in a fresh process. Keep the warmup rows separate.

```bash
python3 benchmarks/qwen4/lanes.py "$out/1.jsonl" "$out/2.jsonl"
```

The checker recomputes rates and latency from the slowest replica and the
per-request host completion timestamps. It validates the planned number of
tickets, their slot owners and the exact greedy token and top logit across
every supplied file. A request is admitted at the previous completion on
that slot, or at the window origin if the slot was idle. The timer covers
reset, input lookup, prefill and decoding. Model startup, writing results,
tokenization and network I/O are outside it.
