# 本机流式推理

`infer-serve` 用独立 CUDA 进程执行 Qwen 文本模型。多个请求共用队列和分页 KV。单副本内切 TP，副本间按请求选路。HTTP 只监听 IPv4 回环地址，适合本机压测和功能验证，未提供鉴权、TLS 或多租户隔离。

## 构建并启动

先完成 [CUDA 构建环境](cuda.md#构建) 配置，用同一份代码构建服务和工作进程。以下示例在仓库根目录运行，`WEIGHTS` 是本机 MiniCPM-o 4.5 Q8_0 文本 GGUF 的绝对路径。切分方式为两份副本，每份各占两卡。

```sh
cargo build --locked --release -p infer-serve -p infer-candle --features parallel --bins
export BIN="${CARGO_TARGET_DIR:-$PWD/target}/release"
export INFER_WORKER="$BIN/infer-worker"
export RUN="$(mktemp -d)"
# Python 3.11+，gguf 0.17.1、tokenizers 0.21.4、numpy、torch。生成词表无需 GPU。
python3 scripts/gguf_reference.py "$WEIGHTS" "$RUN" --tokenizer-only
cat > "$RUN/model.json" <<EOF
{
  "model": "mini-text",
  "checkpoint": "$WEIGHTS",
  "tokenizer": "$RUN/tokenizer.json",
  "template": "chatml-no-think",
  "kernel": "q8all",
  "devices": [0, 1, 2, 3],
  "tp": 2,
  "pages": 512,
  "port": 8586,
  "prime_graphs": true,
  "notify": true
}
EOF
"$BIN/infer-serve" "$RUN/model.json"
```

也可以用含 `tokenizer.json` 的 Qwen HF 目录。将 `checkpoint` 改为目录，去掉 `tokenizer`，将 `kernel` 改为 `tile64`，并根据实际模型选 `chatml` 或只接受文本补全的 `completion`。系统未执行 HF 的通用聊天模板。GGUF 只验证了上面的 Qwen3 文本主干和 Qwen2 BPE，未加载图像和音频模块。

| 目标 | devices | tp | 每个副本 |
| --- | --- | --- | --- |
| 单卡 | [0] | 1 | 一份权重和缓存 |
| TP2 | [0,1] | 2 | 两份分片 |
| TP4 | [0,1,2,3] | 4 | 四份分片 |
| TP2 × DP2 | [0,1,2,3] | 2 | 前两卡一组，后两卡另一组 |
| DP4 | [0,1,2,3] | 1 | 每卡一份权重和缓存 |

设备编号以进程可见设备为准。每份副本有独立的页池，示例共 512 × 16 个位置，默认上下文取页池和模型上限中的较小值。每条新请求按整个提示和生成上限预留页，长请求设置过大的 `max_tokens` 会限制并发。图预热只包括指定的解码宽度，默认是 1 到 128 的二次幂中满足预算的宽度。服务完整启动后才接收请求。

## 客户端

```sh
curl -sS http://127.0.0.1:8586/health
curl -sS http://127.0.0.1:8586/v1/models
curl -N -H 'Content-Type: application/json' http://127.0.0.1:8586/v1/chat/completions \
  -d '{"model":"mini-text","messages":[{"role":"user","content":"中国的首都是哪里？"}],"temperature":0,"max_tokens":32,"stream":true,"stream_options":{"include_usage":true}}'
curl -sS http://127.0.0.1:8586/metrics
```

- `/v1/completions` 接受 `prompt` 字符串或一条 ID 数组。两个生成接口只支持单结果贪心，`temperature=0`、`n=1`。扩展参数 `return_token_ids` 返回 ID，`ignore_eos` 用于定长测试。
- 有界输出队列满时，暂停该请求。客户端断开会取消请求，但在途任务仍须收到设备回执才可归还页面。SSE 发出响应头后若生成失败，会在流中报告错误，客户端需读取终止事件。
- 每份副本最多同时执行一个计划。故障后整组停止接单，后台线程等待子进程全部退出，其他健康副本可继续服务。没有自动重建或重新执行已经流出的请求。确认所有副本健康需核对每组指标。
- 默认不缓存跨请求的前缀。仅当输入确实重复且请求方属于可共享的信任域时考虑 `prefix_pages`。设为 256 时可缓存 4,096 个位置。再设 `prefix_wait_steps=4`、`prefix_min_saved=384` 可以让同批的读者等待将要提交的页。等待上限按准入轮次计，未承诺固定毫秒数。

## 可重复的本机测试

停止上面的交互服务后再测试。每个脚本会自行启动服务，将测量和启动日志写到独立目录，然后发 SIGTERM 并等待退出。客户端额外依赖 `aiohttp`。保持同一模型、脚本、显卡、驱动和端口，压测仅使用合成输入 ID。以下命令测试相同服务上的两套前缀策略。

```sh
python3 scripts/serve_probe.py "$BIN/infer-serve" "$RUN/model.json" "$RUN/probe"
python3 - "$RUN" <<'PY'
from pathlib import Path
import json,sys
out=Path(sys.argv[1])
cfg=json.loads((out/'model.json').read_text())
for mode,turns,saved in [('a',0,0),('b',4,384)]:
    cfg.update(prefix_pages=256, prefix_wait_steps=turns, prefix_min_saved=saved)
    (out/(mode+'.json')).write_text(json.dumps(cfg))
PY
for trial in a1 b1 b2 a2; do
    python3 scripts/serve_load.py "$BIN/infer-serve" "$RUN/${trial%?}.json" \
      "$RUN/$trial" --plan benchmarks/http-prefix.json --warmup 1 --repeats 3 || exit 1
done
python3 scripts/serve_results.py "$RUN"/{a1,b1,b2,a2} > "$RUN/summary.csv"
python3 scripts/serve_results.py --windows "$RUN"/{a1,b1,b2,a2} > "$RUN/windows.csv"
python3 scripts/paired_streams.py "$RUN"/{a1,b1,a2,b2} > "$RUN/pairs.csv"
python3 scripts/paired_streams.py --forks "$RUN"/{a1,b1,a2,b2} > "$RUN/forks.csv"
```

`benchmarks/http.json` 测无共享前缀的 C1、C8、混合、长输入、C32 和错峰到达。在相同二进制上只切换 `notify=false/true` 即可比较 50 µs 定时检查和回执唤醒。计时从客户端发送到收到响应，排除启动、预热与图捕获。TTFT 按首个含 ID 的事件，首个可见文字单独计时。ITL 仅统计每个输出事件都含一个 ID 的请求，保留样本数。CPU 核数由服务主进程的 user 和 system 时间计算，未累计 GPU 子进程。

`summary.csv` 的 `different` 总是对齐第一个目录，正反序逐轮比较用 `pairs.csv`，首差位置从零开始。调度和页命中会改变分块与矩阵形状。出现分歧时可用 [固定历史检查](cuda.md) 对比分数，不能用通过率替代逐请求核对。

### 单独的故障注入

仅在 Linux、专用空卡和空闲端口上运行，保持 4 张卡、TP2 × DP2、图预热开启、前缀缓存关闭，并显式设置 `INFER_WORKER`。脚本只对本次启动的私有 worker 进程组执行一次故障注入。测试不会访问已有服务。

```sh
python3 scripts/serve_fault.py "$BIN/infer-serve" "$RUN/model.json" "$RUN/failure"
```

`fault.json` 记录两条并发请求收到输出事件的时间、注入时点、受损副本指标、错误事件和后继请求。测试验证受影响组的两个工作进程都退出，另一组生成完整的 160 个 token，并服务后继请求。最终检查空闲页与在途租约。不能用服务启动成功代替以上证据。

## 首字与输出连续性

`benchmarks/http-tail.json` 用于定位正在解码的请求遇到新输入时的停顿。它包括错峰、4 个受影响请求遇到 4 条长输入、分波、突发与全长输入。可在上面的 `serve_load.py` 命令替换计划。性能测量时保持 `step_trace` 未设置。

```sh
python3 scripts/serve_tails.py --windows "$RUN"/{a1,b1,b2,a2}
```

单独启动一份诊断服务，在 JSON 配置中增加 `"step_trace": "/absolute/new/directory/steps.csv"`，路径使用诊断输出目录下尚不存在的文件，确保父目录已存在。再次运行 `serve_load.py` 并让服务正常退出。通过 `python3 scripts/serve_tails.py --trace /absolute/new/directory > intervals.csv` 把事件与 HTTP 请求 ID、输出序号对齐。每行包含相邻两个输出之间经历的调度步数、同一副本累计处理的提示 token 数、最后一步内的解码行数和实测图命中情况。`server_gap_us` 是引擎看到的相邻回执时间差，包含进程间调度和通信。设备算子时间另用 Nsight 测量。

诊断只在内存中暂存前 1,048,576 条事件，退出时写入文件。超出上限会返回错误。调度事件只记录请求编号、数量和时间等元数据，不记录提示或输出 token。压测客户端的 `raw.jsonl` 单独保存了每条输出，仅在可留存输入输出的测试环境中使用。

### 只在混排时留出解码预算

在已有的 JSON 配置中可单独设置以下两个选项。

* `"reserve_decode": true` 在遇到解码行之前为它们各留一个 token 的预算，最多保留总预算减一。调度仍按上次服务时间和请求编号排序，预算为 1 时沿用原顺序。预留不会绕过成本检查。
* `"mixed_budget": 224` 将该步的**总** token 预算限制在 224 以内，包括预留部分。纯预填充与纯解码仍使用常规预算。触发条件为当前存在两类可调度请求且执行器支持混排。

默认值分别为 `false` 和 `0`。缩小每步预算会增加长输入的分块数，需同时核对 TTFT 和逐请求输出停顿。单卡、TP 和多副本使用同一调度逻辑，每个副本独立判断竞争。选项不保证请求的等待上限。

对分波测试，可将已排空的追踪转换为 `device_alignment` 的输入。下例保留请求 13 的输入历史，再尝试把同副本的请求 23 前后移动一步。仅当请求顺序、长度与边界都有效时生成对照。

```sh
python3 scripts/serve_replay.py ./forced /path/to/diagnostic-run \
  --case waves --slot 13 --shift 23:-1 --shift 23:1 --probe 0 2 3 39 40 41
```

生成的 `probes.json` 和 `raw.jsonl` 固定请求顺序与分块。真实地址、并发时序和传输延迟由新运行决定。重放可用来分离批次变化和计算实现变化，不能用来测 HTTP 延迟。
