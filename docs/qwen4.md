# Qwen4-35B-A3B 文本推理

`infer-moe` 在两张 20 GiB 的 RTX 3080 上运行了 40 层文本主干。输入是两片 Qwen4-35B-A3B UD-Q6_K_XL GGUF。第一片约 28.4 GiB，第二片是约 20.3 GiB 的逐层词嵌入表。两卡按层切分，每张卡保留本层全部专家。单层的 TP、EP 和 TP×EP 走[独立测试入口](../benchmarks/qwen4/README.md)。

## 从一条消息开始

在仓库根目录设置 `WEIGHTS` 指向只含这两个 GGUF 的目录。需要 Rust 1.98、CUDA 13、支持 SM86 的 GPU，分布式算子测试另需 NCCL。以下配置在 2×RTX 3080 20 GiB 上验证，建议预留每卡至少 17 GiB 空闲显存。

```bash
set -eu
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export CUDA_COMPUTE_CAP=86
export CUDA_VISIBLE_DEVICES=0,1
cargo build --locked -p infer-moe --examples --features cuda,text --release
BIN=${CARGO_TARGET_DIR:-target}/release/examples
shards=("$WEIGHTS"/*.gguf)
printf '%s\n' '"用一句话解释为什么月球上没有风。"' '"Compute 391 - 142."' |
  "$BIN/qwen4_chat" 2 128 "${shards[@]}"
```

每行输入一个 JSON 字符串，独立生成一次。命令中的 2 代表 GPU 数，128 为输出上限。输出 `ids` 不包括终止符，`stop` 单独记录终止 ID。达到长度上限、正常结束、遇到意外控制符分别返回 `length`、`stop`、`control`。输出 `first_ms` 和 `model_ms` 只覆盖推理调用。超长请求在执行前拒绝。

只看分词时用 `qwen4_tokenize`。它直接读 GGUF 的 BPE 表，按 Qwen4 的预分词规则处理正文，单轮模板固定关闭推理。控制符由模板写入，用户输入中的字面 `<|im_end|>` 不会生成结束 ID。模型的内置模板不会作为脚本运行。

## 内存和并行方式

- **稀疏查询词嵌入。** 每个 token 只读 16 个 136 B 的 Q8_0 行。分块内按文件行号排序，重复行只读取一次，再写回原来的 token 次序。块间保留上两个 token，历史边界取自模型的 PLE 配置。主机可利用文件缓存，内存压力下随机读取会变慢。
- **加载时限制暂存量。** 每卡两块 2 MiB 锁页缓存交替上传。CPU 重写前等待该块对应的 CUDA 事件。锁页分配失败时加载器还能用普通内存。
- **专家分组。** 256 个专家中每行取 8 个。小批直接算，大批按专家合并最多 16 行，复用同一片 Q6_K 权重。每个路由结果保留原来的行号和名次，再按原顺序加权求和。另有共享专家。
- **分块流水线。** `Session` 先校验完整输入、准备每块特征，只在最后一块取 logits。第 k 块进入后面的层时，前面的层可以开始处理第 k+1 块。各卡只能在自己的流上按顺序更新递归状态和注意力缓存。
- **跨卡传输。** `enable_pipeline()` 为相邻两卡分配一块可跨 CUDA 上下文使用的锁页内存，存放 4 路 FP32 隐藏状态，512 行占 16 MiB。写端 D2H 完成后，读端才能 H2D。下一次写入必须等待读端拷贝结束。两端不需要 P2P。不开时走普通主机拷贝，仍只取最后一块的 logits。
- **解码。** 每卡单独捕获一次一行 CUDA Graph，按 token 回放，更新位置、KV 和 GDN 状态。聊天入口用设备端 argmax，遇到非有限分数即报错。固定历史速度对照让两端都下载全词表 logits，在 CPU 取最大值。

## 数值和生命周期

`ReductionOrder::Fixed` 根据权重形状确定 K 维切分，尽量保持不同输入分块的归约次序一致。它与 `Adaptive` 有不同的速度和舍入特征。固定归约可以复验同一后端的分块一致性，无法保证与其他量化内核逐 token 等价。

`reset()` 清理递归状态、位置和历史。KV 只允许读已提交的前缀。非法输入不会改动模型，CUDA 失败后会阻止后续推理，直到显式重置成功。首次捕获前先做一次真实执行，捕获后再重置。诊断快照与 CUDA Graph 互斥。

这个入口处理单条文本，最多 2,048 个上下文位置，每次分块最多 512 个位置。在这个范围内稀疏注意力的 top-k 能覆盖全部历史。没有接入多模态、MTP、工具调用和连续批处理。超过边界的请求直接拒绝，避免静默改变注意力语义。

## 结果与复验

[端到端对照和答题回归](../benchmarks/qwen4/README.md#full-model-comparison)分别检查固定 token 历史的执行速度和自由生成的最终答案。两者分进程执行，诊断采集不参与计时。

在 2×RTX 3080 上的 `qp02` 对照中，llama.cpp 用 CUDA 按层切分、FP16 KV 和 Flash Attention，Rust 用固定归约和跨卡流水线。每组 A-B-B-A 四次独立启动，每次去掉首轮，先在进程内取中位数，再对同一后端的两次结果取均值。

| 输入 / 输出 | 首步 ms · llama.cpp → Rust | 解码 tok/s · llama.cpp → Rust | 含首步 tok/s · llama.cpp → Rust |
|---|---:|---:|---:|
| 128 / 64 | 64.70 → 45.34 | 117.18 → 129.11 | 105.36 → 119.94 |
| 512 / 16 | 146.31 → 120.91 | 115.16 → 127.16 | 56.77 → 66.87 |
| 2,040 / 8 | 441.54 → 391.87 | 111.48 → 120.09 | 15.69 → 17.77 |

代价是更高的显存使用。最长输入下按 200 ms 采样，两卡各自观测到的显存峰值为 16,019 和 16,051 MiB，llama.cpp 为 14,739 和 14,249 MiB。跨后端同位置贪心选择分别有 16/64、5/16、3/8 处不同。计时始终使用相同的下一步输入，包含结束符之后的固定步骤。

双卡和四卡共 21 个独立复验组合中，固定归约模式切换分块、Eager 和 Graph 后，完整 logits 的逐字节比较均通过。该结论限于这份权重、输入与硬件。对照脚本会保留每个位置的候选 token 及其分数，可以直接审查分歧。

## 自由生成对照

在 GSM8K 的全部 1,319 道测试题上，Rust `ffa21d4` 和 llama.cpp `627e27c` 使用同一份 UD-Q6_K_XL，分别占用两张 RTX 3080。两套 tokenizer 的完整输入序列逐题一致。每题都重置状态，单轮零样本贪心，关闭思考、不使用工具，最多生成 512 个 token。主评分要求正常停止、末行是 `#### 数值` 且十进制数值正确。

| 推理引擎 | 严格答对 | 答对率 | 到达长度上限 | 提前出现其他控制符 |
|---|---:|---:|---:|---:|
| llama.cpp | 1,235 | 93.63% | 13 | 4 |
| DeepInfer-rs | 1,237 | 93.78% | 15 | 3 |

两端都答对 1,205 题，都未答对 52 题。仅 Rust 答对 32 题，仅 llama.cpp 答对 30 题，双侧精确 McNemar 检验 p=0.899。这个差值不能证明两套实现的正确率有高低之分。只有 252 道题的输出 ID 和终止 token 完全相同。两端生成长度不同，性能比较仍使用上文的固定历史协议。

[复验入口](../benchmarks/qwen4/README.md)和[评分脚本](../benchmarks/qwen4/gsm8k.py)记录了语料版本、提示词、输入摘要和逐题计分方法。

## 分块与输入传输

`Session::set_chunk_limit(rows)` 可以在首个 token 或重置后缩小分块上限，保留原有显存和解码图。每一步仍按逻辑位置推进，不会把尾块填入历史。固定归约模式下，建议先在自己的拓扑上比较不同分块。四张卡需要足够多的分块才能同时处理同一条请求，块太小又会增加每次派发的固定开销。

`enable_pipeline()` 只为相邻设备间的隐藏状态分配锁页内存。再调用 `enable_staged_inputs()` 会给单条序列另备约 4.3 MiB，保存整段输入和位置，供各流异步读取。开启后，调用方的 token 切片和内部上传缓冲区有独立的生命周期。在双卡和四卡的单请求 A/B 中，各形状的首步中位数变化都小于 0.5%，因此保留为可选项。

以下检查在同一进程改变分块，比较相同前缀的全部词表分数和随后一次解码的分数。另两种运行方式为 `sync` 和 `pipeline`。计时用 `warmup` 和 `time`，逐位核验用 `check`，核验耗时不计入首步。

```bash
printf '128 128 check\n128 32 check\n128 128 warmup\n128 128 time\n' > /tmp/chunks.txt
cargo run --release --locked -p infer-moe --features cuda --example qwen4_chunks -- \
  2 staged benchmarks/qwen4/p128.ids /tmp/chunks.txt "$WEIGHTS"/*.gguf
```

## 多请求流水线和数据并行

`Pipeline` 在同一个副本内共享权重和临时计算缓冲区。每个槽有自己的 KV、递归状态、卷积历史、词嵌入索引历史、上传区和结果区。每张卡用一个流串行处理本级计算，卡间通过事件和锁页内存交接。这样下一条请求可以在第一张卡开始计算，同时上一条请求在第二张卡继续执行。这个版本每次只算一条序列，吞吐提升来自不同请求在不同卡上重叠执行。

`submit` 返回带有副本、槽号和代次的票据。可以先提交其他槽，再调用 `ready`、`wait` 或 `cancel`。一个槽最多有一次在途提交，过期票据不能读取后续请求的结果。取消会等待所有生产者完成，丢弃获选的 token，再在各自流中清除状态。GPU 出错时应重建该副本。每个槽在每张卡上可各捕获一份单步图。

`qwen4_lanes` 对同一列表循环移位生成请求，后续输入遵循冻结的 token 历史，同时记录模型实际选出的 token 和最高分。在仓库根目录运行以下对照，计划每行依次为标签、并发、输入长度、输出长度和请求数。两个副本各占相邻两卡，先准备完各自的请求，再从同一起点计时，等最慢的副本完成后结算。预热与测速分行记录。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
out=$(mktemp -d)
python3 benchmarks/qwen4/full.py --prepare "$out/inputs"
printf 'warm 8 128 16 8\ntest 4 128 128 8\ntest 8 128 128 8\n' > "$out/plan"
for copies in 1 2; do
  cargo run --release --locked -p infer-moe --features cuda --example qwen4_lanes -- \
    4 8 256 "$out/inputs/forced2040.ids" "$out/plan" --replicas "$copies" "$WEIGHTS"/*.gguf \
    > "$out/$copies.jsonl"
done
cargo run --release --locked -p infer-moe --features snapshots --example qwen4_isolation -- \
  "$out/inputs/forced2040.ids" 4 graph "$WEIGHTS"/*.gguf
```

`qwen4_isolation` 独立校验串行参考和多槽流水线的全部 logits，包括交错提交、倒序回收、在途取消、复用、越界输入和带未完成请求退出。将 `graph` 换成 `eager` 可检查非图路径。

## 按实际耗时分层

最后一级除了本层的注意力和专家，还要做词表投影。可以在加载时给每卡指定不同的层数。层的顺序、归约顺序、相邻传输次数都不变。输入嵌入仍在第一张卡上，输出投影仍在最后一张卡上。任何一级分到零层、层数之和不等于 40 或分区数和每副本设备数不同，加载都会失败。

```bash
for layout in 10,10,10,10 11,11,11,7 20,20 22,18; do
  case "$layout" in
    *,*,*,*) copies=1 ;;
    *) copies=2 ;;
  esac
  cargo run --release --locked -p infer-moe --features cuda --example qwen4_lanes -- \
    4 8 256 "$out/inputs/forced2040.ids" "$out/plan" --replicas "$copies" \
    --layers "$layout" "$WEIGHTS"/*.gguf > "$out/$layout.jsonl"
done
python3 benchmarks/qwen4/lanes.py "$out/"*,*.jsonl
```

逐位检查也可以加 `--layers`，例如 `qwen4_isolation "$out/inputs/forced2040.ids" 4 graph --layers 11,11,11,7 "$WEIGHTS"/*.gguf`。参考侧始终采用均分布局并关闭图。上述两种非均匀划分面向 20 GiB 的 RTX 3080，不会自动替用户选择。层数调整会改变各卡权重和状态占用，特别要关注新增层所在卡的显存。

## 按提示词长度选择分块

单请求的 Prefill 会先填满流水线，再逐级排空。块太大时最后一级启动晚，块太小时每一级都在重复支付启动开销。可以先测两个能整块执行的输入长度，按 `t(n) = slope × (n + fixed_rows)` 估算启动一次相当于计算多少行。`ChunkCost::fit` 接受两组长度和耗时。测试时固定这一参数，推理期间无需采样耗时。

`ChunkCost::width` 枚举分块上限内 16 的倍数以及不分块或按上限分块的方案。用最重一级的层数乘以分块数和固定开销，再加上其他各级处理首块的估计成本，取最小值。只改变切分位置，尾块按实际行数计算。公式以层数近似各级耗时，适用于没有其他请求填补空档的场景。共享流水线有排队请求时仍建议单独评测。

本机用 64 和 512 token 标定，双卡用 75，四卡用 77。以下两种命令分别检查分块后 logits 和单轮生成。两条路径都使用固定归约顺序。

```bash
printf '511 512 check\n511 auto/77 check\n' > "$out/check"
cargo run --release --locked -p infer-moe --features cuda --example qwen4_chunks -- \
  4 staged "$out/inputs/forced2040.ids" "$out/check" "$WEIGHTS"/*.gguf
printf '%s\n' '"What is a pipeline bubble?"' |
  cargo run --release --locked -p infer-moe --features cuda,text --example qwen4_chat -- \
  4 128 --setup-rows 77 "$WEIGHTS"/*.gguf
```

## 四卡流式服务

四卡可以把一份权重分到四张卡上，也可以启动两个双卡副本。每个副本由独立子进程持有，四卡示例将两份 40 层权重分别放在设备 0、1 和 2、3 上。两个进程并行加载，各读同一组只读文件。第一张卡分 22 层，给做词表投影的第二张卡留出计算时间。该配置在本机每卡最高观察到约 17.3 GiB 显存占用。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
cfg=$(mktemp)
python3 - "$WEIGHTS" > "$cfg" <<'PY'
from pathlib import Path
import json, sys
shards = sorted(str(p.resolve()) for p in Path(sys.argv[1]).glob("*.gguf"))
assert len(shards) == 2
print(json.dumps(dict(model="q4", shards=shards, devices=[0,1,2,3], layers=[22,18],
                      slots_per_replica=4, chunk=256, admission_chunk=128,
                      setup_rows=75, graphs=True, port=8080)))
PY
cargo run --release --locked -p infer-serve --features qwen4 --bin infer-serve-qwen4 -- "$cfg"
```

服务仅监听 IPv4 回环地址。在另一个终端可以查看容量并发起一次流式请求。

```bash
curl -fsS http://127.0.0.1:8080/metrics
curl -fsSN -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/chat/completions \
  -d '{"model":"q4","messages":[{"role":"user","content":"计算 391 - 142。"}],"temperature":0,"max_tokens":64,"stream":true,"stream_options":{"include_usage":true},"return_token_ids":true}'
```

- 支持单条 user 消息，模板固定关闭推理。也可向 `/v1/completions` 传字符串或一维 token ID 数组。只支持贪心生成，输入加输出上限为 2,048。图像占位符和越界 ID 在进入队列前拒绝。
- 开启 `return_token_ids` 后，`token_ids` 只含可见序列，结束时的控制符另放在 `stop_token_id`。对话遇到非文本控制符就停止，usage 包含这一步。设 `ignore_eos=true` 可做定长测试，此时控制 ID 会留在原始序列里。流式解码会保留未完成的 UTF-8 字节。
- `devices` 按 `layers` 长度分组，设备号相对于可见卡列表。四级流水线可用 `layers=[11,11,11,7]`、`slots_per_replica=8`、`setup_rows=77`，只加载一份模型。把 `graphs` 设成 false 可关闭回放。省略 `setup_rows` 会关闭自适应分块。
- 每个槽位独占一份递归状态、KV 和上下文页。仅复用 KV 无法恢复完整状态，所以关闭跨请求前缀缓存。每个槽最多一条在途命令。引擎每次给这个请求最多 `admission_chunk` 个输入位置，流水线在其内部再按 `chunk` 分块。槽之间可交错通过各级，单个请求的提交顺序不变。
- 调度器把工作路由到负载最低的健康槽，平手时交替使用不同副本。客户端断开后先收回在途回执，再释放槽。子进程通过私有 socket 返回请求号、槽号、页代次和任务号，任一不符都停掉该副本。仅在操作系统确认子进程退出后才可退回未决页。其余副本继续服务，失效请求不会在别的副本上重放。
- `watchdog_seconds` 默认 30 秒，按每个在途任务计时。请求超时 `request_timeout_seconds` 默认 120 秒。监控标签 `replica` 在这个服务里表示逻辑槽位，取模物理副本数可得到子进程序号。整个进程退出时可用 SIGTERM 排空。服务不会自动重建已退出的子进程。

## 流式性能复验

以下脚本从 HTTP 客户端测量单并发、双并发、四并发、八并发、长输入和混合长度。每个客户端完成上一个请求后再提交下一个。使用固定输入、自由贪心续写和固定输出长度。每个工况预先定义请求数，轮次交替反向遍历工况。预热单独保存。

```bash
out=$(mktemp -d)
python3 benchmarks/qwen4/full.py --prepare "$out/inputs"
python3 benchmarks/qwen4/streaming.py "$out/http" "$out/inputs/forced2040.ids" --rounds 2
cargo test --locked -p infer-serve --features qwen4-text
python3 -m unittest discover -s benchmarks/qwen4
```

`windows.jsonl` 保存逐请求的输出 ID、首尾时间戳、每个 SSE 事件的到达偏移和 token 数。吞吐按最早请求到最后一个响应结束的时长计算，TTFT 取首个包含 ID 的事件，TPOT 按首末 ID 事件的时间差除以输出间隔数。ITL 只统计所有 ID 分开到达的请求，`itl_reqs` 记录覆盖数。时延单位为毫秒，原始事件偏移为纳秒。图捕获数与图回放数按各级实际执行累计。

## 已有会话遇到长输入

```bash
python3 benchmarks/qwen4/competition.py "$out/overlap" "$out/inputs/forced2040.ids" \
  --cases 7+1 4+4 --rounds 3
```

`7+1` 等 7 条 64 token 输入的请求分别收到至少 3 个输出 ID，再发 1 条 1,536 token 的输入。`4+4` 在 4 条生成中请求之后同时发送长度为 512、768、1,024、1,536 的输入。原有会话各生成 128 个 token，新请求各生成 32 个。首轮预热独立标记。另有 `1+1` 和 `3+1` 的低并发对照。

`pressure.jsonl` 同时保留全部请求。长输入干扰区间从第一个新请求发送到最后一个新请求收到首 ID 为止。只要已有会话的一个 ITL 区间与它有交集，就计入 `active95` 等指标，按整个间隔计时。另报受影响会话数 `affected50`、超过 50 或 100 ms 的间隔数和新请求的 TTFT。这是客户端可见区间，包含排队与网络时间。
