# CUDA 后端与多卡复现

在 Linux 上运行，依赖 Rust 1.98、CUDA Toolkit、NCCL 2.27 和 FlashInfer v0.2.5 头文件。这里的设备测试使用 SM86、驱动 595.112.07、CUDA 13.0。单卡与多卡共用模型实现。多卡通过一个 supervisor 为每个 CUDA 设备启动独立 worker，单个副本内用 NCCL，同一进程组内按固定 rank 顺序执行。

## 构建

先按 [README](../README.md#cuda-构建与验证) 准备 `CUDA_HOME`、`FLASHINFER_ROOT` 和 `CUDA_COMPUTE_CAP`。确认当前用户能访问 GPU，动态链接器能找到 CUDA、cuBLAS、cuRAND、NVRTC 和 NCCL 共享库。

```sh
cargo build --release --locked -p infer-candle --bins --examples --features parallel
export BIN="${CARGO_TARGET_DIR:-$PWD/target}/release"
export INFER_WORKER="$BIN/infer-worker"
export NCCL_DEBUG=WARN
export RUN="$(mktemp -d)"
```

`WEIGHTS` 可指向 Qwen2/3 HF 目录或 Qwen3 文本 GGUF 文件。本轮使用 Qwen3-4B-Instruct-2507（`cdbee75f17c01a7cc42f958dc650907174af0554`）和 MiniCPM-o 4.5 的 Q8_0 GGUF 文本主干（文件 SHA-256 为 `ae6af22ad3b7f1a7bf667922af84b9eb3e2199cc86f402702eaf9b054054788d`）。没有运行视觉或音频编码器。

## 分组和资源边界

- 载入分片时先验证布局与长度，再按 rank 读取所需权重。Q/K/V 与门控矩阵按输出行切，输出与 down 投影按输入列切。若 KV 头少于 rank，按完整查询组复制对应 KV 头。
- 每个 rank 持有同一批次和本地 KV。单层注意力输出与 MLP 各执行一次求和。默认 FP16，`sum32` 可把部分和转成 FP32 通信后再转回 FP16，适合定位数值差异。
- `-shard` 将词表按行分片。每个 rank 把本地最大 FP32 分数与反向词号编码为一个 64 位键，再做一次全局最大值归约。相同分数选较小的全局词号。诊断时才收集完整 logits。
- 每个副本由一个 Engine 持有请求。派发后不允许跨副本迁移。worker 退出、回复不一致或超时时，全组停止并回收进程。收到设备完成确认前，取消请求的在途页仍有 lease。
- 图只捕获选定的纯解码宽度。每轮更新槽位、位置、实际页号、末页有效长度和输入 ID。缺少精确宽度时使用普通提交。预填充走 causal FA2，同一批次可以包含分块输入和解码行。

## 单卡、TP 和 DP

脚本输入为预分词 Token ID。每种形状预热三次后正式测三次，固定长度贪心生成，忽略 EOS。每轮并发请求同时入队。日志保留每个输出 ID、引擎观测时间、图命中和剩余页数。进程启动、权重加载和捕获不计入正式吞吐。每轮先算指标，再跨正式窗口取中位数，延迟分位数用 nearest rank。

```sh
# 单卡，分别展开权重和直接使用 Q8_0。只适用于支持的 GGUF。
for mode in tile64-f32 q8-f32 q8all-f32; do
  mkdir "$RUN/$mode"
  CUDA_VISIBLE_DEVICES=0 "$BIN/examples/device_bench" "$WEIGHTS" "$mode" \
    benchmarks/gguf-8b.json 3 >"$RUN/$mode/raw.jsonl"
done
python3 scripts/device_results.py "$RUN"/{tile64,q8,q8all}-f32/raw.jsonl

# TP2。HF 模型用 tp2-tile64-shard 和 benchmarks/sm86.json。
mkdir "$RUN/tp2"
CUDA_VISIBLE_DEVICES=0,1 "$BIN/examples/device_bench" "$WEIGHTS" tp2-q8all-shard \
  benchmarks/gguf-8b.json 3 >"$RUN/tp2/raw.jsonl"

# 4 张卡分别做 4 副本、两组双卡、单组四卡
for tp in 1 2 4; do
  mkdir "$RUN/replicas-$tp"
  CUDA_VISIBLE_DEVICES=0,1,2,3 "$BIN/examples/device_replicas" "$WEIGHTS" "$tp" "$((4/tp))" \
    benchmarks/gguf-8b.json 3 adaptive q8all >"$RUN/replicas-$tp/raw.jsonl"
done
python3 scripts/replica_results.py "$RUN"/replicas-{1,2,4}
```

上面示例使用 Bash。若 NCCL 日志也写 stdout，先保留完整输出，再将以 `{` 开始的行提取到 `raw.jsonl`。TP 需要将 `INFER_WORKER` 设为同一构建产物。CUDA 设备编号以进程内可见顺序为准，TP × DP 不得超过独立设备数。每个副本的页数相同，所以全机总 KV 容量随 DP 改变。

| 模式 | 参数 |
|---|---|
| 常规 FP16 | `flash`，或 `graph` 使用打包算子和解码图 |
| 较大查询分块 | `tile64` 或 `tile128`，根据批内平均查询长度与 GQA 分组选择 |
| 压缩权重 | `q8` 保留 Q8_0 主干矩阵，`q8all` 进一步保留压缩嵌入与输出词表 |
| 并行与精度 | 前缀 `tp2-`、`tp4-`，可紧接 `sum32-`。后缀 `-f32` 使用 FP32 分数，`-shard` 只用于 TP |

## 路由与前缀

`benchmarks/replicas.json` 覆盖冷启动、共享会话、热点集中和长短不均。依次传入 `rr,work,unbounded,adaptive` 可对照轮询、估算剩余 Token、允许任意排队偏差的前缀感知路由、按命中比例限制偏差的路由。估计只影响副本选择。实际准入仍要在目标副本上核实有效页并预留后缀。

同一批请求共享冷前缀时，`prefix_wait_steps` 允许后续请求等待已有写入者。默认 0。每轮仅登记活跃序列的下一个完整页，键为已发布的父页句柄（含 generation）和下一页完整 Token ID。收到成功回执后才发布到页树。写入者失败或取消时，下轮重新计算资格。等待上限按可准入轮次计，不能据此承诺固定毫秒数。最早等待者保留一个调度槽，其余槽位仍可处理不同的前缀。

```sh
for w in 0 4; do
  mkdir "$RUN/share-$w"
  CUDA_VISIBLE_DEVICES=0 "$BIN/examples/device_replicas" "$WEIGHTS" 1 1 \
    benchmarks/coalesce.json 3 adaptive q8all "$w" >"$RUN/share-$w/raw.jsonl"
done
python3 scripts/replica_results.py "$RUN"/share-{0,4}
cargo test --locked -p infer-testkit --test coalesce
```

## 检查数值和设备访问

```sh
# 使用独立 gguf-py 解包、PyTorch 全上下文 FP32 作为参考，默认使用两张卡。
python3 scripts/gguf_reference.py "$WEIGHTS" "$RUN/teacher"
"$BIN/examples/device_logits" "$WEIGHTS" tp2-q8all-shard \
  "$RUN/teacher/cases.json" "$RUN/teacher/tp2.f32"
python3 scripts/compare_logits.py "$RUN/teacher" torch-float32 tp2 --csv "$RUN/scores.csv"

# 负值、分块缩放、尾部遮罩、跨批宽投影和独立 CUDA 检查。
cargo test --release --locked -p infer-candle --features parallel --lib q8_mma -- --ignored
nvcc -std=c++17 -lineinfo -arch=sm_86 -O3 benchmarks/q8_sanitize.cu \
  crates/infer-candle/native/q8.cu -o "$RUN/q8-sanitize"
for tool in memcheck synccheck racecheck; do
  compute-sanitizer --error-exitcode 91 --tool "$tool" "$RUN/q8-sanitize"
done
```

对非确定性的首个分歧位置，`scripts/first_forks.py` 从原始窗口中提取样本。`device_alignment` 强制相同 Token 历史和行次序，`scripts/score_forks.py` 校验几何并比较 logits。自由生成的后续差异不能代替首个分叉步的分析。
