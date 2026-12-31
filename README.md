# deepInfer-rs

Rust 推理引擎，支持 Qwen2、Qwen3 的分页 KV、分块 Prefill、CUDA Graph 解码，以及单机 TP 和 DP。CPU 模拟器用于验证调度与资源生命周期，真实推理走 Candle 与自定义 CUDA 算子。

[CUDA 构建、并行部署与数值核对](docs/cuda.md) · [设备实验](docs/sm86-results.md) · [本地流式服务与故障注入](docs/serving.md)

在 4 张 RTX 3080 20 GiB 上，8B Q8_0 文本模型的单请求吞吐以 TP4 最高，并发 32 以 DP4 最高。测试使用引擎内的固定请求计划。网络开销、输入长度与模型配置都会改变结果。

[Qwen4-35B-A3B 文本推理](docs/qwen4.md)使用独立的 Rust/CUDA 后端。两卡按层部署，主机按需读取约 20 GiB 的逐层词嵌入表。在四卡上可部署四级流水线，或[启动两个双卡副本](docs/qwen4.md#四卡流式服务)并隔离单个副本的故障。支持 GGUF 分词、单轮生成、动态分块和逐层数值复验。

## 本地验收

```sh
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
for s in mixed overload faults prefix; do
  cargo run -p infer-cli -- "$s" --out "reports/$s"
done
```

每个目录含 summary.json 与 events.tsv。请求结果包含入队拒绝和超时，TTFT 从到达到首次输出计时，ITL 为相邻输出间隔。页峰值包括保守准入和缓存占用。结束前显式清空前缀索引。故障场景按作业号注入提交拒绝、未知提交、部分写入失败和重复完成。模拟时钟由调用者传入。

## 批次与验收入口

| 批次 | 设计取舍 | 验收 |
|---|---|---|
| B01 | 请求校验，成功与失败确认均代表设备访问结束 | cargo test input_contract |
| B02 | 最后一段 prefill 采样，decode 消费 pending，EOS 优先 | cargo test eos_priority |
| B03 | 原子整组分配，generation 隔离过期句柄 | cargo test randomized_reserve |
| B04 | 作业提交前固定页面，取消只解除 owner | cargo test cancelled_job |
| B05 | FIFO 准入，预留 prompt + max_new_tokens，允许队头阻塞 | cargo test fifo_admission |
| B06 | 最久未服务优先，单轮 token 与 chunk 上限，单在途作业 | cargo test old_request |
| B07 | 仅发布完整且已确认的 prompt 页，完整命中时重算末页取 logits | cargo test exact_hit |
| B08 | 非负成本系数保证预测单调，溢出退回固定预算，昂贵请求最小推进 | cargo test cost_target |
| B09 | 记录总量和事件独立有界，调用者取走终态释放容量 | cargo test --workspace |

输出容量按请求独立限制，每次最多预订一个采样位置。多请求可动态进入活跃集合。前缀键包含完整 token 前缀和执行命名空间。复用位置计入 computed 与 reused，scheduled 仅计提交工作。模型成本 profile 标识硬件、模型、精度、布局和版本；示例系数为合成值。该阶段的模拟后端声明分页存储能力；真实后端的能力由 B10 单独报告。

## 参考与后续

独立编写，参考仓库作为只读资料。DeepInfer 的 FLOPs 估计与预算启发了调度设计，按预测时间选择 chunk 是此项目的扩展。Rust 算法参考用于数值与模块组织，mini-vllm 参考用于引擎、页池和前缀索引。

| 来源 | 核对版本 |
|---|---|
| https://github.com/NEMOyota/DeepInfer | a679bb86ce36e883a98a97733492b686e5b9a08e |
| https://github.com/NEMOyota/deepinfer-rs-reference | 26bf788077a5a852d1d6499717b367bdeef33512 |
| https://github.com/NEMOyota/mini-vllm-rs-reference | f489d4294e7f8667cf2d53f9866a2c1886a45f30 |
| https://github.com/NEMOyota/Strata | 9f7d977d220e9fdf2ec53cf2620cdadac1cfb24e |

Qwen2.5-0.5B、Qwen3-4B 和 MiniCPM-o 4.5 的 Qwen3 文本主干已完成真机测试。具体权重、并行度、观测范围见设备实验。


## H01 混合执行

`infer-hybrid` 接收独立专家组，以显式操作确认驱动 CPU、GPU 和拷贝状态机。每个权重槽自带 generation，加载与计算期间持有 pin。淘汰只丢弃设备副本。暂存字节和拷贝 lane 共同限制传输，预取深度控制可提前发起加载的专家数。模拟器为每个操作产生单独的完成确认。引擎只在全部子操作完成并取得模拟 KV 结果后收到整批完成事件。

| 模式 | Prefill | Decode |
|---|---|---|
| cpu | CPU | CPU |
| gpu | 缺失权重按块加载后执行 | 同左 |
| hybrid | GPU streaming，超大专家转 CPU | 驻留专家走 GPU，其余走 CPU，传输激活与结果 |

```sh
cargo run -p infer-cli -- mixed --execution hybrid --simulate \
  --gpu-resident-mib 4 --staging-mib 2 --transfer-chunk-kib 1024 \
  --prefetch-depth 2 --cpu-workers 2 --sim-transfer-mib-per-tick 1 --out reports/hybrid
python3 scripts/check_scenarios.py
```

GPU 与 hybrid 需要显式传入 `--simulate`。预取消融使用 `--prefetch-depth 0`。报告另含 operations.tsv，可按 job、op、slot/generation 对照派发与完成。summary.json 记录逻辑传输字节、CPU/GPU 任务、缓存命中、暂存峰值、预算与请求结果。模拟权重、路由与 token 校验函数均为合成数据；真实 pinned memory、DMA、线程池、kernel、weighted merge 与 MoE 数值计算留待设备后端接入。本阶段验证使用 CPU 运行，真实 GPU 测试未执行。

## B10 · Qwen2、Candle 与 FlashInfer

`infer-cli model` 使用同一个 Engine、调度器、前缀索引和页面 lease。模型加载器支持 HF 单文件或分片 Safetensors，也支持已验证的 Qwen3 Q8_0 GGUF 文本权重。此入口接受 Token ID，默认在 CPU 上以 FP32 贪心生成。

```sh
cargo run -p infer-cli -- model --weights crates/infer-candle/tests/fixtures/tiny \
  --prompt 1,7,11,19,17,2 --prompt 1,7,11,19,5 --max-new-tokens 3 --chunk 2
cargo test -p infer-candle --test oracle
```

一个 BatchPlan 的 token 被打包后一起执行 embedding、Q/K/V 投影和 MLP。RoPE 使用每个请求的绝对位置。各层持有独立的 NHD 键和值缓冲区，写入前验证 slot、generation、有效长度及同一批次的读写冲突。只对需要采样的行投影到词表。设备同步后才返回整体完成，栅栏状态未知时保留 lease。

| 实现 | 数据类型 | Attention 读取 KV 的方式 |
|---|---|---|
| Candle CPU | FP32 | 按块表取页，按请求拼接有效 K/V，执行带因果 mask 的 GQA |
| Candle CUDA | FP16 | 与 CPU 相同的分页存储与拼接逻辑，使用 CUDA 张量算子 |
| Candle CUDA + FlashInfer | FP16，head_dim=64/128 | 直接传入 Candle 的设备缓冲区、真实块表和每个请求的末页长度，单个批次使用 causal FA2 kernel 覆盖 prefill 与 decode |

FlashInfer 接口使用 v0.2.5 的 C++ 模板，支持按批次选择 tile 大小，每个 batch 的设备索引表在各层复用。它采用完整上下文和标准 RoPE。Qwen2.5-0.5B 的 head_dim 为 64。设备示例支持单卡、TP 和独立副本。H01 的专家路由继续使用模拟入口。

### CUDA 构建与验证

在 Linux 上安装与 GPU 驱动匹配的 CUDA Toolkit（包含 nvcc、cuBLAS、cuRAND、NVRTC）。CUDA_HOME 指向 toolkit 根目录，nvcc 需在 PATH 中。以下以 RTX 3080 的 SM86 为例：

```sh
export CUDA_COMPUTE_CAP=86
cargo build -p infer-cli --features cuda
cargo run -p infer-cli --features cuda -- model --device cuda --weights "$QWEN_DIR" --prompt 1,7,11,19,17,2

git clone --branch v0.2.5 --depth 1 --recurse-submodules --shallow-submodules \
  https://github.com/flashinfer-ai/flashinfer.git ../flashinfer-0.2.5
export FLASHINFER_ROOT="$(cd ../flashinfer-0.2.5 && pwd)"
cargo run -p infer-cli --features flashinfer -- model --device cuda --attention flashinfer \
  --weights "$QWEN_DIR" --prompt 1,7,11,19,17,2 --max-new-tokens 3
cargo test -p infer-candle --features cuda --test oracle cuda_logits -- --ignored
cargo test -p infer-candle --features flashinfer --test oracle flashinfer_logits -- --ignored
```

### 独立数值参考

仓库内的 tiny checkpoint 由固定随机种子的 Transformers 4.51.3 生成，包含完整 Qwen2 层、权重与独立 logits。测试覆盖不同到达时间、混合 prefill/decode、全词表 logits、EOS、取消、页面复用及完整页前缀命中。公开模型采用固定 revision。下列命令下载并生成它的参考，生成器使用 PyTorch CPU FP32 与 eager attention，每步重新计算完整上下文：

```sh
export QWEN_DIR=/path/to/qwen2.5-0.5b
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --include config.json model.safetensors --local-dir "$QWEN_DIR"
python scripts/qwen_oracle.py "$QWEN_DIR"
cargo test -p infer-candle --test oracle public_checkpoint -- --ignored
```

依赖版本由 Cargo.lock 固定。Candle 为 0.11.1（MIT 或 Apache-2.0），FlashInfer 源码依赖为 592b110a78725e034daf3a3c978053e7dae92e5c（Apache-2.0）。原生适配器调用该版本的头文件，参考权重与运行时依赖分别由各自项目提供。

tiny Qwen2 的 CPU FP32 全词表 logits 对照最大绝对误差为 3.3e-7。真机结果按模型、精度与拓扑单独记录。
