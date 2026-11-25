# deepInfer-rs

Rust 控制与资源管理原型。Engine 单线程拥有请求、批次和资源账本。后端通过 submit/poll 确认设备访问结束。CPU 上的确定性模拟器逐位置读写分页 token，并从完整历史生成校验用 token。所有时间单位为 logical ticks。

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

输出容量按请求独立限制，每次最多预订一个采样位置。多请求可动态进入活跃集合。前缀键包含完整 token 前缀和执行命名空间。复用位置计入 computed 与 reused，scheduled 仅计提交工作。模型成本 profile 标识硬件、模型、精度、布局和版本；示例系数为合成值。当前设备后端只支持分页存储的契约，未验证直接分页 attention、真实模型 logits、GPU 性能。

## 参考与后续

独立编写，参考仓库作为只读资料。DeepInfer 的 FLOPs 估计与预算启发了调度设计，按预测时间选择 chunk 是此项目的扩展。Rust 算法参考用于数值与模块组织，mini-vllm 参考用于引擎、页池和前缀索引。

| 来源 | 核对版本 |
|---|---|
| https://github.com/NEMOyota/DeepInfer | a679bb86ce36e883a98a97733492b686e5b9a08e |
| https://github.com/NEMOyota/deepinfer-rs-reference | 26bf788077a5a852d1d6499717b367bdeef33512 |
| https://github.com/NEMOyota/mini-vllm-rs-reference | f489d4294e7f8667cf2d53f9866a2c1886a45f30 |
| https://github.com/NEMOyota/Strata | 9f7d977d220e9fdf2ec53cf2620cdadac1cfb24e |

B10 计划固定权重与输入、独立生成 logits 参考，再接入 CPU 单请求、真实批处理和 KV。Qwen2.5-0.5B 属于 dense 模型。B11 在真实后端上测量同步基线和异步重叠，B12 根据瓶颈选择设备优化。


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
