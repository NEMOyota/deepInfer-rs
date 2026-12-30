"""Engine-visible reference run with the same frozen prompts and sampling contract.

Use an isolated process. Record DELTA deliveries with their own timestamps and
keep the grouped events to avoid presenting merged tokens as separate samples.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

from vllm import EngineArgs, SamplingParams, __version__
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.llm_engine import LLMEngine


def prompt(row, length):
    seed = 0x9E3779B9 ^ row
    ids = []
    for _ in range(length):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        ids.append(1 + seed % 30000)
    return ids


def burst(engine, case, repeat, label):
    n = len(case["prompts"])
    count = case["decode"]
    inputs = [
        {"prompt_token_ids": prompt(i, size)} for i, size in enumerate(case["prompts"])
    ]
    params = SamplingParams(
        max_tokens=count,
        temperature=0,
        ignore_eos=True,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )
    names = [f"{case['name']}_{repeat}_{i}" for i in range(n)]
    lookup = {name: i for i, name in enumerate(names)}
    assert not engine.has_unfinished_requests()
    tokens = [[] for _ in names]
    deliveries = [[] for _ in names]
    finish = [None] * n
    steps = 0
    before = perf_counter_ns()
    for name, data in zip(names, inputs, strict=True):
        engine.add_request(name, data, params)
    while engine.has_unfinished_requests():
        result = engine.step()
        time_us = (perf_counter_ns() - before) // 1000
        if time_us > 180_000_000:
            raise TimeoutError("inference window timed out")
        steps += 1
        for out in result:
            i = lookup[out.request_id]
            for x in out.outputs:
                if x.token_ids:
                    tokens[i].extend(x.token_ids)
                    deliveries[i].append((time_us, len(x.token_ids)))
                if x.finish_reason is not None:
                    finish[i] = x.finish_reason
    elapsed = (perf_counter_ns() - before) // 1000
    if any(len(seq) != count for seq in tokens) or finish != ["length"] * n:
        raise ValueError(f"invalid completion: {list(map(len, tokens))} {finish}")
    return dict(
        case=case["name"],
        backend=label,
        round=repeat,
        warmup=repeat <= 0,
        prompts=case["prompts"],
        decode=count,
        wall_us=elapsed,
        tokens=tokens,
        deliveries=deliveries,
        finish=finish,
        steps=steps,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("plan", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--tp", type=int, default=1)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--eager", action="store_true")
    cli.add_argument("--sync", action="store_true")
    cli.add_argument("--max-seqs", type=int, default=128)
    args = cli.parse_args()
    plan = json.loads(args.plan.read_text())
    first = plan[0]
    if not all(
        c["budget"] == first["budget"]
        and c["chunk"] == first["chunk"]
        and len(c["prompts"]) <= args.max_seqs
        and c["decode"] >= 2
        for c in plan
    ):
        raise ValueError(
            "expected one common budget, positive decode and bounded concurrency"
        )
    config = dict(
        model=str(args.weights),
        skip_tokenizer_init=True,
        trust_remote_code=False,
        dtype="float16",
        tensor_parallel_size=args.tp,
        seed=0,
        max_model_len=4096,
        block_size=16,
        num_gpu_blocks_override=2048,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=first["chunk"],
        max_num_batched_tokens=first["budget"],
        max_num_seqs=args.max_seqs,
        enforce_eager=args.eager,
        disable_log_stats=True,
        async_scheduling=not args.sync,
        generation_config="vllm",
    )
    if not args.eager:
        config["cudagraph_capture_sizes"] = [
            w for w in (1, 2, 4, 8, 16, 32, 64, 128) if w <= args.max_seqs
        ]
    label = (
        f"vllm-tp{args.tp}-"
        + ("eager" if args.eager else "graphs")
        + ("-sync" if args.sync else "-async")
    )
    meta = dict(
        version=__version__,
        settings=config,
        plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
    )
    with (args.out / "settings.json").open("x") as fp:
        json.dump(meta, fp, indent=2)
    start = perf_counter_ns()
    engine = LLMEngine.from_engine_args(EngineArgs(**config))
    try:
        meta["startup_s"] = (perf_counter_ns() - start) * 1e-9
        effective = engine.vllm_config
        for name in [
            "model_config",
            "scheduler_config",
            "cache_config",
            "compilation_config",
        ]:
            meta[name] = str(getattr(effective, name))
        (args.out / "effective.json").write_text(json.dumps(meta, indent=2) + "\n")
        with (args.out / "raw.jsonl").open("x") as output:
            for case in plan:
                for repeat in range(-2, args.repeats + 1):
                    row = burst(engine, case, repeat, label)
                    print(
                        json.dumps(row, separators=(",", ":")), file=output, flush=True
                    )
                    print(label, case["name"], repeat, row["wall_us"], flush=True)
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
