"""Time closed-loop or timestamped SSE traffic on a private local server."""

import asyncio
import json
import os
from pathlib import Path
import time
from serve_probe import cli, complete, drain, prompt, run


def cpu_seconds(pid):
    ticks = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
    return (int(ticks[11]) + int(ticks[12])) / os.sysconf("SC_CLK_TCK")


def build(case, cfg, seed):
    sizes = case["prompts"]
    prefix = case.get("shared", 0)
    family = case.get("families", [0] * len(sizes))
    assert len(family) == len(sizes)
    bodies = []
    fixed = case.get("token_ids")
    if fixed is not None and (prefix or len(fixed) != len(sizes)):
        raise ValueError(
            "token_ids requires one complete prompt per slot and no synthetic shared prefix"
        )
    for i, n in enumerate(sizes):
        assert n > prefix
        if fixed is not None:
            ids = fixed[i]
            if len(ids) != n or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError(f"invalid token IDs for slot {i}")
        else:
            ids = prompt(100000 + 256 * seed + family[i], prefix) + prompt(
                10000 + 256 * seed + i if prefix else i, n - prefix
            )
        bodies.append(
            dict(
                prompt=ids,
                model=cfg["model"],
                max_tokens=case["decode"],
                ignore_eos=True,
            )
        )
    return bodies


async def measure(client, cfg, args, case, round_no, seed):
    bodies = build(case, cfg, seed)
    offsets = case.get("offsets_ms", [0] * len(bodies))
    assert len(offsets) == len(bodies)
    limit = asyncio.Semaphore(case.get("concurrency", len(bodies)))
    before = await drain(client)

    async def one(i):
        if offsets[i]:
            await asyncio.sleep(
                max(0, (start + int(offsets[i] * 1e6) - time.perf_counter_ns()) / 1e9)
            )
        async with limit:
            t0 = (time.perf_counter_ns() - start) // 1000
            try:
                row = await complete(client, bodies[i])
                return dict(id=i, start_us=t0, **row)
            except Exception as exc:
                return dict(id=i, start_us=t0, error=repr(exc))

    cpu = cpu_seconds(args.pid)
    start = time.perf_counter_ns()
    samples = await asyncio.gather(*(one(i) for i in range(len(bodies))))
    elapsed = (time.perf_counter_ns() - start) // 1000
    server_cpu = cpu_seconds(args.pid) - cpu
    after = await drain(client)
    delta = {k: v - before[k] for k, v in after.items() if "_total" in k}
    late = any(
        v
        for k, v in delta.items()
        if k.startswith(("deepinfer_graph_primes", "deepinfer_graph_captures"))
    )
    return dict(
        case=case["name"],
        round=round_no,
        warmup=round_no <= 0,
        seed=seed,
        wall_us=elapsed,
        server_cpu_s=server_cpu,
        samples=samples,
        delta=delta,
        end=after,
        late=late,
    )


async def load(client, cfg, args):
    if not cfg.get("prime_graphs"):
        raise ValueError("Set prime_graphs=true for timed runs")
    cases = json.loads(args.plan.read_text())
    assert len(cases) == len(set(x["name"] for x in cases))
    assert args.warmup >= 1 and args.repeats >= 1
    (args.out / "plan.json").write_text(json.dumps(cases))
    start = await drain(client)
    (args.out / "start.json").write_text(json.dumps(start))
    seq = 0
    with (args.out / "raw.jsonl").open("x") as f:
        for case in cases:
            for r in range(1 - args.warmup, args.repeats + 1):
                rec = await measure(client, cfg, args, case, r, seq)
                seq += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                assert not any("error" in s for s in rec["samples"]), rec["case"]
                n = len(rec["samples"])
                assert rec["delta"]["deepinfer_completed_total"] == n
                assert rec["warmup"] or not rec["late"]
                print(
                    case["name"],
                    r,
                    n,
                    round(n * case["decode"] * 1e6 / rec["wall_us"], 2),
                )


if __name__ == "__main__":
    parser = cli(__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    asyncio.run(run(parser.parse_args(), load))
