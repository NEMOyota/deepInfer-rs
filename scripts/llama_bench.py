"""Matched batch geometry control using llama.cpp f498f864f and no network.

Use device_alignment --export geometry first. This excludes queue planning from
the control, keeps the same token budget and allows either model to diverge.
"""

import argparse
import ctypes as c
import json
import pathlib
import statistics
from collections import defaultdict


def prompt(row, length):
    seed = 0x9E3779B9 ^ row
    out = []
    for _ in range(length):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        out.append(1 + seed % 30000)
    return out


def inputs(geometry, case):
    # Validate bounds before exposing contiguous buffers to the native control.
    sizes = case["prompts"]
    steps = geometry[case["name"]]
    assert 0 < len(sizes) <= 128 and 0 < case["decode"] <= 65536
    assert (
        all(n > 0 for n in sizes)
        and sum(sizes) + len(sizes) * case["decode"] <= case["pages"] * 16 <= 2**30
    )
    assert 0 < case["budget"] <= 65536 and 0 < case["chunk"] <= case["budget"]
    assert all(0 < len(rows) <= len(sizes) for rows in steps)
    packet = []
    for rows in steps:
        packet.append(len(rows))
        assert len({r[0] for r in rows}) == len(rows)
        for row in rows:
            assert len(row) == 4
            packet.extend(map(int, row))
    assert all(0 <= n < 2**31 for n in packet) and len(packet) < 2**31
    lengths = (c.c_int * len(sizes))(*sizes)
    prompts = (c.c_int * sum(sizes))(
        *(v for i, n in enumerate(sizes) for v in prompt(i, n))
    )
    return lengths, prompts, (c.c_int * len(packet))(*packet)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("library")
    p.add_argument("geometry", type=pathlib.Path)
    p.add_argument("plan", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--ubatch", type=int, default=512)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cpu-sampling", action="store_true")
    args = p.parse_args()
    geometry = defaultdict(list)
    for line in args.geometry.read_text().splitlines():
        data = json.loads(line)
        geometry[data["case"]].append(data["rows"])
    scenarios = json.loads(args.plan.read_text())
    assert len({(s["pages"], s["budget"]) for s in scenarios}) == 1
    max_seq = max(len(s["prompts"]) for s in scenarios)
    assert all(s["name"] in geometry for s in scenarios)
    assert args.repeats > 0 and args.gpus > 0
    plans = [inputs(geometry, s) for s in scenarios]
    lib = c.CDLL("libllama.so", mode=c.RTLD_GLOBAL)
    mod = c.CDLL(args.library)
    i, p = c.c_int, c.c_void_p
    mod.control_open.argtypes = [c.c_char_p, i, i, i, i, i, i]
    mod.control_open.restype = p
    mod.control_run.argtypes = [p, i, i, p, p, p, i, p, p]
    mod.control_run.restype = c.c_int64
    mod.control_close.argtypes = [p]
    mod.control_close.restype = None
    a = scenarios[0]
    ctx = mod.control_open(
        args.weights.encode(),
        args.gpus,
        max_seq,
        a["pages"] * 16,
        a["budget"],
        args.ubatch,
        not args.cpu_sampling,
    )
    if not ctx:
        raise RuntimeError(f"cannot start {lib}")
    try:
        with args.out.open("x") as file:
            for scenario, (sizes, prompts, seq) in zip(scenarios, plans):
                n, d = len(sizes), scenario["decode"]
                rates = []
                for repeat in range(-2, args.repeats + 1):
                    tokens = ((c.c_int * d) * n)()
                    times = ((c.c_int64 * d) * n)()
                    elapsed = mod.control_run(
                        ctx, n, d, sizes, prompts, seq, len(seq), tokens, times
                    )
                    if elapsed <= 0:
                        raise RuntimeError(f"failed {scenario['name']} {repeat}")
                    data = dict(
                        scenario,
                        round=repeat,
                        warmup=repeat <= 0,
                        case=scenario["name"],
                        wall_us=elapsed,
                        tokens=[list(t) for t in tokens],
                        finish=["length"] * n,
                        deliveries=[[(t, 1) for t in row] for row in times],
                        backend_sampling=not args.cpu_sampling,
                    )
                    file.write(json.dumps(data, separators=(",", ":")) + "\n")
                    file.flush()
                    if repeat > 0:
                        rates.append(n * d * 1e6 / elapsed)
                print(scenario["name"], round(statistics.median(rates), 2), flush=True)
    finally:
        mod.control_close(ctx)


if __name__ == "__main__":
    main()
