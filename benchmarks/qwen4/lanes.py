"""Validate qwen4_lanes JSONL for one frozen plan and print raw window statistics.
Timestamps start after the inputs for every replica have been constructed.
Keep warmups in the audit output. They must be excluded from reported rates.
"""

import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def percentile(v):
    return sorted(v)[math.ceil(0.95 * len(v)) - 1]


def analyze(paths):
    reference = {}
    original = None
    rows = []
    for path in paths:
        with path.open() as f:
            stream = map(json.loads, f)
            meta = next(stream)
            dp = meta["dp"]
            pp = meta["pp"]
            size = meta["slots"] // dp
            require(
                dp * pp == meta["gpus"]
                and size * dp == meta["slots"]
                and meta["graphs"] == meta["slots"] * pp,
                path,
            )
            layers = meta.get(
                "layers", [(i + 1) * 40 // pp - i * 40 // pp for i in range(pp)]
            )
            require(len(layers) == pp and min(layers) > 0 and sum(layers) == 40, path)
            plan = []
            grouped = set()
            for i, w in enumerate(stream):
                c, n, p, o = (w[k] for k in ("c", "n", "prompt", "output"))
                width = w.get("width", 1)
                plan.append((w["label"], c, n, p, o))
                loc = f"{path} window {i}"
                require(
                    w["window"] == i
                    and 0 < c <= min(n, meta["slots"])
                    and p >= 1
                    and o >= 1
                    and p + o <= 2049,
                    loc,
                )
                if "decode_graphs" in w or width != 1 or "group_graphs" in meta:
                    require(
                        isinstance(width, int)
                        and 1 <= width <= min(size, meta["chunk"])
                        and (
                            width == 1
                            or (c % (width * dp) == 0 and n % (width * dp) == 0)
                        )
                        and w.get("decode_graphs") == n // width * (o - 1) * pp,
                        f"{loc} bad decode width or physical replay count",
                    )
                    if width > 1:
                        grouped.add(width)
                times = w["replica_ns"]
                require(
                    len(times) == dp
                    and w["ns"] == max(times)
                    and w["ns"] > 0
                    and w["tokens"] == n * o,
                    loc,
                )
                require(math.isclose(w["tok_s"], n * o * 1e9 / w["ns"]), loc)
                requests = [next(stream, None) for _ in range(n)]
                first, inter, end = [], [], []
                done = {}
                ranks = [0] * dp
                for j, r in enumerate(requests):
                    pos = f"{loc} request {j}"
                    require(r and r["window"] == i and r["j"] == j, pos)
                    slot = r["slot"]
                    rank = i % dp if c == 1 else j % dp
                    require(
                        0 <= slot < meta["slots"]
                        and slot // size == r["replica"] == rank,
                        pos,
                    )
                    arrival = r["admitted_ns"]
                    ts = r["done_ns"]
                    choices = r["choices"]
                    require(
                        len(ts) == o == len(choices)
                        and arrival == done.get(slot, 0)
                        and ts[0] > arrival,
                        pos,
                    )
                    require(all(a < b for a, b in zip(ts, ts[1:])), pos)
                    require(
                        all(
                            isinstance(k, int) and k >= 0 and math.isfinite(score)
                            for k, score in choices
                        ),
                        pos,
                    )
                    ranks[rank] = max(ranks[rank], ts[-1])
                    done[slot] = ts[-1]
                    key = p, j
                    old = reference.get(key, [])
                    kept = min(o, len(old))
                    if old[:kept] != choices[:kept]:
                        index = next(k for k in range(kept) if old[k] != choices[k])
                        raise ValueError(f"{pos} differs at step {index}")
                    if len(old) < o:
                        reference[key] = choices
                    first.append((ts[0] - arrival) / 1e6)
                    inter.extend((b - a) / 1e6 for a, b in zip(ts, ts[1:]))
                    end.append((ts[-1] - arrival) / 1e6)
                require(
                    len(done) == c
                    and all(
                        (e == 0 and limit == 0) or 0 < e <= limit
                        for e, limit in zip(ranks, times)
                    ),
                    loc,
                )
                row = dict(
                    run=str(path),
                    dp=dp,
                    pp=pp,
                    layers="/".join(map(str, layers)),
                    slots=meta["slots"],
                    chunk=meta["chunk"],
                    window=i,
                    phase=w["label"],
                    c=c,
                    prompt=p,
                    output=o,
                    n=n,
                    decode_width=width,
                    stage_replays=w.get("decode_graphs"),
                    tok_s=w["tok_s"],
                )
                for metric, items in [("first", first), ("itl", inter), ("e2e", end)]:
                    for stat, fn in [
                        ("p50", median),
                        ("p95", percentile),
                        ("max", max),
                    ]:
                        row[f"{metric}_{stat}_ms"] = fn(items) if items else None
                rows.append(row)
            require(
                plan and (original is None or original == plan), f"{path} plan mismatch"
            )
            require(
                meta.get("group_graphs", 0) == len(grouped) * meta["gpus"],
                f"{path} group graph inventory mismatch",
            )
            original = plan
    require(rows, "no window data")
    return rows


if __name__ == "__main__":
    result = analyze(map(Path, sys.argv[1:]))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]))
    writer.writeheader()
    writer.writerows(result)
