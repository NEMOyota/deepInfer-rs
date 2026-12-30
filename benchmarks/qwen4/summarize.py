"""Print medians only after checking the per-rank graph comparison and the plan."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median


def read(path, plan, ranks):
    files = sorted(path.glob("rank-*.jsonl"))
    if len(files) != ranks:
        raise ValueError(f"{path} expected {ranks} rank logs, found {len(files)}")
    expected = {(int(layer), m) for layer, ms in plan.items() for m in ms}
    by_rank = {}
    for p in files:
        with p.open() as f:
            config = json.loads(next(f))
            dev = config["device"]
            rows = {}
            for item in map(json.loads, f):
                key = (item["layer"], item["m"])
                if item["rank"] != dev or key in rows or item["graph_checks"] != 3:
                    raise ValueError(
                        f"bad rank, duplicate or missing graph check {p} {key}"
                    )
                windows = item["us"]
                if len(windows) != 5 or not all(0 < t < float("inf") for t in windows):
                    raise ValueError(f"bad windows {p} {key}")
                rows[key] = item
            if rows.keys() != expected:
                raise ValueError(f"incomplete plan {p}")
            by_rank[dev] = rows
    if by_rank.keys() != set(range(ranks)):
        raise ValueError(f"unexpected rank membership {path}")
    for m in sorted({m for _, m in expected}):
        times = []
        errors = []
        for key in sorted(expected):
            if key[1] != m:
                continue
            vals = [x[key] for x in by_rank.values()]
            times.append(median(max(v["us"][i] for v in vals) for i in range(5)))
            errors.extend(x["relative_l2"] for x in vals)
        yield [
            path,
            ranks,
            m,
            len(times),
            median(times),
            min(times),
            max(times),
            max(errors),
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("ranks", type=int)
    parser.add_argument("outputs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error("rank count must be positive")
    plan = json.loads(args.plan.read_text())
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "path",
            "ranks",
            "rows",
            "layers",
            "p50_us",
            "min_us",
            "max_us",
            "max_relative_l2",
        ]
    )
    for path in args.outputs:
        writer.writerows(read(path, plan, args.ranks))
