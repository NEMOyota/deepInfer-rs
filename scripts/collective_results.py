"""Summarize CUDA event intervals for one or more collective_bench directories.

All processes must report the same run matrix. Each observation is the largest
rank interval for that window, not the sum of times across devices. Exclude
round zero and report variability for the remaining five windows.
"""

import argparse
import csv
import math
import statistics as stats
import sys
from pathlib import Path


def read(path):
    data = {}
    observed = None
    for f in path.glob("rank-*.csv"):
        with f.open() as raw:
            for r in csv.DictReader(raw):
                world, width, rows, rank, size, repeat, calls = (
                    int(r[x])
                    for x in (
                        "world",
                        "width",
                        "rows",
                        "rank",
                        "bytes",
                        "round",
                        "calls",
                    )
                )
                info = world, width, calls
                if observed is None:
                    observed = info
                if (
                    info != observed
                    or not 0 <= rank < world
                    or f.name != f"rank-{rank}.csv"
                    or size != 2 * rows * width
                ):
                    raise ValueError(f"inconsistent configuration: {f}")
                key = rows, repeat, rank
                t = float(r["us_call"])
                if key in data or not math.isfinite(t) or t <= 0:
                    raise ValueError(f"bad timing: {f}")
                data[key] = t
    if observed is None:
        raise ValueError(f"empty experiment: {path}")
    world, width, calls = observed
    sizes = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    expected = {(n, i, j) for n in sizes for i in range(6) for j in range(world)}
    if set(data) != expected:
        raise ValueError(f"incomplete run: {path}")
    for n in sizes:
        worst = [max(data[n, i, j] for j in range(world)) for i in range(1, 6)]
        typical = stats.median(worst)
        size = 2 * n * width
        yield dict(
            session=path.name,
            world=world,
            width=width,
            rows=n,
            bytes=size,
            calls_per_window=calls,
            warm_windows=1,
            windows=len(worst),
            median_us=round(typical, 4),
            min_us=round(min(worst), 4),
            max_us=round(max(worst), 4),
            cv=round(stats.pstdev(worst) / stats.mean(worst), 6),
            algorithm_GBps=round(size / (typical * 1000), 4),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directories", type=Path, nargs="+")
    args = cli.parse_args()
    records = [r for p in args.directories for r in read(p)]
    out = csv.DictWriter(sys.stdout, fieldnames=records[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(records)


if __name__ == "__main__":
    main()
