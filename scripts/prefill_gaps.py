"""Profile C1 sweeps from an Nsight Systems SQLite export on one GPU.

Use prefill-gaps.json with 3 warmups and 1 repeat. Each request ends with
one 4-byte device-to-host copy per sample. For each request the first copy
delimits prefill. Report kernel duration sums on this single compute stream.
"""

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def profile(db, plan):
    ends = [
        r[0]
        for r in db.execute(
            "SELECT end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 AND bytes=4 ORDER BY start"
        )
    ]
    if (
        len(ends) != sum(4 * r["decode"] for r in plan)
        or db.execute(
            "SELECT count(distinct deviceId) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()[0]
        != 1
    ):
        raise ValueError(
            "expected a C1 sweep with four invocations per shape on a single device"
        )
    pos = 0
    for spec in plan:
        (m,) = spec["prompts"]
        pos += 3 * spec["decode"]  # Exclude all warmups.
        left, right = ends[pos - 1], ends[pos]
        pos += spec["decode"]
        kernels = list(
            db.execute(
                "SELECT s.value,k.start,k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND k.end<=? ORDER BY k.start",
                (left, right),
            )
        )
        if not kernels or any(a[2] > b[1] for a, b in zip(kernels, kernels[1:])):
            raise ValueError("missing or overlapping GPU kernels")
        times = Counter()
        for name, start, end in kernels:
            times[name] += end - start
        total = sum(times.values())
        mm = times["prefill_mm"]
        attention = times["BatchPrefillWithPagedKVCacheKernel"]
        if not mm or not attention:
            raise ValueError("expected compressed prefill with paged attention")
        timings = total, mm, attention, total - mm - attention
        yield [m, *(round(v / 1e6, 4) for v in timings)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("--plan", type=Path, default=Path("benchmarks/prefill-gaps.json"))
    args = p.parse_args()
    con = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    writer = csv.writer(sys.stdout)
    writer.writerow(["m", "kernels_ms", "mm_ms", "attention_ms", "other_ms"])
    writer.writerows(profile(con, json.loads(args.plan.read_text())))
