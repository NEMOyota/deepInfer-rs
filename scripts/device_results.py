"""Summarize raw device_bench windows. Keep same-index comparisons and token deltas."""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def percentile(values, p):
    """Nearest rank, including isolated long gaps."""
    return sorted(values)[math.ceil(len(values) * p) - 1]


def metrics(row):
    at = row["at_us"]
    assert row["jobs"] > 0 and row["free_pages"] == row.get("pages", 2048)
    assert len(at) == len(row["tokens"]) == len(row["prompts"])
    assert row["work"] == sum(row["prompts"]) + len(at) * (row["decode"] - 1)
    return timing(row)


def timing(row):
    at = row["at_us"]
    assert row["wall_us"] and all(
        len(seq) == len(ts) == row["decode"] and ts == sorted(ts)
        and 0 <= ts[0] <= ts[-1] <= row["wall_us"] for seq, ts in zip(row["tokens"], at)
    )
    visible = [t[0] / 1000 for t in at]
    gaps = [(b - a) / 1000 for ts in at for a, b in zip(ts, ts[1:])]
    tpot = [(ts[-1] - ts[0]) / (1000 * (len(ts)-1)) for ts in at if len(ts)>1]
    return dict(
        tok_s=1e6 * len(at) * row["decode"] / row["wall_us"],
        ttft50_ms=percentile(visible, .5), ttft95_ms=percentile(visible, .95),
        tpot50_ms=percentile(tpot, .5) if tpot else None,
        tpot95_ms=percentile(tpot, .95) if tpot else None,
        itl95_ms=percentile(gaps, .95) if gaps else None,
        itl99_ms=percentile(gaps, .99) if gaps else None,
        e2e95_ms=percentile([t[-1]/1000 for t in at], .95),
        wall_ms=row["wall_us"]/1000,
    )


def load(path):
    cases = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["case"]
        num = row["round"]
        assert num not in cases[key] and row["warmup"] == (num <= 0)
        metrics(row)
        cases[key][num] = row
    assert cases
    for rounds in cases.values():
        assert min(rounds) <= 0 < max(rounds) and set(rounds) == set(range(min(rounds),max(rounds)+1))
    return cases


def compare(a, b):
    for k in ("case","prompts","decode","jobs","work"):
        if a[k] != b[k]:
            raise ValueError(f"unmatched {k}")
    return sum(left != right for left,right in zip(a["tokens"],b["tokens"],strict=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", nargs="+", type=Path)
    parser.add_argument("--windows",action="store_true")
    opts = parser.parse_args()
    baseline = load(opts.raw[0])
    out=[]
    for file in opts.raw:
        data=load(file)
        assert data.keys()==baseline.keys()
        for name,rounds in data.items():
            diffs=[]; measurements=[]
            for num,r in rounds.items():
                if num <= 0:
                    continue
                diff=compare(baseline[name].get(num,baseline[name][1]),r)
                diffs.append(diff)
                stats=metrics(r)
                measurements.append(stats)
                if opts.windows:
                    out.append(dict(run=file.parent.name, case=name,round=num,**stats,
                                    diff_requests=diff,requests=len(r["tokens"])))
            if opts.windows:
                continue
            med={k:round(statistics.median(m[k] for m in measurements),3) if v is not None else None
                 for k,v in measurements[0].items()}
            out.append(dict(run=file.parent.name,case=name,windows=len(measurements),**med,
                            diff_requests=sum(diffs), requests=sum(len(r["tokens"]) for n,r in rounds.items() if n>0)))
    writer=csv.DictWriter(sys.stdout,fieldnames=out[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)


if __name__ == "__main__":
    main()
