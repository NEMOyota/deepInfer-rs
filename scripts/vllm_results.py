"""Compare direct engine bursts. Preserve grouped deliveries and reject nonmatching plans."""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from device_results import metrics, percentile


def timing(x):
    n = len(x["prompts"])
    count = x["decode"]
    assert len(x["tokens"]) == n and all(len(t) == count for t in x["tokens"])
    if "deliveries" not in x:
        metrics(x)
    elif x["finish"] != ["length"] * n:
        raise ValueError("short completion")
    events = x.get("deliveries")
    if events is None:
        events = [[(t, 1) for t in ts] for ts in x["at_us"]]
    assert len(events) == n and all(sum(m for _, m in ev) == count for ev in events)
    ttft, tpot, e2e, gaps = [], [], [], []
    visible = 0
    for ev in events:
        assert all(m >= 1 for _, m in ev)
        times = [t / 1000 for t, _ in ev]
        assert (
            times == sorted(times) and 0 <= times[0] <= times[-1] <= x["wall_us"] / 1000
        )
        ttft.append(times[0])
        tpot.append((times[-1] - times[0]) / (count - 1))
        e2e.append(times[-1])
        if all(m == 1 for _, m in ev):
            gaps.extend(b - a for a, b in zip(times, times[1:]))
            visible += 1
    return dict(
        tok_s=n * count * 1e6 / x["wall_us"],
        ttft50_ms=percentile(ttft, 0.5),
        ttft95_ms=percentile(ttft, 0.95),
        tpot50_ms=percentile(tpot, 0.5),
        tpot95_ms=percentile(tpot, 0.95),
        e2e95_ms=percentile(e2e, 0.95),
        itl95_ms=percentile(gaps, 0.95) if gaps else None,
        itl_valid=visible,
    )


def read(directory):
    by_case = defaultdict(dict)
    plan = json.loads((directory / "plan.json").read_text())
    for line in (directory / "raw.jsonl").read_text().splitlines():
        x = json.loads(line)
        assert x["warmup"] == (x["round"] <= 0)
        if x["warmup"]:
            continue
        case = next(c for c in plan if c["name"] == x["case"])
        assert x["prompts"] == case["prompts"] and x["decode"] == case["decode"]
        assert x["round"] not in by_case[x["case"]]
        by_case[x["case"]][x["round"]] = x
    assert len(by_case) == len(plan)
    for case in by_case.values():
        assert set(case) == set(range(1, max(case) + 1))
    return by_case


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("control", type=Path)
    cli.add_argument("comparison", type=Path, nargs="+")
    args = cli.parse_args()
    control = read(args.control)
    totals = []
    for folder in [args.control, *args.comparison]:
        assert json.loads((folder / "plan.json").read_text()) == json.loads(
            (args.control / "plan.json").read_text()
        )
        for name, observations in read(folder).items():
            base = control[name]
            assert observations.keys() == base.keys() and 1 in base
            rates = []
            diff = self_diff = n = 0
            for repeat, x in observations.items():
                rates.append(timing(x))
                n += len(x["tokens"])
                diff += sum(
                    i != j
                    for i, j in zip(x["tokens"], base[repeat]["tokens"], strict=True)
                )
                self_diff += sum(
                    i != j
                    for i, j in zip(x["tokens"], observations[1]["tokens"], strict=True)
                )
            medians = {
                k: round(statistics.median(v[k] for v in rates), 4)
                if all(v[k] is not None for v in rates)
                else None
                for k in rates[0]
                if k != "itl_valid"
            }
            totals.append(
                dict(
                    session=folder.name,
                    case=name,
                    windows=len(rates),
                    **medians,
                    requests=n,
                    valid_itl=sum(v["itl_valid"] for v in rates),
                    diff_requests=diff,
                    self_diff=self_diff,
                )
            )
    out = csv.DictWriter(sys.stdout, fieldnames=totals[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(totals)


if __name__ == "__main__":
    main()
