"""Join per-stream HTTP stalls with measured engine jobs. Trace arms are separate.

Use raw.jsonl alone for uninstrumented timing. Add step_trace in the test server
configuration to emit steps.csv in the same run directory for diagnosis. Both
clocks are monotonic, linked by the request ID and token ordinal, not epoch.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

from serve_results import percentile, window


def parse(path):
    jobs = defaultdict(list)
    emitted = defaultdict(list)
    owner = {}
    done = set()
    inflight = {}
    last = defaultdict(int)
    with path.open() as src:
        for row in csv.DictReader(src):
            idx, seq, at, job, n = (
                int(row[k])
                for k in ("replica", "request", "at_us", "job", "tokens_or_elapsed_us")
            )
            name = row["event"]
            assert at >= last[idx]
            last[idx] = at
            if name == "enqueue":
                assert seq not in owner
                owner[seq] = idx
                continue
            assert owner[seq] == idx and seq not in done
            if name == "submit":
                assert n > 0
                plan = inflight.setdefault(
                    idx, dict(replica=idx, job=job, start_us=at, prefill=0, decode=0)
                )
                assert plan["job"] == job and plan["start_us"] == at
                if seq in emitted:
                    assert n == 1
                    plan["decode"] += 1
                else:
                    plan["prefill"] += n
            elif name in ("graph", "eager", "receipt"):
                plan = inflight.pop(idx)
                assert plan["job"] == job and at - plan["start_us"] == n
                plan.update(end_us=at, duration_us=n, path=name)
                jobs[idx].append(plan)
            elif name == "emit":
                assert jobs[idx][-1]["end_us"] == at
                emitted[seq].append(len(jobs[idx]) - 1)
            else:
                assert name == "finish"
                done.add(seq)
    assert not inflight and set(owner) == done == set(emitted)
    return owner, jobs, emitted


def analyze(root, diagnostics=False):
    specs = {s["name"]: s for s in json.loads((root / "plan.json").read_text())}
    assert json.loads((root / "exit.json").read_text())["code"] == 0
    if diagnostics:
        owner, jobs, emitted = parse(root / "steps.csv")
        observed = set()
    else:
        assert not json.loads((root / "settings.json").read_text()).get("step_trace"), (
            "instrumented run, use --trace"
        )
    for line in (root / "raw.jsonl").read_text().splitlines():
        w = json.loads(line)
        if diagnostics:
            for s in w["samples"]:
                seq = int(s["request_id"].split("-")[-1])
                assert seq not in observed
                observed.add(seq)
                assert len(emitted[seq]) == len(s["tokens"])
        if w["warmup"]:
            continue
        official = window(w, specs[w["case"]])
        max_gaps = []
        gaps = []
        for s in w["samples"]:
            if any(count != 1 for _, count in s["chunks"]):
                continue
            timestamps = [t for t, _ in s["chunks"]]
            if len(timestamps) < 2:
                continue
            deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
            max_gaps.append(max(deltas))
            gaps.extend(deltas)
            if diagnostics:
                seq = int(s["request_id"].split("-")[-1])
                idx = owner[seq]
                j = jobs[idx]
                for i, gap in enumerate(deltas, 1):
                    p, q = emitted[seq][i - 1 : i + 1]
                    assert p < q and j[q]["decode"] > 0
                    between = j[p + 1 : q + 1]
                    yield dict(
                        run=root.name,
                        case=w["case"],
                        round=w["round"],
                        slot=s["id"],
                        request=seq,
                        replica=idx,
                        token=i,
                        job=j[q]["job"],
                        nsteps=q - p,
                        prompt=sum(r["prefill"] for r in between),
                        last_prompt=j[q]["prefill"],
                        last_decode=j[q]["decode"],
                        path=j[q]["path"],
                        server_gap_us=j[q]["end_us"] - j[p]["end_us"],
                        job_us=sum(r["duration_us"] for r in between),
                        client_gap_us=gap,
                        arrival_us=s["start_us"] + timestamps[i],
                    )
        if not diagnostics:
            req = len(max_gaps)
            assert (
                req == official["itl_requests"]
                and len(gaps) == official["itl_samples"]
                and req
            )
            yield dict(
                run=root.name,
                case=w["case"],
                round=w["round"],
                requests=official["requests"],
                eligible=req,
                intervals=len(gaps),
                tok_s=official["tok_s"],
                ttft95=official["ttft95_ms"],
                tpot95=official["tpot95_ms"],
                p95=official["itl95_ms"],
                p99=official["itl99_ms"],
                maximum=max(gaps) / 1000,
                worst95=percentile(max_gaps, 0.95),
                over50=sum(g > 50000 for g in gaps),
                over100=sum(g > 100000 for g in gaps),
                hit100=sum(g > 100000 for g in max_gaps),
                excess50_avg_ms=sum(max(g - 50000, 0) for g in gaps) / (req * 1000),
                mean_request_max_ms=mean(max_gaps) / 1000,
                client_e2e95=official["e2e95_ms"],
            )
    if diagnostics:
        assert set(owner) == observed


def results(roots, mode):
    for root in roots:
        if mode != "summary":
            yield from analyze(root, mode == "trace")
            continue
        grouped = defaultdict(list)
        for v in analyze(root):
            grouped[v["case"]].append(v)
        for case, items in grouped.items():
            yield dict(
                run=root.name,
                case=case,
                rounds=len(items),
                **{
                    k: median(x[k] for x in items)
                    for k in items[0]
                    if k not in ("run", "case", "round")
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trace", action="store_true")
    group.add_argument("--windows", action="store_true")
    args = parser.parse_args()
    output = None
    for row in results(
        args.runs, "trace" if args.trace else "windows" if args.windows else "summary"
    ):
        if output is None:
            output = csv.DictWriter(sys.stdout, fieldnames=list(row))
            output.writeheader()
        output.writerow(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
        )
