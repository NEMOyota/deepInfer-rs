"""Summarize completed HTTP runs. No synthetic timestamps for coalesced chunks."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def percentile(xs, p):
    return sorted(xs)[math.ceil(p * len(xs)) - 1] / 1000 if xs else None


def window(w, case):
    delta = w["delta"]

    def count(prefix):
        return sum(v for k, v in delta.items() if k.startswith("deepinfer_" + prefix))

    samples = w["samples"]
    n = len(samples)
    assert n == len(case["prompts"]) == count("completed_total")
    assert not w["late"] and not any(
        count(p)
        for p in (
            "failed",
            "expired",
            "aborted",
            "rejected",
            "graph_captures",
            "graph_primes",
        )
    )
    assert all(
        v == 0
        for k, v in w["end"].items()
        if k.startswith(("deepinfer_leases", "deepinfer_streams", "deepinfer_inflight"))
    )
    n_tokens = sum(len(s["tokens"]) for s in samples)
    assert n_tokens == n * case["decode"] == count("output_tokens")
    ttft, tpot, itl, e2e, visible = [], [], [], [], []
    eligible = 0
    for i, s in enumerate(samples):
        assert (
            s["id"] == i
            and s["reason"] == "length"
            and s["usage"]["prompt_tokens"] == case["prompts"][i]
        )
        chunks = s["chunks"]
        assert sum(c for _, c in chunks) == len(s["tokens"]) == case["decode"]
        assert all(0 <= a[0] <= b[0] for a, b in zip(chunks, chunks[1:]))
        ttft.append(chunks[0][0])
        if s["first_text_us"] is not None:
            visible.append(s["first_text_us"])
        if case["decode"] > 1:
            tpot.append((chunks[-1][0] - chunks[0][0]) / (case["decode"] - 1))
        e2e.append(s["e2e_us"])
        if all(c == 1 for _, c in chunks):
            eligible += 1
            itl.extend(b[0] - a[0] for a, b in zip(chunks, chunks[1:]))
    assert (
        count("computed_tokens") + count("cached_tokens_total")
        == sum(case["prompts"]) + n_tokens - n
    )
    t = w["wall_us"] / 1e6
    return dict(
        requests=n,
        tokens=n_tokens,
        tok_s=n_tokens / t,
        ttft50_ms=percentile(ttft, 0.5),
        ttft95_ms=percentile(ttft, 0.95),
        first_text95_ms=percentile(visible, 0.95),
        tpot50_ms=percentile(tpot, 0.5),
        tpot95_ms=percentile(tpot, 0.95),
        itl95_ms=percentile(itl, 0.95),
        itl99_ms=percentile(itl, 0.99),
        itl_requests=eligible,
        itl_samples=len(itl),
        e2e95_ms=percentile(e2e, 0.95),
        wall_ms=t * 1000,
        parent_cpu_cores=w["server_cpu_s"] / t,
        owner_polls=count("owner_polls_total"),
        jobs=count("steps_total"),
        replays=count("graph_replays"),
        eager=count("eager_total"),
        work=count("computed_tokens"),
        hits=count("cached_tokens"),
        deferred=count("prefix_wait_turns"),
    )


def results(runs, windows):
    plan = None
    ref = {}
    for root in runs:
        assert json.loads((root / "exit.json").read_text())["code"] == 0
        cfg = json.loads((root / "settings.json").read_text())
        specs = json.loads((root / "plan.json").read_text())
        if plan is None:
            plan = specs
        assert plan == specs
        groups = {c["name"]: [] for c in specs}
        for row in map(json.loads, (root / "raw.jsonl").read_text().splitlines()):
            if not row["warmup"]:
                groups[row["case"]].append(row)
        for case in specs:
            name = case["name"]
            measured = groups[name]
            assert measured and [w["round"] for w in measured] == list(
                range(1, len(measured) + 1)
            )
            common = dict(
                run=root.name,
                tp=cfg["tp"],
                dp=len(cfg["devices"]) // cfg["tp"],
                notify=cfg.get("notify", True),
                case=name,
            )
            collected = []
            for w in measured:
                r = window(w, case)
                key = (name, w["seed"])
                ids = [x["tokens"] for x in w["samples"]]
                reference = ref.setdefault(key, ids)
                r["different"] = sum(
                    a != b for a, b in zip(reference, ids, strict=True)
                )
                if windows:
                    yield dict(common, round=w["round"], **r)
                collected.append(r)
            if not windows:
                med = {}
                for k in collected[0]:
                    series = [r[k] for r in collected if r[k] is not None]
                    if k in ("different", "requests", "itl_requests", "itl_samples"):
                        med[k] = sum(series)
                    else:
                        med[k] = median(series) if series else None
                yield dict(common, repeats=len(collected), **med)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--windows", action="store_true")
    args = parser.parse_args()
    rows = list(results(args.runs, args.windows))
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    out.writeheader()
    for row in rows:
        out.writerow(
            {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
        )
