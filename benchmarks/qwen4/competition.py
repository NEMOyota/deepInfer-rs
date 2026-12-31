"""Admit a long request only after every incumbent has streamed three IDs."""

from threading import Event, Barrier
from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import hashlib
import json
from streaming import issue, pct, summary

CASES = {
    "1+1": (1, [1536]),
    "7+1": (7, [1536]),
    "4+4": (4, [512, 768, 1024, 1536]),
    "3+1": (3, [1536]),
}


def observed(rows, active):
    a, b = rows[:active], rows[active:]
    left = min(r["start_ns"] for r in b)
    right = max(r["start_ns"] + r["events"][0][0] for r in b)
    overlap = []
    waits = []
    for r in a:
        times = [r["start_ns"] + dt for dt, n in r["events"]]
        if len(times) != len(r["ids"]):
            continue
        if not (times[2] < left < times[-1]):
            raise RuntimeError("long request missed active generation")
        d = [
            (hi - lo) * 1e-6
            for lo, hi in zip(times, times[1:])
            if lo < right and hi > left
        ]
        overlap.extend(d)
        waits.append(max(d))
    metrics = summary(rows)
    long = summary(b)
    return dict(
        **metrics,
        long50=long["ttft50"],
        long95=long["ttft95"],
        long_ms=(right - left) / 1e6,
        active_samples=len(overlap),
        active_complete=len(waits),
        active50=pct(overlap, 50),
        active95=pct(overlap, 95),
        active99=pct(overlap, 99),
        active_max=pct(waits, 100),
        affected50=sum(x > 50 for x in waits),
        gaps50=sum(x > 50 for x in overlap),
        gaps100=sum(x > 100 for x in overlap),
    )


def workload(output, port, model, source, rounds=3, cases=None, metrics=None):
    frozen = json.loads(Path(__file__).with_name("history.json").read_text())
    plan = source.read_bytes()
    if hashlib.sha256(plan).hexdigest() != frozen["2040"]["sha256"]:
        raise ValueError("different history")
    ids = list(map(int, plan.splitlines()[0].split()))
    labels = cases or list(CASES)
    if rounds < 1:
        raise ValueError("no trials")
    with (output / "pressure.jsonl").open("x") as f:
        for epoch in range(rounds + 1):
            for name in (
                ["warm"] if epoch == 0 else labels if epoch % 2 else reversed(labels)
            ):
                num, sizes = (4, [512] * 4) if epoch == 0 else CASES[name]
                active = 128 if epoch else 48
                initial = Barrier(num)
                second = Barrier(len(sizes))
                ready = [Event() for _ in range(num)]

                def request(i):
                    k = (i * 137) % len(ids)
                    p = 64 if i < num else sizes[i - num]
                    tokens = (ids[k:] + ids[:k])[:p]
                    if i < num:
                        initial.wait(timeout=30)
                        return issue(port, model, i, tokens, active, ready[i])
                    else:
                        for e in ready:
                            if not e.wait(30):
                                raise RuntimeError("decoder not active")
                        second.wait(timeout=30)
                        return issue(port, model, i, tokens, 32)

                with ThreadPoolExecutor(num + len(sizes)) as pool:
                    rows = list(pool.map(request, range(num + len(sizes))))
                stats = observed(rows, num)
                print(
                    epoch,
                    name,
                    "long",
                    round(stats["long50"], 2),
                    "gap95",
                    stats["active95"],
                    "gaps50",
                    stats["gaps50"],
                    "speed",
                    stats["tok_s"],
                    flush=True,
                )
                counters = metrics() if metrics else {}
                f.write(
                    json.dumps(
                        dict(
                            epoch=epoch,
                            case=name,
                            active=num,
                            **stats,
                            requests=rows,
                            counters=counters,
                        )
                    )
                    + "\n"
                )
                f.flush()
                if any(
                    counters.get(k)
                    for k in [
                        "expired_total",
                        "aborted_total",
                        "failed_total",
                        "inflight",
                        "leases",
                    ]
                ):
                    raise RuntimeError(counters)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model", default="q4")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--cases", choices=list(CASES), nargs="+")
    a = p.parse_args()
    a.folder.mkdir(parents=True)
    workload(a.folder, a.port, a.model, a.ids, a.rounds, a.cases)
