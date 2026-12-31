"""Closed-loop HTTP on frozen rotating token IDs. Python standard library only."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pathlib import Path
from time import monotonic_ns
import argparse
import hashlib
import http.client
import json
import math

# Label -> concurrency, requests, lengths (cycled), output tokens.
CASES = {
    "serial": (1, 4, [128], 128),
    "pair": (2, 8, [128], 128),
    "four": (4, 8, [128], 128),
    "eight": (8, 16, [128], 128),
    "prefill": (8, 8, [512], 32),
    "mixed": (8, 8, [64, 128, 256, 512, 128, 64, 192, 1536], 128),
}


def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    v = (len(xs) - 1) * p / 100
    a, b = math.floor(v), math.ceil(v)
    return round(s[a] + (v - a) * (s[b] - s[a]), 4)


def issue(port, model, rid, ids, n, ready=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        body = json.dumps(
            dict(
                model=model,
                prompt=ids,
                max_tokens=n,
                temperature=0,
                stream=True,
                return_token_ids=True,
                stream_options={"include_usage": True},
                ignore_eos=True,
            )
        ).encode()
        events = []
        tokens = []
        reason = None
        done = 0
        usage = None
        start = monotonic_ns()
        c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise ValueError((r.status, r.read()))
        for line in r:
            t = monotonic_ns()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done += 1
                continue
            if done:
                raise ValueError("event after DONE")
            v = json.loads(data)
            if "error" in v:
                raise ValueError(v)
            if v.get("usage") is not None:
                usage = v["usage"]
            if not v["choices"]:
                continue
            a = v["choices"][0]
            if reason is not None:
                raise ValueError("event after finish")
            reason = a["finish_reason"]
            out = a["token_ids"]
            if out:
                events.append([t - start, len(out)])
            tokens.extend(out)
            if ready is not None and len(tokens) >= 3:
                ready.set()
                ready = None
        end = monotonic_ns()
        if (
            done != 1
            or reason != "length"
            or len(tokens) != n
            or usage["prompt_tokens"] != len(ids)
            or usage["completion_tokens"] != n
            or usage["prompt_tokens_details"]["cached_tokens"]
        ):
            raise ValueError((done, reason, len(tokens), n, usage))
        return dict(
            rid=rid,
            prompt=len(ids),
            ids=tokens,
            events=events,
            usage=usage,
            start_ns=start,
            end_ns=end,
        )
    finally:
        c.close()


def summary(rows):
    ms = (max(r["end_ns"] for r in rows) - min(r["start_ns"] for r in rows)) * 1e-6
    out = sum(len(r["ids"]) for r in rows)
    first = []
    tpot = []
    itl = []
    lat = []
    coverage = 0
    for r in rows:
        ev = r["events"]
        first.append(ev[0][0] * 1e-6)
        if len(r["ids"]) > 1:
            tpot.append((ev[-1][0] - ev[0][0]) * 1e-6 / (len(r["ids"]) - 1))
        lat.append((r["end_ns"] - r["start_ns"]) * 1e-6)
        if len(ev) == len(r["ids"]):
            coverage += 1
            itl.extend((b[0] - a[0]) * 1e-6 for a, b in zip(ev, ev[1:]))
    return dict(
        n=len(rows),
        output=out,
        wall_ms=round(ms, 3),
        tok_s=round(out * 1000 / ms, 4),
        itl_reqs=coverage,
        itls=len(itl),
        **{
            key + str(q): pct(v, q)
            for key, v in zip(["ttft", "tpot", "itl", "e2e"], [first, tpot, itl, lat])
            for q in [50, 95, 99]
        },
        gt50=sum(x > 50 for x in itl),
        gt100=sum(x > 100 for x in itl),
    )


def collect(d, port, model, source, rounds=2, labels=None, metrics=None):
    plan = Path(source).read_bytes()
    prompt = list(map(int, plan.splitlines()[0].split()))
    frozen = json.loads(Path(__file__).with_name("history.json").read_text())
    if (
        hashlib.sha256(plan).hexdigest() != frozen["2040"]["sha256"]
        or len(prompt) != 2040
    ):
        raise ValueError("provide forced2040.ids from full.py --prepare")
    cases = {k: CASES[k] for k in (labels or CASES.keys())}
    if not cases or rounds < 1:
        raise ValueError("empty benchmark")
    (d / "perf-plan.json").write_text(
        json.dumps(
            dict(
                cases=cases,
                rounds=rounds,
                model=model,
                sha=hashlib.sha256(plan).hexdigest(),
            )
        )
    )
    if metrics:
        metrics("begin")
    seen = {}
    step = 0
    with (d / "windows.jsonl").open("x") as data:

        def run(label, case, turn, warm=False):
            c, n, p, w = case
            bar = Barrier(c)

            def chain(i):
                bar.wait(timeout=10)
                local = []
                for j in range(i, n, c):
                    k = (137 * j) % len(prompt)
                    ids = (prompt[k:] + prompt[:k])[: p[j % len(p)]]
                    local.append(issue(port, model, j, ids, w))
                return local

            with ThreadPoolExecutor(c) as ex:
                rows = sorted(
                    (r for block in ex.map(chain, range(c)) for r in block),
                    key=lambda r: r["rid"],
                )
            m = summary(rows)
            detail = dict(label=label, c=c, turn=turn, warm=warm, **m)
            print(label, turn, m["tok_s"], m["ttft50"], m["itl95"], m["itl_reqs"])
            if metrics:
                now = metrics(f"sample-{step}")
                detail["counters"] = now
            data.write(json.dumps({**detail, "requests": rows}) + "\n")
            data.flush()
            if not warm:
                for r in rows:
                    prev = seen.setdefault((label, r["rid"]), r["ids"])
                    if prev != r["ids"]:
                        print("output changed", label, r["rid"], turn)
            if metrics and any(
                now[k]
                for k in [
                    "expired_total",
                    "aborted_total",
                    "failed_total",
                    "inflight",
                    "leases",
                ]
            ):
                raise ValueError(("unexpected server metrics", now))

        run("warm", (8, 8, [128, 512, 64, 256, 128, 192, 64, 1536], 16), 0, True)
        step += 1
        for t in range(1, rounds + 1):
            for label in list(cases) if t % 2 else reversed(cases):
                run(label, cases[label], t)
                step += 1
    if metrics:
        metrics("last")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument("--model", default="q4")
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--cases", nargs="+", choices=list(CASES))
    a = cli.parse_args()
    a.out.mkdir(parents=True)
    collect(a.out, a.port, a.model, a.source, a.rounds, a.cases)
