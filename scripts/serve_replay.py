"""Convert traced, drained HTTP rounds to forced single-replica diagnostics.

Only for the deterministic independent prompts from serve_load.py. Order and
token counts come from submit events. Page addresses and timing are not copied.
Optionally move one co-runner's entire schedule by N job indices, joining
existing rows in the same order and appending any necessary final steps.
"""

from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path

from serve_tails import parse


def stream(root, name, target):
    setting = json.loads((root / "settings.json").read_text())
    assert not setting.get("prefix_pages")
    spec = next(
        s for s in json.loads((root / "plan.json").read_text()) if s["name"] == name
    )
    assert not spec.get("shared") and 0 <= target < len(spec["prompts"])
    if "token_ids" in spec:
        raise ValueError("trace replay currently regenerates synthetic prompts only")
    owner, _, emitted = parse(root / "steps.csv")
    orders = defaultdict(dict)
    with (root / "steps.csv").open() as src:
        for r in csv.DictReader(src):
            if r["event"] == "submit":
                jobs = orders[int(r["replica"])]
                jobs.setdefault(int(r["job"]), []).append(
                    (int(r["request"]), int(r["tokens_or_elapsed_us"]))
                )
    for text in (root / "raw.jsonl").read_text().splitlines():
        w = json.loads(text)
        if w["case"] != name:
            continue
        samples = w["samples"]
        assert [s["id"] for s in samples] == list(range(len(spec["prompts"])))
        ids = [int(s["request_id"].split("-")[-1]) for s in samples]
        slots = {i: k for k, i in enumerate(ids)}
        rank = owner[ids[target]]
        counts = defaultdict(int)
        rows = []
        for items in orders[rank].values():
            if items[0][0] in slots:
                rows.append([])
                for i, n in items:
                    slot = slots[i]
                    rows[-1].append((slot, n))
                    counts[slot] += n
        for i in ids:
            idx = slots[i]
            assert len(emitted[i]) == len(samples[idx]["tokens"]) == spec["decode"]
            assert samples[idx]["usage"]["prompt_tokens"] == spec["prompts"][idx]
            if owner[i] == rank:
                assert counts[idx] == spec["prompts"][idx] + spec["decode"] - 1
        yield (
            dict(
                case=f"{root.name}.{name}.r{w['round']}",
                round=1,
                pages=setting["pages"],
                decode=spec["decode"],
                prompts=spec["prompts"],
                tokens=[s["tokens"] for s in samples],
                dispatch=rows,
                jobs=len(rows),
            ),
            setting,
            rank,
        )


def move(jobs, slot, delta):
    first = next((i for i, j in enumerate(jobs) if any(s == slot for s, _ in j)), None)
    if first is None or first + delta < 0:
        return
    moved = [[(s, n) for s, n in j if s != slot] for j in jobs]
    for i, j in enumerate(jobs):
        for s, n in j:
            if s == slot:
                while i + delta >= len(moved):
                    moved.append([])
                moved[i + delta].append((s, n))
    return [j for j in moved if j]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--case", required=True)
    p.add_argument("--slot", required=True, type=int)
    p.add_argument("--probe", required=True, type=int, nargs="+")
    p.add_argument(
        "--shift",
        action="append",
        default=[],
        help="slot:delta for extra counterfactual runs",
    )
    args = p.parse_args()
    args.dest.mkdir()
    probes = []
    with (args.dest / "raw.jsonl").open("x") as f:
        for root in args.runs:
            for w, settings, rank in stream(root, args.case, args.slot):
                variants = [w]
                for rule in args.shift:
                    peer, amount = map(int, rule.split(":"))
                    assert peer != args.slot and amount
                    rows = move(w["dispatch"], peer, amount)
                    if rows:
                        variants.append(
                            dict(
                                w,
                                case=f"{w['case']}.s{peer}{amount:+}",
                                dispatch=rows,
                                jobs=len(rows),
                            )
                        )
                for v in variants:
                    assert all(0 <= k < v["decode"] for k in args.probe)
                    assert all(s["name"] != v["case"] for s in probes)
                    probes.append(
                        dict(
                            name=v["case"],
                            pages=v["pages"],
                            prompts=v["prompts"],
                            decode=v["decode"],
                            source_replica=rank,
                            budget=settings.get("budget", 1024),
                            chunk=settings.get("chunk", 512),
                            probes=[[args.slot, k] for k in sorted(set(args.probe))],
                        )
                    )
                    f.write(json.dumps(v) + "\n")
    if not probes:
        raise ValueError("no matching trace")
    (args.dest / "probes.json").write_text(json.dumps(probes, indent=2) + "\n")


if __name__ == "__main__":
    main()
