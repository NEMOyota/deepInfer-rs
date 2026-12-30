"""Pair HTTP, device or replica benchmarks by exact case, repeat, seed and request slot.

Pass pairs of run directories in A B order. Each directory contains plan.json
and raw.jsonl. The two arms must have run the same generator and checkpoint.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def read(root, plan):
    out = {}
    captures = None
    for line in (root / "raw.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "replay_total" in row:
            if row["free_pages"] != row["pages"]:
                raise ValueError(f"page leak in {root}")
            after = tuple(row["replay_total"][key] for key in ("primed", "captures"))
            late = after != captures
            captures = after
        else:
            late = row["late"]
        if row["warmup"] or row.get("preload"):
            continue
        if late:
            raise ValueError(f"late graph capture in {root}")
        case = row["case"]
        spec = plan[case]
        if "samples" in row:
            if [s["id"] for s in row["samples"]] != list(range(len(spec["prompts"]))):
                raise ValueError("bad slot order")
            tokens = [s["tokens"] for s in row["samples"]]
            prompts = [s["usage"]["prompt_tokens"] for s in row["samples"]]
        else:
            tokens = row["tokens"]
            prompts = row["prompts"]
        if (
            prompts != spec["prompts"]
            or len(tokens) != len(prompts)
            or any(len(t) != spec["decode"] for t in tokens)
        ):
            raise ValueError("truncated output or different prompt lengths")
        for i, seq in enumerate(tokens):
            key = (case, row["round"], row.get("seed"), i)
            if key in out:
                raise ValueError("duplicate row")
            out[key] = seq
    if {k[0] for k in out} != set(plan):
        raise ValueError("missing cases")
    return out


def paired(a, b, forks, eos=None):
    p = json.loads((a / "plan.json").read_text())
    if p != json.loads((b / "plan.json").read_text()):
        raise ValueError(f"different plans in {a} and {b}")
    plan = {s["name"]: s for s in p}
    left = read(a, plan)
    right = read(b, plan)
    if left.keys() != right.keys():
        raise ValueError("different case, round, seed or slot")
    counts = Counter()
    diffs = Counter()
    after = Counter()
    for key, x in left.items():
        case, run, seed, i = key
        y = right[key]
        counts[case] += 1
        if x != y:
            diffs[case] += 1
            t = next(t for t, (u, v) in enumerate(zip(x, y, strict=True)) if u != v)
            # The entire history before t matches, including any shared EOS.
            # A mismatch AT the first EOS is still a visible difference.
            past = eos is not None and eos in x[:t]
            after[case] += past
            if forks:
                yield [a.name, b.name, case, run, seed, i, t, x[t], y[t]] + (
                    [past] if eos is not None else []
                )
    if not forks:
        for case, n in counts.items():
            yield [a.name, b.name, case, n, diffs[case]] + (
                [after[case]] if eos is not None else []
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--forks",
        action="store_true",
        help="Emit only first mismatches (zero-based slots and token offsets)",
    )
    parser.add_argument(
        "--eos",
        type=int,
        help="Count first differences after a common EOS for fixed-length runs. No rows are dropped.",
    )
    args = parser.parse_args()
    if len(args.runs) % 2:
        parser.error("expected pairs of runs")
    writer = csv.writer(sys.stdout)
    writer.writerow(
        ["a", "b", "case"]
        + (
            ["round", "seed", "slot", "offset", "a_id", "b_id"]
            if args.forks
            else ["requests", "different"]
        )
        + (["after_shared_eos"] if args.eos is not None else [])
    )
    for a, b in zip(args.runs[::2], args.runs[1::2], strict=True):
        writer.writerows(paired(a, b, args.forks, args.eos))
