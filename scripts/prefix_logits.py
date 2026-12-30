"""Compare first-token logits by request ID across cold prefix reuse schedules."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def logits(path: Path, name: str):
    steps = list(map(json.loads, (path / f"{name}.jsonl").read_text().splitlines()))
    first = next(s for s in steps if s["samples"])
    n = first["samples"][0][3][1]
    mat = np.fromfile(path / f"{name}.f32", dtype="<f4").reshape(-1, n)
    assert np.isfinite(mat).all()
    result = {}
    for step in steps:
        for i, offset, token, probe in step["samples"]:
            if not probe:
                continue
            assert offset == 0 and i not in result
            row = mat[probe[0]]
            assert row[token] == row.max()
            result[i] = (token, row, probe[0], sum(r[2] for r in step["geometry"]))
    assert len(result) == len(mat)
    return result


def prepare(path, runs, case):
    path.mkdir(parents=True)
    for label, run in (
        ("a", runs[0]),
        ("b", runs[1]),
        ("fragment", runs[1]),
        ("prompt", runs[1]),
    ):
        spec = next(
            c for c in json.loads((run / "plan.json").read_text()) if c["name"] == case
        )
        assert spec["shared"] > 0 and not spec.get("seed_order")
        windows = [
            x
            for x in map(json.loads, (run / "raw.jsonl").read_text().splitlines())
            if x["case"] == case
        ]
        (mode,) = {x["backend"] for x in windows}
        assert "-dp1-" in mode
        wait, _, savings = mode.split("-wait")[-1].partition("x")
        spec.update(
            probes=[[i, 0] for i in range(len(spec["prompts"]))],
            prefix_wait_steps=int(wait),
            prefix_min_saved=int(savings or 0),
        )
        if label in ("fragment", "prompt"):
            spec["private_prefix"] = label
        (path / f"{label}.json").write_text(json.dumps([spec]))
        (path / f"{label}.raw.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in windows)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prepare", nargs=2, metavar=("BASE", "SHARING"), type=Path)
    parser.add_argument("--case", default="short-match")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.directory, args.prepare, args.case)
        return
    path = args.directory
    data = {name: logits(path, name) for name in ("a", "b", "fragment", "prompt")}
    n = len(data["a"])
    reference = np.fromfile(path / "torch.f32", dtype="<f4").reshape(n, -1)
    assert np.isfinite(reference).all()
    raw = {}
    for name, rows in data.items():
        w = next(
            w
            for w in map(
                json.loads, (path / f"{name}.raw.jsonl").read_text().splitlines()
            )
            if w["round"] == 1
        )
        assert set(rows) == set(range(n)) and len(w["tokens"]) == n
        raw[name] = w
    assert raw["a"]["prompts"] == raw["b"]["prompts"]
    with open(path / "prefill-forks.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "id",
                "ref",
                "ref_margin",
                "a",
                "b",
                "fragment",
                "prompt",
                "a_top2_margin",
                "b_top2_margin",
                "max_abs_b_minus_a",
                "max_abs_b_minus_fragment",
                "max_abs_b_minus_prompt",
                "max_abs_ref_minus_a",
                "max_abs_ref_minus_b",
                "ref_gap_a",
                "ref_gap_b",
                "rows_a",
                "rows_b",
            ]
        )
        for i in range(n):
            (ta, a, k, wa), (tb, b, _, wb), (tf, fg, _, wf), (tp, p, _, wp) = [
                x[i] for x in data.values()
            ]
            assert wa > 0 and wb == wp == wf
            assert ta == raw["a"]["tokens"][i][0] and tb == raw["b"]["tokens"][i][0]
            r = reference[k]

            def gap(x):
                top = np.partition(x, -2)[-2:]
                return top[1] - top[0]

            out.writerow(
                [
                    i,
                    r.argmax(),
                    gap(r),
                    ta,
                    tb,
                    tf,
                    tp,
                    gap(a),
                    gap(b),
                    abs(b - a).max(),
                    abs(b - fg).max(),
                    abs(b - p).max(),
                    abs(r - a).max(),
                    abs(r - b).max(),
                    r.max() - r[ta],
                    r.max() - r[tb],
                    wa,
                    wb,
                ]
            )


if __name__ == "__main__":
    main()
