"""Replay the same Qwen4 history with llama.cpp and DeepInfer, in both orders."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
# prompt -> (output steps, llama microbatch, DeepInfer chunk, repetitions incl. warmup)
CASES = {128: (64, 128, 128, 6), 512: (16, 512, 256, 6), 2040: (8, 512, 512, 5)}
ORDER = ("A1", "B1", "B2", "A2")


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(1 << 20):
            h.update(chunk)
        return h.hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def freeze(root):
    plan = json.loads((HERE / "history.json").read_text())
    root.mkdir(parents=True)
    for n, (steps, *_) in CASES.items():
        ids = (HERE / f"p{min(n, 512)}.ids").read_text().split()
        prompt = (ids * 4)[:n]
        hist = plan[str(n)]["history"]
        require(len(prompt) == n and len(hist) == steps - 1, "invalid plan length")
        path = root / f"forced{n}.ids"
        path.write_text(" ".join(prompt) + "\n" + " ".join(map(str, hist)) + "\n")
        require(sha(path) == plan[str(n)]["sha256"], f"plan changed at {n}")


def window(folder, n, arm):
    steps, _, chunk, repeats = CASES[n]
    with (folder / "result.jsonl").open() as f:
        meta, *rows = map(json.loads, f)
    require(meta["prompt"] == n and 0 < meta["init_ms"] < math.inf, folder)
    if arm.startswith("B"):
        require(
            meta["teacher"]
            and meta["graph"]
            and meta["pipeline"]
            and meta["order"] == "Fixed"
            and meta["chunk"] == chunk
            and not meta["device_readout"]
            and meta["gpus"] == 2,
            folder,
        )
    else:
        require(meta["vocab"] == 248320, folder)
    require(len(rows) == (steps + 1) * repeats, folder)
    first, decode, wall, outputs = [], [], [], []
    for i in range(repeats):
        start = i * (steps + 1)
        items = rows[start : start + steps]
        end = rows[start + steps]
        require(end["round"] == i and 0 < end["wall_ms"] < math.inf, folder)
        for j, r in enumerate(items):
            require(
                (r["round"], r["step"]) == (i, j)
                and 0 < r["ms"] < math.inf
                and math.isfinite(r["logit"])
                and 0 <= r["token"] < 248320,
                folder,
            )
        if i == 0:
            continue
        first.append(items[0]["ms"])
        decode.extend(x["ms"] for x in items[1:])
        wall.append(end["wall_ms"])
        outputs.append([r["token"] for r in items])
    median = statistics.median
    row = dict(
        prompt=n,
        steps=steps,
        arm=arm,
        measured_windows=len(wall),
        init_ms=meta["init_ms"],
        first_ms=median(first),
        decode_ms=median(decode),
        decode_tps=1000 / median(decode),
        wall_ms=median(wall),
        total_tps=steps * 1000 / median(wall),
        self_compared=(len(outputs) - 1) * steps,
        self_different=sum(
            a != b for x in outputs[1:] for a, b in zip(x, outputs[0], strict=True)
        ),
    )
    return row, outputs


def summarize(root, prefix=""):
    plan = json.loads((HERE / "history.json").read_text())
    for n in CASES:
        require(sha(root / f"forced{n}.ids") == plan[str(n)]["sha256"], root)
        base = []
        for arm in ORDER:
            row, values = window(root / f"{prefix}{n}-{arm}", n, arm)
            if arm == "A1":
                base = values
            row["compared_vs_A1"] = len(values) * row["steps"]
            row["changed_vs_A1"] = sum(
                x != y
                for a, b in zip(base, values, strict=True)
                for x, y in zip(a, b, strict=True)
            )
            yield row


def run(root, rust, llama, weights):
    require(
        len(weights) == 2 and all(p.is_file() for p in weights),
        "supply two sorted GGUF shards",
    )
    freeze(root)
    contract = {
        "cases": CASES,
        "order": ORDER,
        "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
        "binaries": {str(p): sha(p) for p in (rust, llama)},
        "weights": [[p.name, p.stat().st_size] for p in weights],
    }
    (root / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    with (root / "commands.jsonl").open("x") as f:
        for n, (steps, ub, chunk, repeats) in CASES.items():
            plan = root / f"forced{n}.ids"
            for arm in ORDER:
                dest = root / f"{n}-{arm}"
                cmd = (
                    [llama, weights[0], plan, dest, "bench", repeats, steps, ub]
                    if arm.startswith("A")
                    else [
                        rust,
                        plan,
                        dest,
                        2,
                        "fixed-graph",
                        "bench",
                        repeats,
                        steps,
                        chunk,
                        "--pipeline",
                        *weights,
                    ]
                )
                args = list(map(str, cmd))
                print(json.dumps(args), file=f, flush=True)
                with (root / f"{n}-{arm}.log").open("x") as log:
                    subprocess.run(
                        args, check=True, stdout=log, stderr=subprocess.STDOUT
                    )
                window(dest, n, arm)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--report", action="store_true")
    group.add_argument("--run", action="store_true")
    p.add_argument("root", type=Path)
    p.add_argument(
        "--prefix",
        default="",
        help="existing directory prefix when reading historical logs",
    )
    p.add_argument("--rust", type=Path)
    p.add_argument("--llama", type=Path)
    p.add_argument("--shards", type=Path, nargs=2)
    args = p.parse_args()
    root = args.root.resolve()
    if args.prepare:
        freeze(root)
        return
    if args.run:
        if not (args.rust and args.llama and args.shards) or args.prefix:
            p.error("run requires --rust, --llama and --shards, without a prefix")
        run(
            root,
            args.rust.resolve(),
            args.llama.resolve(),
            sorted(p.resolve() for p in args.shards),
        )
    rows = list(summarize(root, args.prefix))
    writer = csv.DictWriter(sys.stdout, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
