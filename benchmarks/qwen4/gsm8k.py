"""Paired exact answer scoring. No skips, best-of picks or retry logic."""

from pathlib import Path
import subprocess
import argparse
from full import sha, require
import re
import json
import csv
import math
from decimal import Decimal
from statistics import median
from collections import Counter


def contract():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def verify(root, plan):
    for name, field in (
        ("chat.jsonl", "chat"),
        ("answers.jsonl", "answers"),
        ("turns.ids", "ids"),
    ):
        require(sha(root / name) == plan[field + "_sha256"], f"changed {field}")


def prepare(src, out, tokenizer, shards):
    import duckdb

    plan = contract()
    require(
        sha(src) == plan["data_sha256"],
        "GSM8K Parquet checksum does not match the pinned test split",
    )
    with duckdb.connect(config={"threads": 1}) as db:
        docs = db.read_parquet(str(src)).fetchall()
    require(len(docs) == plan["n"], "GSM8K question count")
    out.mkdir(parents=True)
    with (
        (out / "chat.jsonl").open("x") as turns,
        (out / "answers.jsonl").open("x") as answers,
    ):
        for i, (question, answer) in enumerate(docs):
            print(json.dumps(plan["prefix"] + question, ensure_ascii=False), file=turns)
            gold = Decimal(answer.rsplit("#### ", 1)[1].strip().replace(",", ""))
            print(json.dumps(dict(id=i, y=str(gold))), file=answers)
    with (out / "chat.jsonl").open() as inp:
        raw = subprocess.check_output(
            [tokenizer.resolve(), *sorted(shards)], stdin=inp, text=True
        )
    with (out / "turns.ids").open("x") as ids, (out / "chat.jsonl").open() as texts:
        for text, row in zip(
            map(json.loads, texts), map(json.loads, raw.splitlines()), strict=True
        ):
            require(
                row["roundtrip"] == text
                and len(row["turn"]) + plan["limit"] - 1 <= plan["context"],
                "invalid turn",
            )
            print(*row["turn"], file=ids)
    verify(out, plan)


number = r"[-+]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"


def extract(text):
    lines = text.strip().splitlines()
    match = re.fullmatch(r"####\s*(" + number + r")", lines[-1]) if lines else None
    alternative = re.findall(number, text)
    return (
        match[1].replace(",", "") if match else None,
        alternative[-1].replace(",", "") if alternative else None,
    )


def score(x, y):
    return int(bool(x) and Decimal(x) == Decimal(y))


def evaluate(seed, a, b, outdir):
    outdir.mkdir()
    rows = []

    def load(p):
        with p.open() as f:
            return list(map(json.loads, f))

    ref = load(a)
    rust = load(b)
    key = load(seed / "answers.jsonl")
    plan = contract()
    verify(seed, plan)
    counts = [
        len(line.split()) for line in (seed / "turns.ids").read_text().splitlines()
    ]
    n = plan["n"]
    require(len(ref) == len(rust) == len(key) == len(counts) == n, "incomplete results")
    for i, (x, y) in enumerate(zip(ref, rust, strict=True)):
        require(x.get("row") == y.get("row") == key[i]["id"] == i, f"row order at {i}")
        require(
            x.get("prompt_tokens") == y.get("prompt_tokens") == counts[i],
            f"bad prompt at {i}",
        )
        row = dict(row=i, prompt=x["prompt_tokens"], gold=key[i]["y"])
        u, v = x["ids"], y["ids"]
        delta = next(
            (j for j, (a1, b1) in enumerate(zip(u, v)) if a1 != b1), min(len(u), len(v))
        )
        same = u == v and x["stop"] == y["stop"]
        row["ids_equal"] = int(same)
        row["first_delta"] = None if same else delta
        for h, obj in zip(["cpp", "rust"], [x, y]):
            text = (
                bytes.fromhex(obj["hex"]).decode(errors="replace")
                if "hex" in obj
                else obj["text"]
            )
            answer, last = extract(text)
            ok = obj["reason"] == "stop"
            row[h + "_n"] = len(obj["ids"])
            row[h + "_finish"] = obj["reason"]
            row[h + "_stop"] = obj["stop"]
            row[h + "_parsed"] = int(bool(answer))
            row[h + "_y"] = answer
            row[h + "_exact"] = score(answer, key[i]["y"]) * ok
            row[h + "_last"] = score(last, key[i]["y"]) * ok
            row[h + "_at_delta"] = (
                None
                if same
                else (obj["ids"][delta] if delta < len(obj["ids"]) else obj["stop"])
            )
            count = len(obj["ids"])
            require(
                all(0 <= tok < 248044 for tok in obj["ids"]),
                f"unexpected output IDs at {h} {i}",
            )
            if obj["reason"] == "length":
                require(
                    count == plan["limit"] and obj["stop"] == -1,
                    f"bad length at {h} {i}",
                )
            else:
                require(
                    obj["reason"] in ("stop", "control") and count < plan["limit"],
                    f"bad finish at {h} {i}",
                )
                require(ok == (obj["stop"] in (248044, 248046)), f"bad EOS at {h} {i}")
        row["only_rust"] = int(row["rust_exact"] > row["cpp_exact"])
        row["only_cpp"] = int(row["rust_exact"] < row["cpp_exact"])
        if same:
            require(
                bytes.fromhex(x["hex"]).decode(errors="replace") == y["text"],
                f"byte decoder mismatch at {i}",
            )
        rows.append(row)
    with (outdir / "answers.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = {"n": n}
    for name in ("cpp", "rust"):
        report[name] = dict(
            finish=dict(Counter(r[name + "_finish"] for r in rows)),
            generated=sum(r[name + "_n"] for r in rows),
            p50_tokens=median(r[name + "_n"] for r in rows),
            **{
                k: sum(r[name + "_" + k] for r in rows)
                for k in ("parsed", "exact", "last")
            },
        )
    for k in ("ids_equal", "only_cpp", "only_rust"):
        report[k] = sum(r[k] for r in rows)
    nr = report["only_rust"]
    nc = report["only_cpp"]
    report["both_correct"] = report["rust"]["exact"] - nr
    report["both_wrong"] = n - nr - nc - report["both_correct"]
    # Exact paired test over discordant items, descriptive only.
    discord = nr + nc
    report["delta_pp"] = (nr - nc) * 100 / n
    report["paired_p"] = min(
        1, 2 * sum(math.comb(discord, i) for i in range(min(nr, nc) + 1)) / 2**discord
    )
    print(json.dumps(report))
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in ("parquet", "out", "tokenizer"):
        prep.add_argument(name, type=Path)
    prep.add_argument("shards", nargs=2, type=Path)
    scoring = sub.add_parser("score")
    for name in ("plan", "reference", "rust", "out"):
        scoring.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.parquet, args.out, args.tokenizer, args.shards)
    else:
        evaluate(args.plan, args.reference, args.rust, args.out)


if __name__ == "__main__":
    main()
