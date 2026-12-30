"""Create a held-out Chinese/English synthetic service mix from a local tokenizer.

Each prompt has an independently checkable answer. Keep fixed-length windows for
latency tests separate from ordinary generation with EOS for answer checks.
"""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from tokenizers import Tokenizer


def question(i, count, rng):
    cn = i % 2 == 0
    if count == 0:
        a, b = rng.randint(4, 30), rng.randint(5, 19)
        text = (
            f"计算 {a} + {b} 的和，只返回整数。"
            if cn
            else f"What is {a} + {b}? Return just the integer."
        )
        return text, str(a + b)
    cities = [
        "Paris",
        "Lima",
        "Oslo",
        "Tokyo",
        "Cairo",
        "Delhi",
        "Seoul",
        "Miami",
        "Dakar",
        "Boston",
        "Madrid",
    ]
    values = [f"{rng.choice(cities)}-{rng.randrange(100, 1000)}" for _ in range(count)]
    target = rng.randrange(count)

    def key(j):
        return f"R{i:03}-{j:03}"

    table = "\n".join(f"{key(j)} | {v}" for j, v in enumerate(values))
    ask = (
        f"在上表中查找 {key(target)}，只返回第二列原文，不要解释。"
        if cn
        else f"Look up {key(target)} in the table above. Copy just its second column, with no commentary."
    )
    return table + "\n\n" + ask, values[target]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--no-think", action="store_true")
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rng = Random(19860513)
    # Fixed arrivals and lengths selected before comparing scheduling variants.
    batches = [
        (
            "lookup",
            [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                120,
                67,
                103,
                90,
                0,
                6,
                0,
                11,
                0,
                16,
                0,
                10,
                50,
                68,
                71,
                80,
            ],
            [
                0,
                0,
                0,
                0,
                43,
                58,
                75,
                92,
                225,
                227,
                242,
                259,
                336,
                377,
                383,
                431,
                454,
                497,
                510,
                562,
                632,
                661,
                692,
                720,
            ],
            64,
        ),
        (
            "jitter",
            [
                0,
                4,
                0,
                29,
                61,
                30,
                86,
                3,
                0,
                0,
                26,
                7,
                31,
                8,
                0,
                9,
                92,
                30,
                71,
                13,
                0,
                115,
                36,
                0,
                8,
                31,
                17,
                0,
                8,
                31,
                24,
                0,
            ],
            [
                0,
                24,
                28,
                34,
                57,
                62,
                95,
                103,
                113,
                128,
                193,
                235,
                303,
                306,
                328,
                360,
                368,
                452,
                458,
                476,
                488,
                533,
                538,
                608,
                631,
                729,
                792,
                800,
                823,
                896,
                929,
                990,
            ],
            48,
        ),
        (
            "queue",
            [48, 0, 7, 32, 76, 0, 0, 11, 48, 92, 11, 0, 3, 66, 81, 0] * 2,
            None,
            48,
        ),
    ]
    plan = []
    for name, sizes, offsets, decode in batches:
        items = [question(i, n, rng) for i, n in enumerate(sizes)]
        seqs = []
        for text, _ in items:
            x = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
            if args.no_think:
                x += "<think>\n\n</think>\n\n"
            seqs.append(tokenizer.encode(x, add_special_tokens=False).ids)
        case = dict(
            name=name,
            prompts=list(map(len, seqs)),
            token_ids=seqs,
            decode=decode,
            answers=[a for _, a in items],
        )
        if offsets is not None:
            case["offsets_ms"] = offsets
        else:
            case["concurrency"] = 12
        plan.append(case)
        print(
            name,
            len(seqs),
            min(case["prompts"]),
            max(case["prompts"]),
            sum(case["prompts"]),
        )
    with args.dest.open("x") as f:
        f.write(json.dumps(plan) + "\n")
    print(hashlib.sha256(args.dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
