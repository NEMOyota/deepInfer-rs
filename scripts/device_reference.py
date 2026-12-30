"""Freeze teacher histories and full-vocabulary logits, independent of the Rust runtime.

Run float32 once to define targets, then use the identical prefixes for float16.
Full-context recomputation with eager attention. No network or remote model code.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("dtype", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = args.out / "cases.json"
    freeze = args.dtype == "float32"
    if freeze:
        if plan.exists():
            raise ValueError("output plan already exists")
        rng = random.Random(1283)
        cases = [
            dict(name="prefix-a", prompt=[1, 7, 11, 19, 17, 2], forced=[]),
            dict(name="prefix-b", prompt=[1, 7, 11, 19, 5], forced=[]),
            *[dict(name=f"pages-{n}", prompt=[rng.randrange(1, 30000) for _ in range(n)],
                   forced=[]) for n in (15, 16, 17, 128, 513)],
        ]
    else:
        cases = json.loads(plan.read_text())
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        args.weights, torch_dtype=getattr(torch, args.dtype), attn_implementation="eager",
        local_files_only=True, trust_remote_code=False,
    ).to(args.device).eval()
    with (args.out / f"torch-{args.dtype}.f32").open("xb") as file, torch.inference_mode():
        for case in cases:
            ids = case["prompt"].copy()
            for i in range(6):
                x = torch.tensor([ids], device=args.device)
                logits = model(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                if not logits.isfinite().all():
                    raise ArithmeticError(f"nonfinite {case['name']} {i}")
                if freeze:
                    case["forced"].append(logits.argmax().item())
                ids.append(case["forced"][i])
                logits.cpu().numpy().astype("<f4").tofile(file)
            print(case["name"], ids[-6:])
    if freeze:
        plan.write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main()
