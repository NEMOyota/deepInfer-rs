"""Independent float32 check at the exact prefix before each fork (no KV reuse)."""

import argparse
import json
from pathlib import Path

import torch


def prompt(row, length):
    seed = 0x9E3779B9 ^ row
    result = []
    for _ in range(length):
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        result.append(1 + seed % 30000)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, help="Shared prefix family definitions")
    args = parser.parse_args()
    cases = (
        {c["name"]: c for c in json.loads(args.plan.read_text())} if args.plan else {}
    )
    history = {
        x["case"]: x
        for x in map(json.loads, args.baseline.read_text().splitlines())
        if x["round"] == 1
    }
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    if Path(args.weights).is_file():
        from gguf import GGUFReader
        from gguf_reference import reference

        predict = reference(
            GGUFReader(args.weights), torch.cuda.device_count(), torch.float32
        )
    else:
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(
                args.weights,
                torch_dtype=torch.float32,
                attn_implementation="eager",
                local_files_only=True,
                trust_remote_code=False,
            )
            .to("cuda")
            .eval()
        )

        def predict(ids):
            return model(
                torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1
            ).logits[0, -1]

    n = 0
    with args.output.open("xb") as out, torch.inference_mode():
        for line in args.trace.read_text().splitlines():
            step = json.loads(line)
            x = history[step["case"]]
            for i, j, _, probe in step["samples"]:
                if probe is None:
                    continue
                assert n == probe[0]
                case = cases.get(step["case"], {})
                shared = case.get("shared", 0)
                if any(x.get("reused", [])) and not shared:
                    raise ValueError("--plan required to reconstruct shared prompts")
                pre = prompt(10000 + case["families"][i], shared) if shared else []
                ids = pre + prompt(i, x["prompts"][i] - shared) + x["tokens"][i][:j]
                logits = predict(ids)
                assert len(logits) == probe[1] and logits.isfinite().all()
                print(step["case"], i, j, len(ids), logits.topk(2))
                logits.cpu().numpy().astype("<f4").tofile(out)
                n += 1
    assert n > 0


if __name__ == "__main__":
    main()
