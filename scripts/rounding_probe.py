"""Isolated PyTorch probe for the placement of half rounding in Qwen3.

Use the frozen prefixes from device_reference.py. Probe replays are diagnostics
only. They do not time the service or modify a checkpoint.
"""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm


def norm(module, x):
    h = x.float()
    v = h.square().mean(dim=-1, keepdim=True)
    return (h * torch.rsqrt(v + module.variance_epsilon) * module.weight.float()).to(x.dtype)


def activation(x):
    return x / (1 + (-x).exp())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cases = json.loads((args.out / "cases.json").read_text())
    model = AutoModelForCausalLM.from_pretrained(
        args.weights, local_files_only=True, torch_dtype=torch.float16, attn_implementation="eager"
    ).to("cuda").eval()
    assert isinstance(model.model.norm, Qwen3RMSNorm)
    for label, use_norm, use_activation in (("norm", True, False), ("silu", False, True),
                                            ("both", True, True)):
        with ExitStack() as stack, torch.inference_mode():
            if use_norm:
                stack.enter_context(patch.object(Qwen3RMSNorm, "forward", norm))
            if use_activation:
                for layer in model.model.layers:
                    stack.enter_context(patch.object(layer.mlp.act_fn, "forward", activation))
            with (args.out / f"torch-{label}.f32").open("xb") as f:
                for case in cases:
                    ids = case["prompt"].copy()
                    for token in case["forced"]:
                        x = torch.tensor([ids], device="cuda")
                        logits = model(x, use_cache=False, logits_to_keep=1).logits[0, -1]
                        logits.float().cpu().numpy().astype("<f4").tofile(f)
                        ids.append(token)
        print(label, "finished", flush=True)


if __name__ == "__main__":
    main()
