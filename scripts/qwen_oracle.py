"""Build a deterministic tiny checkpoint or evaluate a local Qwen2 or Qwen3 checkpoint.
Reference environment: torch CPU, transformers==4.51.3, safetensors.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen3Config

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--tiny", action="store_true")
parser.add_argument("--tiny3", action="store_true", help="Generate a small sharded Qwen3 GQA test case")
parser.add_argument("--output", type=Path, help="Output path for read-only checkpoint directories")
parser.add_argument("--threads", type=int, default=2)
args = parser.parse_args()
if args.tiny and args.tiny3:
    parser.error("pick one fixture")
torch.set_num_threads(args.threads)
torch.manual_seed(42)
if args.tiny:
    config = Qwen2Config(vocab_size=96, hidden_size=128, intermediate_size=96,
                         num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=64,
                         rms_norm_eps=1e-6, rope_theta=1000000.,
                         tie_word_embeddings=True, eos_token_id=95)
if args.tiny3:
    # Project 48 input coordinates into 2 x 128 Q coordinates. This catches a
    # common loader bug where head size is inferred from the residual width.
    config = Qwen3Config(vocab_size=96, hidden_size=48, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=2, head_dim=128,
                         num_key_value_heads=1, max_position_embeddings=64,
                         rms_norm_eps=1e-6, rope_theta=5000000., attention_bias=False,
                         tie_word_embeddings=True, eos_token_id=95)
if args.tiny or args.tiny3:
    model = AutoModelForCausalLM.from_config(config).eval()
    model.save_pretrained(args.directory, max_shard_size="170KB" if args.tiny3 else "5GB")
model = AutoModelForCausalLM.from_pretrained(args.directory, torch_dtype=torch.float32,
                                         local_files_only=True,
                                         attn_implementation="eager").eval()
cases = []
with torch.inference_mode():
    for prompt in ([1, 7, 11, 19, 17, 2], [1, 7, 11, 19, 5]):
        tokens, steps = list(prompt), []
        for _ in range(3):
            logits = model(torch.tensor([tokens]), use_cache=False).logits[0, -1]
            token = int(logits.argmax())
            # Full vocabulary for the fixture, bounded probes for the public checkpoint.
            indices = sorted(set(range(min(96, len(logits)))) | {token})
            steps.append(dict(token=token, indices=indices, logits=logits[indices].tolist()))
            tokens.append(token)
        cases.append(dict(prompt=prompt, steps=steps))
(args.output or args.directory / "oracle.json").write_text(json.dumps(cases, indent=2) + "\n")
