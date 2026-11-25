"""Build a deterministic tiny checkpoint or evaluate a local Qwen2 checkpoint.
Reference environment: torch CPU, transformers==4.51.3, safetensors.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--tiny", action="store_true")
args = parser.parse_args()
torch.set_num_threads(2)
torch.manual_seed(42)
if args.tiny:
    config = Qwen2Config(vocab_size=96, hidden_size=128, intermediate_size=96,
                         num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=64,
                         rms_norm_eps=1e-6, rope_theta=1000000.,
                         tie_word_embeddings=True, eos_token_id=95)
    model = Qwen2ForCausalLM(config).eval()
    model.save_pretrained(args.directory)
model = Qwen2ForCausalLM.from_pretrained(args.directory, torch_dtype=torch.float32,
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
(args.directory / "oracle.json").write_text(json.dumps(cases, indent=2) + "\n")
