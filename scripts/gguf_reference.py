"""Independent dense Qwen3 oracle for a text GGUF. Use gguf 0.17.1, PyTorch and tokenizers.
Dequantize with llama.cpp's Python package, never via Candle. Split whole layers
across devices for FP32 and recompute each prefix with no KV cache or fused attention.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.nn import functional as F


def tokenizer(reader):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    def data(name):
        return reader.fields[f"tokenizer.ggml.{name}"].contents()

    assert data("pre") == "qwen2"
    vocab = data("tokens")
    tok = Tokenizer(
        models.BPE(
            {t: i for i, t in enumerate(vocab)},
            [tuple(p.split(" ")) for p in data("merges")],
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                ),
                "isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(
        [vocab[i] for i, t in enumerate(data("token_type")) if t == 3]
    )
    assert tok.encode("<|im_end|>").ids == [data("eos_token_id")]
    return tok


def histories(tok):
    rng = random.Random(1283)
    cases = [
        dict(
            name=f"pages-{n}",
            prompt=[rng.randrange(1, 30000) for _ in range(n)],
            forced=[],
        )
        for n in (15, 16, 17, 128, 513)
    ]
    for i, q in enumerate(
        (
            "用一个词回答，中国的首都是哪里？",
            "What is 17 + 25? Respond only with the number.",
            "Finish this sentence with a city: The capital of France is",
        )
    ):
        text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        cases.append(dict(name=f"chat-{i}", prompt=tok.encode(text).ids, forced=[]))
    return cases


def reference(reader, count, dtype):
    def read(s):
        return reader.fields["qwen3." + s].contents()

    d = read("attention.key_length")
    q_heads = read("attention.head_count")
    kv_heads = read("attention.head_count_kv")
    eps = read("attention.layer_norm_rms_epsilon")
    theta = read("rope.freq_base")
    layers = read("block_count")
    table = {t.name: t for t in reader.tensors}

    def load(name, device):
        t = table[name + ".weight"]
        w = torch.empty(
            tuple(int(x) for x in reversed(t.shape)), device=device, dtype=dtype
        )
        for offset in range(0, w.size(0), 4096):
            data = gguf.quants.dequantize(t.data[offset : offset + 4096], t.tensor_type)
            w[offset : offset + 4096].copy_(
                torch.from_numpy(data.copy() if not data.flags.writeable else data)
            )
        return w

    devices = [f"cuda:{i}" for i in range(count)] if count else ["cpu"]
    embed = load("token_embd", devices[0])
    weights = []
    for i in range(layers):
        dev = devices[i * len(devices) // layers]
        layer = {
            n: load(f"blk.{i}.{n}", dev)
            for n in (
                "attn_norm",
                "attn_q",
                "attn_q_norm",
                "attn_k",
                "attn_k_norm",
                "attn_v",
                "attn_output",
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            )
        }
        weights.append((dev, layer))
    norm = load("output_norm", devices[-1])
    head = (
        load("output", devices[-1])
        if "output.weight" in table
        else embed.to(devices[-1])
    )

    def rms(x, w):
        return F.rms_norm(x, (x.shape[-1],), w, eps)

    def predict(ids):
        n = len(ids)
        x = embed[torch.tensor(ids, device=embed.device)]
        prev = None
        for dev, w in weights:
            if dev != prev:
                x = x.to(dev)
                ang = torch.outer(
                    torch.arange(n, device=dev),
                    theta ** (-torch.arange(0, d, 2, device=dev) / d),
                ).repeat(1, 2)
                cos, sin = ang.cos().to(dtype), ang.sin().to(dtype)
                mask = torch.ones(n, n, device=dev, dtype=torch.bool).triu(1)
                prev = dev
            z = rms(x, w["attn_norm"])

            def qk(part, h):
                a = F.linear(z, w["attn_" + part]).reshape(n, h, d).transpose(0, 1)
                a = rms(a, w[f"attn_{part}_norm"])
                left, right = a.chunk(2, dim=-1)
                return a * cos + torch.cat([-right, left], dim=-1) * sin

            q = qk("q", q_heads)
            k = qk("k", kv_heads).repeat_interleave(q_heads // kv_heads, dim=0)
            v = (
                F.linear(z, w["attn_v"])
                .reshape(n, kv_heads, d)
                .transpose(0, 1)
                .repeat_interleave(q_heads // kv_heads, dim=0)
            )
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
            probs = torch.softmax(
                scores.masked_fill(mask, float("-inf")), dim=-1, dtype=torch.float32
            ).to(dtype)
            x = x + F.linear(
                (probs @ v).transpose(0, 1).reshape(n, -1), w["attn_output"]
            )
            z = rms(x, w["ffn_norm"])
            x = x + F.linear(
                F.silu(F.linear(z, w["ffn_gate"])) * F.linear(z, w["ffn_up"]),
                w["ffn_down"],
            )
        return F.linear(rms(x[-1], norm).float(), head.float())

    return predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("directory", type=Path)
    p.add_argument("--devices", type=int, default=2)
    p.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    p.add_argument(
        "--tokenizer-only",
        action="store_true",
        help="Export a Qwen2 BPE tokenizer.json without loading model weights onto the GPU",
    )
    args = p.parse_args()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    reader = gguf.GGUFReader(args.weights)
    assert reader.fields["general.architecture"].contents() == "qwen3"
    tok = tokenizer(reader)
    root = args.directory
    root.mkdir(exist_ok=True, parents=True)
    if args.tokenizer_only:
        with (root / "tokenizer.json").open("x") as f:
            f.write(tok.to_str(pretty=True))
        return
    name = f"torch-{args.dtype}"
    plan = root / "cases.json"
    freeze = args.dtype == "float32"
    if freeze and plan.exists():
        sys.exit("Use a fresh output directory")
    cases = histories(tok) if freeze else json.loads(plan.read_text())
    print("cases", [(c["name"], len(c["prompt"])) for c in cases], flush=True)
    predict = reference(reader, args.devices, getattr(torch, args.dtype))
    with (root / f"{name}.f32").open("xb") as f:
        for c in cases:
            ids = c["prompt"].copy()
            greedy = []
            for i in range(6):
                row = predict(ids)
                if not row.isfinite().all():
                    raise ArithmeticError((c["name"], i))
                greedy.append(row.argmax().item())
                if freeze:
                    c["forced"].append(greedy[-1])
                ids.append(c["forced"][i])
                np.asarray(row.cpu().numpy(), dtype="<f4").tofile(f)
            print(
                c["name"],
                greedy,
                repr(tok.decode(greedy, skip_special_tokens=False)),
                flush=True,
            )
    if freeze:
        plan.write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
