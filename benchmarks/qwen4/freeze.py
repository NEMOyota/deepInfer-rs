"""Freeze 35B routed inputs and an independent FP32 reference for moe_replay.

Use the same llama.cpp evaluation callback for both sides of the microbenchmark.
Recomputing a router or continuing generation with a different prefix can change
the selected experts. Neither is part of the timed operation.
"""

import argparse
import csv
import json
import hashlib
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F

LAYERS = [0, 1, 3, 11, 17, 38]
WIDTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


class Capture:
    def __init__(self, root, step):
        self.rows = {}
        self.data = np.memmap(root / "activations.bin", mode="r", dtype=np.uint8)
        with (root / "activations.tsv").open() as f:
            for row in csv.reader(f, delimiter="\t"):
                if int(row[0]) == step:
                    # Both attention and FFN publish hc_mixed, in that order.
                    self.rows[row[1]] = row

    def get(self, key):
        _, _, kind, *dims, start, size = self.rows[key]
        dtype = {"i32": "<i4", "f32": "<f4"}[kind]
        x = self.data[int(start) : int(start) + int(size)].copy().view(dtype)
        return torch.from_numpy(x.reshape(-1, int(dims[0]))).cuda()

    def inputs(self, i):
        return (
            self.get(f"hc_mixed-{i}"),
            self.get(f"ffn_moe_argsort-{i}")[:, :8],
            self.get(f"ffn_moe_weights_norm-{i}"),
            self.get(f"ffn_moe_out-{i}"),
        )


def unpack(tensor):
    # Unpack four experts at a time to limit host memory use.
    assert tensor.tensor_type == gguf.GGMLQuantizationType.Q6_K
    return torch.cat(
        [
            torch.from_numpy(
                gguf.quants.dequantize(tensor.data[i : i + 4], tensor.tensor_type)
            ).cuda()
            for i in range(0, len(tensor.data), 4)
        ]
    )


def reference(x, ids, prob, gate, up, down):
    rows, top = ids.shape
    out = torch.empty((rows * top, x.shape[1]), device=x.device, dtype=torch.float32)
    for j in range(0, rows * top, 16):
        selected = ids.flatten()[j : j + 16].long()
        h = x.index_select(
            0, torch.arange(j, j + len(selected), device=x.device) // top
        ).unsqueeze(-1)
        mid = F.silu(torch.bmm(gate.index_select(0, selected), h)) * torch.bmm(
            up.index_select(0, selected), h
        )
        out[j : j + len(selected)] = torch.bmm(
            down.index_select(0, selected), mid
        ).squeeze(-1)
    return (prob.unsqueeze(-1) * out.view(rows, top, -1)).sum(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary_gguf", "decode", "prefill", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    args.out.mkdir()
    db = {w.name: w for w in gguf.GGUFReader(str(args.primary_gguf)).tensors}
    decode, prefill = Capture(args.decode, 1), Capture(args.prefill, 0)
    hashes = {}
    for layer in LAYERS:
        d, p = decode.inputs(layer), prefill.inputs(layer)
        assert len(d[0]) == 1 and len(p[0]) == 512
        x, ids, prob, ref = [torch.cat([a, b]) for a, b in zip(d, p)]
        assert ids.min() >= 0 and ids.max() < 256 and torch.isfinite(x).all()
        assert prob.min() >= 0 and (prob.sum(-1) - 1).abs().max() < 1e-5
        gold = reference(
            x,
            ids,
            prob,
            *(
                unpack(db[f"blk.{layer}.ffn_{k}_exps.weight"])
                for k in ("gate", "up", "down")
            ),
        )
        assert torch.isfinite(gold).all()
        for suffix, array in (
            ("input.f16", x.half()),
            ("input.f32", x),
            ("ids.i32", ids),
            ("prob.f32", prob),
            ("fp32.f32", gold),
            ("llama.f32", ref),
        ):
            path = args.out / f"layer-{layer}-{suffix}"
            array.cpu().contiguous().numpy().tofile(path)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"layer {layer} ready", flush=True)
    (args.out / "plan.json").write_text(json.dumps({layer: WIDTHS for layer in LAYERS}))
    (args.out / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
