"""Compare full vocabulary vectors at identical token histories, including decision margins."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference")
    parser.add_argument("others", nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((args.directory / "cases.json").read_text())
    ids = [(c["name"], i) for c in cases for i in range(len(c["forced"]))]

    def read(name):
        values = np.fromfile(args.directory / f"{name}.f32", dtype="<f4")
        data = values.reshape(len(ids), -1).astype(np.float64)
        if not np.isfinite(data).all() or data.shape[1] < 2:
            raise ValueError(f"bad logit file {name}")
        return data

    def margin(data):
        best = np.partition(data, -2, axis=1)[:, -2:]
        return best[:, 1] - best[:, 0]

    def logprob(data):
        offset = data - data.max(axis=1, keepdims=True)
        return offset - np.log(np.exp(offset).sum(axis=1, keepdims=True))

    ref = read(args.reference)
    ref_lp = logprob(ref)
    ref_id = ref.argmax(axis=1)
    ref_margin = margin(ref)
    rows = []
    for name in args.others:
        data = read(name)
        if data.shape != ref.shape:
            raise ValueError(f"shape mismatch {name}")
        actual = data.argmax(axis=1)
        err = np.abs(data - ref)
        max_abs = err.max(axis=1)
        avg = err.mean(axis=1)
        cosine = np.sum(data * ref, axis=1) / np.linalg.norm(data, axis=1) / np.linalg.norm(ref, axis=1)
        kl = np.sum(np.exp(ref_lp) * (ref_lp - logprob(data)), axis=1)
        next_margin = margin(data)
        agree = actual == ref_id
        print(f"{args.reference} vs {name} equal={np.array_equal(data,ref)} "
              f"top1={agree.sum()}/{len(ids)} max={max_abs.max():.6f} mean={avg.mean():.6f} "
              f"KLmean={kl.mean():.7f} minCos={cosine.min():.7f}")
        for i, (case, step) in enumerate(ids):
            rows.append(dict(reference=args.reference, executor=name, case=case, step=step,
                             top1_ref=ref_id[i], top1_test=actual[i], margin_ref=ref_margin[i],
                             margin_test=next_margin[i], agree=agree[i], max_abs=max_abs[i],
                             mean_abs=avg[i], cosine=cosine[i], kl=kl[i]))
    with args.csv.open("x") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
