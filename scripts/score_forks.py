"""Compare matched teacher histories, including exact decode row and page geometry."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def trace(path):
    steps = [json.loads(line) for line in path.read_text().splitlines()]
    geometry = [(s["case"], s["job"], s["geometry"]) for s in steps]
    points, predictions = [], {}
    for step in steps:
        for row, (i, offset, token, p) in enumerate(step["samples"]):
            key = (step["case"], i, offset)
            assert key not in predictions
            predictions[key] = token
            if p is None:
                continue
            assert p[0] == len(points)
            points.append((*key, p[1], row, len(step["geometry"]), step["job"]))
    return geometry, points, predictions


def read(directory, mode, points):
    n = points[0][3]
    assert all(p[3] == n for p in points)
    arr = np.fromfile(directory / f"{mode}.f32", dtype="<f4").reshape(len(points), n)
    assert np.isfinite(arr).all()
    return arr


def ranking(x):
    top = x.argsort(kind="stable")[-2:]
    return float(x[top[1]] - x[top[0]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("modes", nargs="+")
    parser.add_argument("--reference")
    args = parser.parse_args()
    root = args.folder
    geometry, points, a_sample = trace(root / f"{args.modes[0]}.jsonl")
    ref = read(root, args.reference or args.modes[0], points)
    with (root / f"margins-vs-{args.reference or args.modes[0]}.csv").open("w") as file:
        out = csv.writer(file)
        out.writerow(["mode","case","request","offset","ordinal","width","job","ref_token","token",
                      "ref_top2_margin","top2_margin","logit_gap_ref_minus_chosen","max_abs","cosine","KL"])
        for mode in args.modes:
            current, other, predictions = trace(root / f"{mode}.jsonl")
            assert geometry == current and other == points and predictions.keys() == a_sample.keys()
            logits = read(root, mode, points)
            print(mode, len(predictions), "decisions", sum(v != a_sample[k] for k, v in predictions.items()),
                  "differ from first arm on forced trajectory")
            for k,(case,i,j,_,row,width,job) in enumerate(points):
                a,b = ref[k].astype(float), logits[k].astype(float)
                at,bt = int(a.argmax()),predictions[case,i,j]
                assert b[bt] == b.max()
                ca,cb = a-a.max(), b-b.max()
                lp=ca-np.log(np.exp(ca).sum())
                lq=cb-np.log(np.exp(cb).sum())
                out.writerow([mode,case,i,j,row,width,job,at,bt,ranking(a),ranking(b),a[at]-a[bt],
                              np.abs(a-b).max(),np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),
                              np.sum(np.exp(lp)*(lp-lq))])


if __name__ == "__main__":
    main()
