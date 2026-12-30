"""Freeze forks from matching free-running windows. Run device_alignment on the resulting file."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from device_results import load,compare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("sessions",type=Path,nargs="+")
    opts=parser.parse_args()
    opts.out.mkdir(exist_ok=False)
    root=opts.sessions[0]
    plan=json.loads((root/"plan.json").read_text())
    baseline=load(root/"raw.jsonl")
    assert set(baseline)=={case["name"] for case in plan}
    probes=defaultdict(set)
    with (opts.out/"forks.csv").open("w") as mismatches, (opts.out/"stability.csv").open("w") as repeats:
        fork=csv.writer(mismatches)
        fork.writerow(["control","variant","case","repeat","request","offset","left","right"])
        summary=csv.writer(repeats)
        summary.writerow(["session","case","repeat","sequences","vs_self_first","vs_baseline"])
        for directory in opts.sessions:
            assert plan==json.loads((directory/"plan.json").read_text())
            data=load(directory/"raw.jsonl")
            assert data.keys()==baseline.keys()
            for name,rounds in data.items():
                assert rounds.keys()==baseline[name].keys()
                for index,test in rounds.items():
                    if index<=0:
                        continue
                    ref=baseline[name][index]
                    n=compare(ref,test)
                    summary.writerow([directory.name,name,index,len(test["tokens"]),compare(rounds[1],test),n])
                    for i,(a,b) in enumerate(zip(ref["tokens"],test["tokens"],strict=True)):
                        if a==b:
                            continue
                        j=next(j for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y)
                        fork.writerow([root.name,directory.name,name,index,i,j,a[j],b[j]])
                        probes[name].add((i,j))
    for c in plan:
        points=probes[c["name"]]
        if points:
            # Also measure a different, unaffected row under the same reduction shape.
            points.update(((row+1)%len(c["prompts"]),j) for row,j in list(points))
        c["probes"]=sorted(points)
    (opts.out/"probes.json").write_text(json.dumps(plan,indent=2)+"\n")


if __name__=="__main__":
    main()
