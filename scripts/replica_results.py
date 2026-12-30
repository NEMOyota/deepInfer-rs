"""Audit replica windows and report actual work per replica and matched output differences."""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from device_results import timing


def measured(path):
    by_mode = defaultdict(dict)
    for line in path.read_text().splitlines():
        x = json.loads(line)
        if x["preload"]:
            assert x["warmup"]
            continue
        assert x["warmup"] == (x["round"] <= 0)
        if x["warmup"]:
            continue
        assert not x["late"]
        key = (x["case"],x["round"])
        assert key not in by_mode[x["backend"]]
        by_mode[x["backend"]][key] = x
    assert by_mode
    return by_mode


def validate(x):
    n = len(x["prompts"])
    assert len(x["at_us"]) == len(x["tokens"]) == len(x["routes"]) == len(x["reused"]) == n
    work = [0]*len(x["replicas"])
    for length,route,hit in zip(x["prompts"],x["routes"],x["reused"],strict=True):
        assert 0<=hit<length and hit%16==0
        work[route[0]] += length-hit+x["decode"]-1
    assert work == [r["work"] for r in x["replicas"]]
    assert sum(work)==x["work"] and sum(r["jobs"] for r in x["replicas"])==x["jobs"]
    for r in x["replicas"]:
        assert r["captures"]==r["primed"]==0
        assert r["eager"]+r["launches"]==r["jobs"]
    waits=x.get("prefix_waits")
    diagnostics={} if waits is None else dict(deferred=sum(n>0 for n in waits),wait_turns=sum(waits),max_wait=max(waits))
    return dict(**timing(x),computed=x["work"],reused=sum(x["reused"]),busiest=max(work),**diagnostics,
                max_share=max(work)/sum(work), hit_requests=sum(r>0 for r in x["reused"]),
                launches=sum(r["launches"] for r in x["replicas"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sessions",nargs="+",type=Path)
    cli.add_argument("--windows",action="store_true")
    args=cli.parse_args()
    baseline=None
    output=[]
    for d in args.sessions:
        assert (d/"plan.json").read_bytes()==(args.sessions[0]/"plan.json").read_bytes()
        for label,obs in measured(d/"raw.jsonl").items():
            if baseline is None:
                baseline=obs
            assert obs.keys()==baseline.keys()
            per_case=defaultdict(list)
            for key,x in obs.items():
                b=baseline[key]
                assert b["prompts"]==x["prompts"] and b["decode"]==x["decode"]
                delta=sum(u!=v for u,v in zip(b["tokens"],x["tokens"],strict=True))
                repeats=sum(u!=v for u,v in zip(obs[x["case"],1]["tokens"],x["tokens"],strict=True))
                metrics=validate(x)
                total=dict(requests=len(x["tokens"]),different=delta,self_different=repeats)
                per_case[x["case"]].append((metrics,total))
                if args.windows:
                    output.append(dict(session=d.name,variant=label,case=x["case"],repeat=x["round"],**metrics,**total))
            if not args.windows:
                for name, rows in per_case.items():
                    medians={k:round(statistics.median(m[k] for m,_ in rows),4) for k in rows[0][0]}
                    totals={k:sum(t[k] for _,t in rows) for k in rows[0][1]}
                    output.append(dict(session=d.name,variant=label,case=name,repeats=len(rows),**medians,**totals))
    out=csv.DictWriter(sys.stdout,fieldnames=output[0].keys(),lineterminator="\n")
    out.writeheader()
    out.writerows(output)


if __name__=="__main__":
    main()
