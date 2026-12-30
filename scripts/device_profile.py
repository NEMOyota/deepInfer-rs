"""Summarize final steady decode from Nsight Systems SQLite exports.

Each trace is an isolated homogeneous burst with a fixed output length. The
tail of consecutive full-width D2H copies defines the decode intervals.
Skip the first full-width receipt, which may contain the tail of prefill. Gaps measure all inactivity between adjacent D2H ends,
including host preparation. CPU durations are never added to device time.
"""
import argparse
import collections
import csv
import re
import sqlite3
from pathlib import Path


def union(events, start, end):
    busy = 0
    pos = start
    for left, right in sorted(events):
        right = min(right, end)
        busy += max(0, right - max(pos, left))
        pos = max(pos, right)
    return busy


def summarize(path, tokens, details, timeline, device, sample_bytes, prefill=False):
    name = path.stem
    n = int(re.search(r"-b(\d+)$", name)[1])
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    pids = list(con.execute("SELECT distinct globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId=?", (device,)))
    if len(pids) != 1:
        raise ValueError(f"need one worker process on GPU {device}, got {pids}")
    pid = pids[0][0]
    name += f"/gpu{device}"
    fences = []
    for end, size in con.execute(
        "SELECT end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 AND deviceId=? "
        "ORDER BY end DESC LIMIT ?", (device,tokens)
    ):
        if size != n * sample_bytes:
            break
        fences.append(end)
    if len(fences) < 2:
        raise ValueError(f"{path}: no consecutive full-width greedy copies")
    if prefill:
        # Only a single sequence has unambiguous boundaries here. The previous
        # burst ends with a one-row greedy readout. Use the next host upload
        # through the first greedy receipt, including all prefill chunks.
        if n != 1 or len(fences) != tokens:
            raise ValueError("prefill analysis needs a complete final C1 burst")
        b = fences[-1]
        prior = con.execute(
            "SELECT end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2 "
            "AND deviceId=? AND end < ? ORDER BY end DESC LIMIT 1",(device,b)
        ).fetchone()
        if prior is None or prior[1]!=sample_bytes:
            raise ValueError("missing end of the preceding C1 burst")
        a = con.execute(
            "SELECT min(start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 "
            "AND deviceId=? AND start>=? AND end<?",(device,prior[0],b)
        ).fetchone()[0]
        if a is None:
            raise ValueError("no input upload between bursts")
        steps=1
    else:
        a, b = fences[-1], fences[0]
        steps = len(fences) - 1
    unit = steps * 1000
    groups = {}
    for typ, label in [("KERNEL", "shortName"), ("RUNTIME", "nameId")]:
        # Nsight globalTid encodes its PID in the upper 40 bits.
        selector = "(globalTid & ~16777215)=?" if typ=="RUNTIME" else "deviceId=?"
        records = con.execute(
            f"SELECT start,end,s.value FROM CUPTI_ACTIVITY_KIND_{typ} k "
            f"JOIN StringIds s ON k.{label}=s.id WHERE {selector} AND end>? AND start<? ORDER BY start",
            (pid if typ=="RUNTIME" else device,a,b),
        ).fetchall()
        groups[typ] = [(max(l, a), min(r, b)) for l, r, _ in records]
        stats = collections.defaultdict(list)
        for left, right, event in records:
            stats[event].append(min(right,b) - max(left,a))
            timeline.append(dict(trace=name, track=typ, event=event,
                                 start_us=(max(left,a)-a)/1000, end_us=(min(right,b)-a)/1000))
        for event, times in stats.items():
            details.append(dict(trace=name, track=typ, name=event, count_step=len(times)/steps,
                                us_step=round(sum(times)/unit, 3)))
    h2d = d2h = 0
    for kind in ["MEMCPY","MEMSET"]:
        groups[kind] = []
        for left, right, op, size in con.execute(
            f"SELECT start,end,{'copyKind' if kind == 'MEMCPY' else '0'},bytes "
            f"FROM CUPTI_ACTIVITY_KIND_{kind} WHERE deviceId=? AND end>? AND start<? ORDER BY start", (device,a,b)
        ):
            groups[kind].append((left,right))
            timeline.append(dict(trace=name, track=kind, event=str(op),
                                 start_us=(max(left,a)-a)/1000, end_us=(min(right,b)-a)/1000))
            h2d += size if op == 1 else 0
            d2h += size if op == 2 else 0
    if d2h != steps * sample_bytes * n:
        raise ValueError(f"{path}: extra D2H activity in decode")
    dev = union(groups["KERNEL"]+groups["MEMCPY"]+groups["MEMSET"], a, b)
    kernels = union(groups["KERNEL"],a,b)
    collectives = [(int(row["start_us"]*1000),int(row["end_us"]*1000))
                   for row in timeline if row["trace"]==name and row["track"]=="KERNEL"
                   and "nccl" in row["event"].lower()]
    con.close()
    anchors = {"input_upload_ns":a, "first_receipt_ns":b} if prefill else {"first_receipt_ns":a, "last_receipt_ns":b}
    return dict(trace=name,steps=steps,**anchors,
                collective_calls=len(collectives)/steps,collective_us=round(union(collectives,0,b-a)/unit,3),
                wall_us=round((b-a)/unit,3),
                kernel_union_us=round(kernels/unit,3),device_gap_us=round((b-a-dev)/unit,3),
                calls_step=len(groups["RUNTIME"])/steps,kernels_step=len(groups["KERNEL"])/steps,
                h2d_bytes_step=h2d/steps,d2h_bytes_step=d2h/steps)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bytes", type=int, choices=(4,8), default=4, help="bytes per sampled row")
    parser.add_argument("--prefill", action="store_true", help="last C1 input upload through first token receipt")
    parser.add_argument("--timeline", action="store_true")
    parser.add_argument("traces", nargs="+", type=Path)
    args=parser.parse_args()
    if args.tokens < 2:
        parser.error("need at least 2 tokens")
    args.out.mkdir(parents=True,exist_ok=True)
    details, timeline = [], []
    rows = []
    for p in args.traces:
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        devices = [d for (d,) in con.execute("SELECT DISTINCT deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY deviceId")]
        con.close()
        if not devices:
            raise ValueError(f"{p}: missing kernels")
        rows.extend(summarize(p,args.tokens,details,timeline,d,args.bytes,args.prefill) for d in devices)
    tables={("prefill" if args.prefill else "decode"):rows, "events":details}
    if args.timeline:
        tables["timeline"] = timeline
    for name, table in tables.items():
        with (args.out / (name+".csv")).open("x") as f:
            out = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(table)


if __name__ == "__main__":
    main()
