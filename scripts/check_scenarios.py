"""Replay CPU-only device simulations and compare reports against independent expectations."""
import csv
import json
import subprocess
import tempfile
from pathlib import Path


def run(root, scenario, mode, *options):
    dest = root / f"{scenario}-{mode}"
    args = ["cargo", "run", "--quiet", "-p", "infer-cli", "--", scenario,
            "--execution", mode, "--simulate", "--out", str(dest), *options]
    subprocess.run(args, stdout=subprocess.DEVNULL, check=True)
    report = json.loads((dest / "summary.json").read_text())
    with (dest / "operations.tsv").open() as stream:
        ops = list(csv.DictReader(stream, delimiter="\t"))
    dispatched = [r["op"] for r in ops if r["event"] == "dispatched"]
    completed = [r["op"] for r in ops if r["event"] == "completed"]
    assert len(set(dispatched)) == len(dispatched)
    assert sorted(dispatched) == sorted(completed)
    assert report["final_used_pages"] == report["final_leases"] == 0
    assert report["events_dropped"] == report["device"]["trace_dropped"] == 0
    assert report["budget"]["peak_work_tokens"] <= report["budget"]["work_tokens_per_batch"]
    assert report["device"]["staging_peak_bytes"] <= 2 << 20
    assert report["unit"] == "logical ticks"
    return report


def oracle(prompt_len, count):
    history = list(range(17, 17 + prompt_len))
    for _ in range(count):
        digest = 0
        for value in history:
            digest = ((((digest << 5) | (digest >> 27)) + value) * 17) & 0xffffffff
        history.append(digest)
    return history[prompt_len:]


def check():
    workloads = {
        "mixed": [(13, 5), (2, 4), (7, 2), (1, 0)],
        "overload": [(9, 3), (7, 2), (1, 0), (40, 0), (4, 2)],
        "prefix": [(8, 3), (8, 3)],
        "faults": [(1, 0), (1, 1), (1, 0), (1, 1), (1, 0), (1, 0), (1, 0)],
    }
    reasons = {"overload": ["Length", "Length", "Rejected", "Rejected", "Length"],
               "faults": ["Rejected", "Length", "Failed", "Length", "Cancelled", "Timeout", "Closed"]}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for mode in ("cpu", "gpu", "hybrid"):
            for scenario, shape in workloads.items():
                report = run(root, scenario, mode)
                rows = report["requests"]
                assert len(rows) == len(shape)
                for row, (length, count), reason in zip(
                        rows, shape, reasons.get(scenario, ["Length"] * len(shape)), strict=True):
                    assert row["status"].split("(")[0] == reason
                    assert row["output"] == oracle(length, count)
                    assert (row["ttft"] is None) == (count == 0)
                if scenario == "prefix":
                    assert [r["reused_tokens"] for r in rows] == [0, 4]
                if scenario == "mixed":
                    device = report["device"]
                    assert (device["cpu_tasks"] > 0) == (mode != "gpu")
                    assert (device["gpu_tasks"] > 0) == (mode != "cpu")
                    if mode == "hybrid":
                        assert min(device[k] for k in (
                            "activation_d2h_bytes", "result_h2d_bytes", "prefetched")) > 0
        off = run(root, "mixed", "hybrid", "--prefetch-depth", "0")
        assert off["device"]["prefetched"] == 0
        assert [r["output"] for r in off["requests"]] == [oracle(*shape) for shape in workloads["mixed"]]
    print("Verified 12 scenario/mode combinations and the prefetch ablation.")


if __name__ == "__main__":
    check()
