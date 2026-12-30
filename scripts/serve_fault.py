"""Kill one owned TP worker in a disposable loopback TP2 x DP2 run on Linux."""

import asyncio
import json
import os
from pathlib import Path
import signal
import time
from serve_probe import cli, complete, drain, prompt, run, stats


def rank_fds(pid):
    # Only accept the four direct children of the server launched by this
    # test. Hold pidfds while checking parentage, binary identity and order.
    root = Path(f"/proc/{pid}")
    assert root.joinpath("status").read_text().split("PPid:")[1].split()[0] == str(
        os.getpid()
    )
    tasks = list(root.glob("task/*/children"))
    ids = [int(k) for task in tasks for k in task.read_text().split()]
    assert len(set(ids)) == len(ids) == 4
    children = []
    for p in ids:
        fd = os.pidfd_open(p)
        child = Path(f"/proc/{p}")
        if not child.joinpath("exe").samefile(os.environ["INFER_WORKER"]):
            raise RuntimeError("unexpected executable in test group")
        if (
            int(child.joinpath("status").read_text().split("PPid:")[1].split()[0])
            != pid
        ):
            raise RuntimeError("worker does not belong to this server")
        children.append((p, fd))
    return children


def values(d, key):
    return [v for k, v in d.items() if k.startswith("deepinfer_" + key + "{")]


async def test(client, cfg, args):
    if cfg["tp"] != 2 or len(cfg["devices"]) != 4 or not cfg.get("prime_graphs"):
        raise ValueError("requires prewarmed TP2 x DP2")
    children = rank_fds(args.pid)
    epoch = time.perf_counter_ns()

    def us():
        return (time.perf_counter_ns() - epoch) // 1000

    def payload(i, n):
        return dict(
            prompt=prompt(i, 128),
            ignore_eos=True,
            model=cfg["model"],
            max_tokens=n,
            return_token_ids=True,
        )

    live = [[], []]

    async def stream(i):
        times = live[i]
        ids = []
        events = []
        async with client.post(
            "/v1/completions", json=dict(payload(i, 160), stream=True)
        ) as res:
            res.raise_for_status()
            async for line in res.content:
                if not line.strip():
                    continue
                assert line.startswith(b"data: ")
                data = line[6:].strip()
                if data == b"[DONE]":
                    return dict(
                        index=i, times=times, tokens=ids, terminal=events, end_us=us()
                    )
                body = json.loads(data)
                if "error" in body:
                    events.append(body["error"])
                    continue
                row = body["choices"][0]
                if row["token_ids"]:
                    ids.extend(row["token_ids"])
                    times.append(us())
                if row["finish_reason"]:
                    events.append(row["finish_reason"])
        raise ValueError("missing end marker")

    pending = [asyncio.create_task(stream(i)) for i in range(2)]
    async with asyncio.timeout(15):
        while min(map(len, live)) < 16:
            await asyncio.sleep(0.002)
        while True:
            before = await stats(client)
            if (
                values(before, "inflight") == [1, 1]
                and min(values(before, "leases")) > 0
            ):
                break
            await asyncio.sleep(0.002)
    pid, fd = children[1]
    sent = us()
    signal.pidfd_send_signal(fd, signal.SIGKILL)
    for _, f in children:
        os.close(f)
    quarantine = []
    async with asyncio.timeout(15):
        while True:
            status = await stats(client)
            quarantine.append(
                dict(
                    time_us=us(),
                    healthy=values(status, "healthy"),
                    leases=values(status, "leases"),
                )
            )
            if sum(values(status, "healthy")) == 1:
                break
            await asyncio.sleep(0.005)
    answers = await asyncio.gather(*pending)
    after = await drain(client)
    following = await complete(client, payload(2, 32))
    final = await drain(client)
    gone = [p for p, _ in children if not Path(f"/proc/{p}").exists()]
    good = [r for r in answers if r["terminal"] == ["length"]]
    bad = [r for r in answers if r["terminal"] != ["length"]]
    output = dict(
        children=[p for p, _ in children],
        victim=pid,
        sent_us=sent,
        before=before,
        quarantine=quarantine,
        answers=answers,
        after=after,
        following=following,
        final=final,
        gone=gone,
    )
    (args.out / "fault.json").write_text(json.dumps(output, ensure_ascii=False))
    assert len(good) == len(bad) == 1 and len(good[0]["tokens"]) == 160
    assert len(bad[0]["terminal"]) == 1 and bad[0]["terminal"][0]["code"] == 503
    assert len(gone) == 2 and pid in gone
    assert (
        final["deepinfer_failed_total"] == 1 and final["deepinfer_completed_total"] == 2
    )
    assert all(v == cfg["pages"] for v in values(final, "free_pages"))
    timestamps = good[0]["times"]
    gaps = [(b - a) / 1000 for a, b in zip(timestamps, timestamps[1:])]
    print(
        "first unhealthy ms",
        (quarantine[-1]["time_us"] - sent) / 1000,
        "failed response ms",
        (bad[0]["end_us"] - sent) / 1000,
        "sibling max gap ms",
        max(gaps),
        "successor",
        len(following["tokens"]),
        "reaped",
        len(gone),
    )


if __name__ == "__main__":
    asyncio.run(run(cli(__doc__).parse_args(), test))
