"""Loopback-only Rust server acceptance on real GPUs. Python 3.11+, aiohttp."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import re
import time

import aiohttp


def prompt(row, n):
    s = 0x9E3779B9 ^ row
    out = []
    for _ in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        out.append(1 + s % 30000)
    return out


async def stats(client):
    async with client.get("/metrics") as r:
        text = await r.text()
        r.raise_for_status()
    return {k: int(v) for k, v in (line.split() for line in text.splitlines())}


async def drain(client):
    async with asyncio.timeout(10):
        while True:
            m = await stats(client)
            if m["deepinfer_streams"] == 0 and all(
                v == 0
                for k, v in m.items()
                if k.startswith(("deepinfer_inflight{", "deepinfer_leases{"))
            ):
                return m
            await asyncio.sleep(0.01)


async def complete(client, body, chat=False, stream=True):
    path = "/v1/chat/completions" if chat else "/v1/completions"
    req = dict(body, stream=stream, temperature=0, return_token_ids=True)
    if stream:
        req["stream_options"] = {"include_usage": True}
    start = time.perf_counter_ns()
    chunks = []
    first_text = None
    text = []
    tokens = []
    reason = usage = request_id = None
    async with client.post(path, json=req) as r:
        if r.status != 200:
            raise RuntimeError((r.status, await r.text()))
        if stream:
            assert r.content_type == "text/event-stream"
            done = False
            async for line in r.content:
                us = (time.perf_counter_ns() - start) // 1000
                if not line.strip():
                    continue
                assert line.startswith(b"data: ") and not done, line
                data = line.removeprefix(b"data: ").strip()
                if data == b"[DONE]":
                    done = True
                    continue
                row = json.loads(data)
                assert "error" not in row
                if request_id is None:
                    request_id = row["id"]
                assert row["id"] == request_id, row
                if row.get("usage"):
                    assert usage is None and not row["choices"]
                    usage = row["usage"]
                    continue
                part = row["choices"][0]
                assert reason is None
                reason = part.get("finish_reason")
                ids = part["token_ids"]
                tokens.extend(ids)
                if ids:
                    chunks.append([us, len(ids)])
                text.append(part["delta"]["content"] if chat else part["text"])
                if text[-1] and first_text is None:
                    first_text = us
            assert done
        else:
            doc = await r.json()
            usage = doc["usage"]
            request_id = doc["id"]
            choice = doc["choices"][0]
            text.append(choice["message"]["content"] if chat else choice["text"])
            tokens = choice["token_ids"]
            reason = choice["finish_reason"]
    end = (time.perf_counter_ns() - start) // 1000
    assert reason in ("stop", "length") and usage
    assert usage["completion_tokens"] == len(tokens) + (reason == "stop")
    if body.get("ignore_eos"):
        assert reason == "length" and len(tokens) == body["max_tokens"]
    return dict(
        request_id=request_id,
        text="".join(text),
        first_text_us=first_text,
        tokens=tokens,
        usage=usage,
        reason=reason,
        chunks=chunks,
        e2e_us=end,
    )


async def check(client, cfg, args):
    model = cfg["model"]
    async with client.get("/v1/models") as r:
        assert (await r.json())["data"][0]["id"] == model
    good = dict(model=model, max_tokens=64, ignore_eos=True, prompt=prompt(0, 128))
    normal = await complete(client, good, stream=False)
    streamed = await complete(client, good)
    assert normal["tokens"] == streamed["tokens"] and normal["text"] == streamed["text"]
    if args.raw:
        control = next(
            w
            for w in map(json.loads, args.raw.read_text().splitlines())
            if w["case"] == "short" and w["round"] == 1
        )
        assert control["prompts"] == [128] and control["tokens"] == [normal["tokens"]]
    chat = []
    if cfg.get("template", "completion") != "completion":
        for question in (
            "用一个词回答，中国的首都是哪里？",
            "What is 17 + 25? Respond only with the number.",
        ):
            body = dict(
                model=model,
                max_tokens=32,
                messages=[{"role": "user", "content": question}],
            )
            a = await complete(client, body, chat=True, stream=False)
            b = await complete(client, body, chat=True)
            assert a["text"] == b["text"] and a["tokens"] == b["tokens"]
            assert "\ufffd" not in a["text"]
            chat.append(dict(query=question, nonstream=a, stream=b))
    before = await drain(client)
    async with client.post(
        "/v1/completions", json=dict(good, stream=True, max_tokens=1024)
    ) as r:
        r.raise_for_status()
        first = await r.content.readline()
        assert first.startswith(b"data: ")
        r.close()
    survivors = await asyncio.gather(
        *(
            complete(client, dict(good, prompt=prompt(i, 128), max_tokens=11))
            for i in range(8)
        )
    )
    after = await drain(client)
    assert after["deepinfer_aborted_total"] == before["deepinfer_aborted_total"] + 1
    assert after["deepinfer_completed_total"] == before["deepinfer_completed_total"] + 8
    if not cfg.get("prefix_pages"):
        assert all(
            v == cfg["pages"]
            for k, v in after.items()
            if k.startswith("deepinfer_free_pages{")
        )
    assert (
        after["deepinfer_failed_total"] == 0 and after["deepinfer_expired_total"] == 0
    )
    result = dict(
        nonstream=normal,
        stream=streamed,
        chat=chat,
        direct_checked=bool(args.raw),
        before=before,
        after=after,
        survivors=survivors,
    )
    (args.out / "check.json").write_text(json.dumps(result, ensure_ascii=False))
    print(
        "matched C1. Direct reference checked",
        bool(args.raw),
        "chat responses",
        [x["stream"]["text"] for x in chat],
        "aborts",
        after["deepinfer_aborted_total"],
        "survivors",
        len(survivors),
    )


async def run(args, callback):
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    (args.out / "settings.json").write_text(json.dumps(cfg, indent=2))
    if not __debug__:
        raise RuntimeError("this verification script requires Python assertions")
    with (args.out / "server.log").open("xb") as log:
        p = await asyncio.create_subprocess_exec(
            args.server, args.config, stdout=log, stderr=log
        )
        try:
            # Only probe a socket bound by this process. A failed bind on
            # a busy port must not send traffic to somebody else's server.
            async with asyncio.timeout(200):
                while True:
                    if p.returncode is not None:
                        raise RuntimeError(
                            f"server exited before readiness: {p.returncode}"
                        )
                    found = re.search(
                        rb"(?m)^ready http://127[.]0[.]0[.]1:(\d+) ",
                        (args.out / "server.log").read_bytes(),
                    )
                    if found:
                        port = int(found[1])
                        if cfg.get("port", 8080) not in (0, port):
                            raise RuntimeError("startup port mismatch")
                        break
                    await asyncio.sleep(0.05)
            url = f"http://127.0.0.1:{port}"
            async with aiohttp.ClientSession(
                url,
                connector=aiohttp.TCPConnector(limit=256, limit_per_host=256),
                timeout=aiohttp.ClientTimeout(total=180),
            ) as client:
                async with asyncio.timeout(200):
                    while True:
                        if p.returncode is not None:
                            raise RuntimeError(f"early server exit {p.returncode}")
                        try:
                            async with client.get("/health") as r:
                                if r.status == 200:
                                    break
                        except aiohttp.ClientConnectionError:
                            pass
                        await asyncio.sleep(0.05)
                args.pid = p.pid
                await callback(client, cfg, args)
        finally:
            if p.returncode is None:
                p.send_signal(signal.SIGTERM)
                try:
                    await asyncio.wait_for(p.wait(), timeout=65)
                except TimeoutError:
                    p.kill()
                    await p.wait()
                    raise
            (args.out / "exit.json").write_text(
                json.dumps(
                    dict(code=p.returncode, worker=os.environ.get("INFER_WORKER"))
                )
            )
    assert p.returncode == 0


def cli(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("server", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    return parser


if __name__ == "__main__":
    parser = cli()
    parser.add_argument(
        "--raw",
        type=Path,
        help="Corresponding device_bench JSONL for exact short C1 acceptance",
    )
    asyncio.run(run(parser.parse_args(), check))
