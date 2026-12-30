"""Score synthetic lookup and addition separately from fixed-token latency windows."""

import asyncio
import json
from collections import Counter
from pathlib import Path
import time

from serve_load import build
from serve_probe import cli, complete, drain, run


async def evaluate(client, cfg, args):
    cases = json.loads(args.plan.read_text())
    (args.out / "plan.json").write_text(json.dumps(cases))
    totals = Counter()
    with (args.out / "answers.jsonl").open("x") as f:
        for case in cases:
            bodies = build(case, cfg, 0)
            offsets = case.get("offsets_ms", [0] * len(bodies))
            limit = asyncio.Semaphore(case.get("concurrency", len(bodies)))
            assert len(bodies) == len(case["answers"]) == len(offsets)
            await drain(client)
            start = time.monotonic()

            async def go(i):
                await asyncio.sleep(
                    max(0, start + offsets[i] / 1000 - time.monotonic())
                )
                async with limit:
                    body = dict(bodies[i], ignore_eos=False)
                    got = await complete(client, body)
                    expected = case["answers"][i]
                    ok = got["text"].strip() == expected
                    return dict(
                        case=case["name"], slot=i, answer=expected, exact=ok, **got
                    )

            results = await asyncio.gather(*(go(i) for i in range(len(bodies))))
            for row in results:
                totals["count"] += 1
                totals["correct"] += row["exact"]
                totals[row["reason"]] += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            await drain(client)
            print(case["name"], sum(x["exact"] for x in results), "/", len(results))
    print(dict(totals))


if __name__ == "__main__":
    parser = cli(__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    asyncio.run(run(parser.parse_args(), evaluate))
