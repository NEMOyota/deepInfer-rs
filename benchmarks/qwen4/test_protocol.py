"""Small CPU checks for the published measurement contract."""

import json
import tempfile
import unittest
from pathlib import Path

import full
import gsm8k


class ProtocolTest(unittest.TestCase):
    def test_frozen_plan(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "plan"
            full.freeze(out)
            for n, (steps, *_) in full.CASES.items():
                lines = (out / f"forced{n}.ids").read_text().splitlines()
                self.assertEqual([len(line.split()) for line in lines], [n, steps - 1])
            with self.assertRaises(FileExistsError):
                full.freeze(out)

    def test_skip_warmup_but_reject_bad_values(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            n = 2040
            steps, _, chunk, reps = full.CASES[n]
            meta = dict(
                prompt=n,
                init_ms=1,
                teacher=True,
                graph=True,
                pipeline=True,
                order="Fixed",
                chunk=chunk,
                device_readout=False,
                gpus=2,
            )
            logs = [meta]
            for i in range(reps):
                for j in range(steps):
                    logs.append(
                        dict(round=i, step=j, ms=2 if i else 199, token=3, logit=0.5)
                    )
                logs.append(dict(round=i, wall_ms=(2 if i else 199) * steps))

            def run():
                (out / "result.jsonl").write_text(
                    "\n".join(json.dumps(x) for x in logs)
                )
                return full.window(out, n, "B2")[0]

            row = run()
            self.assertEqual(row["measured_windows"], reps - 1)
            self.assertEqual(row["total_tps"], 500)
            self.assertEqual(row["self_different"], 0)
            logs[-2]["token"] = 2
            self.assertEqual(run()["self_different"], 1)
            logs[1]["logit"] = float("nan")
            with self.assertRaises(ValueError):
                run()
            logs[1]["logit"] = 0
            logs.pop()
            with self.assertRaises(ValueError):
                run()

    def test_only_score_one_final_numeric_line(self):
        self.assertEqual(gsm8k.extract("work\n#### -3.5\n"), ("-3.5", "-3.5"))
        self.assertEqual(gsm8k.extract("#### 12,345")[0], "12345")
        for sample in (
            "",
            "#### bad",
            "#### 2\n4",
            "#### 2.0 dollars",
            "#### $9",
            "#### 3,4",
            "1.0",
        ):
            self.assertIsNone(gsm8k.extract(sample)[0], sample)
        self.assertEqual(gsm8k.score("2.0", "2"), 1)
        self.assertFalse(gsm8k.score(None, "0"))
