import copy
import json
import tempfile
import unittest
from pathlib import Path

import lanes


class LanesTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.rows = [
            dict(dp=2, pp=2, slots=2, graphs=4, gpus=4, chunk=64),
            dict(
                window=0,
                label="test",
                prompt=8,
                output=2,
                n=2,
                c=2,
                tokens=4,
                ns=4000000,
                replica_ns=[3000000, 4000000],
                tok_s=1000,
            ),
            dict(
                window=0,
                j=0,
                slot=0,
                replica=0,
                admitted_ns=0,
                done_ns=[1000000, 2800000],
                choices=[[6, 3.0], [5, 0.5]],
            ),
            dict(
                window=0,
                j=1,
                slot=1,
                replica=1,
                admitted_ns=0,
                done_ns=[2000000, 3700000],
                choices=[[3, 4.0], [1, 1.0]],
            ),
        ]

    def write(self, name, rows):
        path = Path(self.root.name) / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_use_last_replica_for_rate(self):
        p = self.write("a", self.rows)
        r = lanes.analyze([p])[0]
        self.assertEqual(r["first_p50_ms"], 1.5)
        self.assertEqual(r["itl_max_ms"], 1.8)
        self.assertEqual(r["e2e_p95_ms"], 3.7)
        self.assertEqual(r["tok_s"], 1000)

    def test_reject_wrong_owner_order_duration_and_score(self):
        p = self.write("a", self.rows)
        for i, k, v in [
            (3, "replica", 0),
            (1, "ns", 3000000),
            (2, "done_ns", [900, 2]),
            (2, "choices", [[6, 3.0], [1, 0.5]]),
            (3, "admitted_ns", 100),
            (2, "choices", [[6, float("nan")], [5, 0.5]]),
        ]:
            with self.subTest(k=k):
                bad = copy.deepcopy(self.rows)
                bad[i][k] = v
                with self.assertRaises(ValueError):
                    lanes.analyze([p, self.write("b", bad)])
        with self.assertRaises(ValueError):
            lanes.analyze([self.write("b", self.rows[:-1])])

    def test_grouped_launches_count_physical_stages_once(self):
        data = copy.deepcopy(self.rows)
        data[0].update(dp=1, pp=2, gpus=2, group_graphs=2)
        data[1].update(width=2, decode_graphs=2, replica_ns=[4000000])
        data[3].update(replica=0)
        name = self.write("group", data)
        self.assertEqual(lanes.analyze([name])[0]["stage_replays"], 2)
        for row, k, v in [
            (1, "width", 3),
            (1, "decode_graphs", 4),
            (0, "group_graphs", 4),
        ]:
            with self.subTest(k=k):
                bad = copy.deepcopy(data)
                bad[row][k] = v
                with self.assertRaises(ValueError):
                    lanes.analyze([self.write("bad", bad)])
