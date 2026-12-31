import unittest
from streaming import pct, summary


def row(t, events):
    n = sum(e[1] for e in events)
    return {
        "ids": list(range(n)),
        "events": [(m * 1000000, count) for m, count in events],
        "start_ns": t * 1000000,
        "end_ns": (t + events[-1][0] + 1) * 1000000,
    }


class TestStreaming(unittest.TestCase):
    def test_coalesced_events_excluded_from_itl_only(self):
        a = row(1, [(10, 1), (12, 1), (18, 1)])
        b = row(0, [(8, 1), (17, 2)])
        result = summary([a, b])
        self.assertEqual(result["tok_s"], 300)
        self.assertEqual(result["ttft50"], 9)
        self.assertEqual(result["itl_reqs"], 1)
        self.assertEqual(result["itls"], 2)
        self.assertEqual(result["itl50"], 4)
        self.assertEqual(result["itl95"], 5.8)
        self.assertEqual(result["e2e50"], 18.5)
        self.assertEqual(result["tpot50"], 4.25)
        self.assertEqual(pct([6], 99), 6)

    def test_no_single_token_samples(self):
        a = row(0, [(7, 2)])
        b = row(0, [(7, 1)])
        self.assertIsNone(summary([a, b])["itl95"])
        self.assertEqual(summary([a, b])["itl_reqs"], 1)
        self.assertIsNone(summary([b])["tpot50"])


class TestCompetition(unittest.TestCase):
    def test_only_intervals_overlapping_prefill_are_counted(self):
        from competition import observed

        a = row(
            0, [(3, 1), (5, 1), (8, 1), (10, 1), (70, 1), (72, 1), (80, 1), (190, 1)]
        )
        b = row(11, [(60, 1), (65, 1)])
        stats = observed([a, b], 1)
        self.assertEqual(stats["gaps50"], 1)
        self.assertEqual(stats["active_samples"], 2)
        self.assertEqual(stats["active_max"], 60)
        self.assertEqual(stats["gt50"], 2)
