"""Independent controls for the declared RecentPop rule; no scientific run."""
from pathlib import Path
import math
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
import numpy as np
from scipy import sparse
from ranking_core import prepare, top
import r01_temporal_adapters as temporal

GO = lambda: False
PARAMS = dict(quantile=0.6, timestamp_rule="latest_contact", quantile_rule="linear", max_bytes=2**20)
ROWS = [(1, "a", "one", 1), (2, "b", "two", 1), (3, "c", "three", 1),
        (4, "a", "two", 1), (7, "b", "two", 0), (5, "c", "three", 1),
        (9, "negative-only", "cold", 0), (6, "a", "history-only", 0)]


def reference(rows, q):
    pairs = {(u, i) for _, u, i, p in rows if p}
    last = {(u, i): max(t for t, v, j, _ in rows if (v, j) == (u, i)) for u, i in pairs}
    ordered = sorted(last.values())
    index = q * (len(ordered) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    threshold = ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)
    items = sorted({i for _, _, i, _ in rows})
    return np.array([sum(j == i and t >= threshold for (_, j), t in last.items()) for i in items], dtype=float)


class Temporal(unittest.TestCase):
    def fitted(self, rows=ROWS, **params):
        users, items, x, _ = prepare(rows, 10)
        model = temporal.fit("RecentPop", x, events=rows, users=users, items=items,
                             cut=10, seed=7, stop=GO, **dict(PARAMS, **params))
        return users, items, x, model

    def test_exact_rule_duplicates_negative_contact_catalog_and_quantile_endpoints(self):
        for q in (0, 0.6, 1):
            users, items, _, model = self.fitted(quantile=q)
            want = reference(ROWS, q)
            for user in range(len(users)):
                np.testing.assert_array_equal(model(user), want)
            self.assertEqual(model.details["source_records"], len(ROWS))
            self.assertEqual(model(0)[items.index("cold")], 0)
            self.assertEqual(model(0)[items.index("history-only")], 0)
            changed = model(0)
            changed[:] = -1
            np.testing.assert_array_equal(model(0), want)
        rows = list(ROWS) + [(2, "b", "two", 1)] * 12
        np.testing.assert_array_equal(self.fitted(rows)[3](0), reference(ROWS, PARAMS["quantile"]))
        without_negative = [r for r in ROWS if r != (7, "b", "two", 0)]
        self.assertFalse(np.array_equal(self.fitted(quantile=1)[3](0), self.fitted(without_negative, quantile=1)[3](0)))

    def test_order_invariance_equal_timestamps_and_seen_filter(self):
        rows = list(ROWS)
        random.Random(72).shuffle(rows)
        np.testing.assert_array_equal(self.fitted()[3](0), self.fitted(rows)[3](0))
        tied = [(1, u, i, p) for _, u, i, p in ROWS]
        _, _, x, model = self.fitted(tied)
        np.testing.assert_array_equal(model(0), np.asarray(x.sum(axis=0)).ravel())
        users, items, _, history = prepare(ROWS, 10)
        actual = self.fitted()[3]
        for u in range(len(users)):
            order = top(actual(u), history[u].indices, 3)
            self.assertFalse(set(order) & set(history[u].indices))

    def test_incomplete_or_future_events_fail_without_fallback(self):
        users, items, x, _ = prepare(ROWS, 10)
        for events in (ROWS[:-3], ROWS + [(10, "a", "one", 1)],
                       ROWS + [(2, "a", "cold", 1)], ROWS + [(2, "stranger", "one", 1)]):
            with self.subTest(events=events), self.assertRaises(RuntimeError):
                temporal.fit("RecentPop", x, events=events, users=users, items=items,
                             cut=10, seed=7, stop=GO, **PARAMS)
        duplicate = sparse.csr_matrix(([1., 1.], [0, 0], [0, 2]), shape=(1, 1))
        with self.assertRaisesRegex(RuntimeError, "BINARY"):
            temporal.fit("RecentPop", duplicate, events=[(1, "a", "one", 1)], users=["a"], items=["one"],
                         cut=10, seed=7, stop=GO, **PARAMS)

    def test_explicit_parameters_memory_guard_and_interruption(self):
        for key in PARAMS:
            params = dict(PARAMS); params.pop(key)
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "EXPLICIT_TEMPORAL"):
                temporal.validate_parameters("RecentPop", params)
        for key, value in (("quantile", True), ("quantile", float("nan")),
                           ("timestamp_rule", "latest_positive"), ("quantile_rule", "nearest")):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                temporal.validate_parameters("RecentPop", dict(PARAMS, **{key: value}))
        with self.assertRaisesRegex(RuntimeError, "MEMORY"):
            self.fitted(max_bytes=1)
        users, items, x, _ = prepare(ROWS, 10)
        with self.assertRaises(InterruptedError):
            temporal.fit("RecentPop", x, events=ROWS, users=users, items=items, cut=10,
                         seed=7, stop=lambda: True, **PARAMS)
        for bad in (-1, len(users), True):
            with self.assertRaises(RuntimeError):
                self.fitted()[3](bad)

    def test_complex_input_and_overflowing_time_quantile_are_refused(self):
        with self.assertRaisesRegex(RuntimeError, "BINARY"):
            temporal.fit("RecentPop", sparse.csr_matrix([[1 + 2j]]),
                         events=[(1, "a", "one", 1)], users=["a"], items=["one"],
                         cut=10, seed=7, stop=GO, **PARAMS)
        with self.assertRaisesRegex(RuntimeError, "NONFINITE_THRESHOLD"):
            temporal.fit("RecentPop", sparse.csr_matrix([[1., 1.]]),
                         events=[(-1e308, "a", "one", 1), (1e308, "a", "two", 1)],
                         users=["a"], items=["one", "two"], cut=1.5e308, seed=7,
                         stop=GO, **dict(PARAMS, quantile=0.5))


if __name__ == "__main__":
    unittest.main()
