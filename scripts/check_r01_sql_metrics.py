"""Independent tiny SQL metric fixtures; no study execution or qualification."""

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "MAG_REAL/scripts"), str(ROOT / "MAG_Handoff/app")]
import r01_event_store as events
import r01_sql_metrics as sql
from validation_core import evaluate as legacy_evaluate


GO = lambda: False
BUDGET = 32 * 2**20
PAST = [(0, "amy", "a", 1), (0, "amy", "a", 1), (1, "amy", "b", 0),
        (0, "bob", "b", 1), (1, "bob", "c", 0), (1, "cal", "c", 1),
        (1, "dora", "d", 1), (1, "other", "e", 0), (1, "other", "f", 0),
        (1, "other", "g", 0), *[(2, "every", i, int(i == "a")) for i in "abcdefg"]]
TRUTH = [(10, "amy", "c", 1), (10, "amy", "c", 1), (11, "amy", "c", 0),
         (10, "amy", "b", 1), (11, "amy", "z", 1), (11, "amy", "e", 0),
         (10, "bob", "a", 1), (10, "bob", "e", 1), (11, "bob", "c", 1),
         (10, "cal", "g", 1), (10, "cal", "c", 1), (10, "dora", "d", 1),
         (11, "other", "a", 1), (11, "every", "b", 1)]
PREDICTIONS = [("amy", ["c", "d", "e"]), ("bob", ["d", "a", "f"]),
               ("cal", ["a", "b", "f"]), ("dora", ["a", "b", "c"]), ("every", [])]


def scalar_oracle(predictions, past, truth, k):
    """Set definitions and independently serialized scalar results on fixtures."""
    users = sorted({row[1] for row in past if row[3]})
    catalog = {row[2] for row in past}
    history = {user: {row[2] for row in past if row[1] == user} for user in users}
    paired = []
    for user, ranked in predictions:
        relevant = {row[2] for row in truth if row[3] and row[1] == user
                    and user in history and row[2] in catalog and row[2] not in history[user]}
        if not relevant:
            continue
        positions = [position for position, item in enumerate(ranked) if item in relevant]
        actual = math.fsum([1.0 / math.log2(position + 2) for position in positions])
        ideal = math.fsum([1.0 / math.log2(position + 2) for position in range(min(k, len(relevant)))])
        paired.append([user, actual / ideal, len(positions) / len(relevant)])
    text = json.dumps(paired, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return dict(ndcg=math.fsum([row[1] for row in paired]) / len(paired),
                recall=math.fsum([row[2] for row in paired]) / len(paired),
                eligible=len(paired), excluded=len(users) - len(paired),
                paired_sha=hashlib.sha256(text.encode()).hexdigest()), paired


class SQLMetrics(unittest.TestCase):
    def test_denominators(self):
        for past, truth in ((PAST, TRUTH), (self.source(PAST), self.source(TRUTH))):
            coverage = {}
            legacy_evaluate(PREDICTIONS, past, truth, 3, GO, max_bytes=BUDGET, coverage=coverage)
            self.assertEqual(coverage, dict(nonpositive=2, no_positive_history=1, outside_catalog=1,
                                           seen=5, eligible_events=5, past_positive_users=5,
                                           eligible_users=3, catalog=7, eligible_targets=4))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="r01_sql_metrics_", dir=ROOT / "logs")
        self.root = Path(self.temporary.name)
        self.sequence = 0

    def tearDown(self):
        self.temporary.cleanup()

    def source(self, rows, end=20):
        self.sequence += 1
        return events.create(self.root / (str(self.sequence) + ".sqlite"), rows, stop=GO,
                             max_events=50000, max_users=50000, max_items=50000, end=end,
                             identity={"fixture": self.sequence})

    def pair(self):
        return self.source(PAST, end=5), self.source(TRUTH)

    def evaluate(self, predictions, past, truth, k=3, **kwargs):
        return sql.evaluate(predictions, past, truth, k, kwargs.pop("stop", GO),
                            max_bytes=kwargs.pop("max_bytes", BUDGET), **kwargs)

    def test_exact_metrics_collect_duplicates_and_negative_only_catalog(self):
        past, truth = self.pair()
        expected, paired = scalar_oracle(PREDICTIONS, PAST, TRUTH, 3)
        legacy_collect, actual_collect = [["sentinel"]], [["sentinel"]]
        self.assertEqual(expected, legacy_evaluate(PREDICTIONS, PAST, TRUTH, 3, GO, collect=legacy_collect))
        with patch.object(events.EventRows, "__iter__", side_effect=AssertionError("Python event iteration")):
            got = self.evaluate(iter(PREDICTIONS), past, truth, collect=actual_collect)
        self.assertEqual(got, expected)
        self.assertEqual(actual_collect, legacy_collect)
        self.assertEqual(actual_collect[1:], paired)
        self.assertEqual(got["eligible"], 3)
        self.assertEqual(got["excluded"], 2)
        self.assertEqual(got["recall"], .5)
        # A negative-only historical item is still an eligible true target.
        changed = [(u, ["g", "a", "b"] if u == "cal" else rank) for u, rank in PREDICTIONS]
        expected, _ = scalar_oracle(changed, PAST, TRUTH, 3)
        self.assertEqual(self.evaluate(changed, past, truth), expected)
        self.assertGreater(expected["ndcg"], got["ndcg"])

    def test_same_database_window_filters_and_exact_integer_timestamps(self):
        full = self.source(PAST + TRUTH)
        past, truth = full.window(None, 5), full.window(5, 20)
        self.assertEqual(self.evaluate(PREDICTIONS, past, truth), scalar_oracle(PREDICTIONS, PAST, TRUTH, 3)[0])
        tick = 2**53
        all_rows = [(tick, "u", "seen", 1), (tick, "v", "cold", 0),
                    (tick + 1, "u", "cold", 1), (tick + 2, "u", "later", 1)]
        full = self.source(all_rows, end=tick + 3)
        actual = self.evaluate([("u", ["cold"])], full.window(None, tick + 1),
                               full.window(tick + 1, tick + 2), k=1)
        expected, paired = scalar_oracle([("u", ["cold"])], all_rows[:2], all_rows[2:3], 1)
        self.assertEqual(actual, expected)
        self.assertEqual(paired, [["u", 1.0, 1.0]])

    def test_canonical_integer_and_unicode_id_order_without_real_cast(self):
        user_sets = [[-(2**80), -2, 2, 10, 2**53 + 1, 2**53 + 2, 10**70],
                     ["a", "aa", "a\x00", "é", "e\u0301", "𐍈", "Ω"]]
        for users in user_sets:
            if type(users[0]) is int:
                first, target, distractor, other = 2**65, 2**65 + 1, -(2**71), -(10**80)
            else:
                first, target, distractor, other = "item", "\n", "é", "not-trained"
            old = [(0, user, first, 1) for user in users] + [(0, other, target, 0), (0, other, distractor, 0)]
            truth = [(10, user, target, 1) for user in users]
            predictions = [(user, [target, distractor]) for user in sorted(users)]
            a, b = self.source(old, end=5), self.source(truth)
            paired = []
            self.assertEqual(self.evaluate(predictions, a, b, k=2, collect=paired),
                             scalar_oracle(predictions, old, truth, 2)[0])
            self.assertEqual([row[0] for row in paired], sorted(users))
            self.assertEqual(self.evaluate(predictions, a, b, k=2), legacy_evaluate(predictions, old, truth, 2, GO))

    def test_user_exactness_and_catalog_validation_including_excluded_users(self):
        past, truth = self.pair()
        wrong_users = [PREDICTIONS[:-1], PREDICTIONS + [("zzz", [])],
                       [PREDICTIONS[1], PREDICTIONS[0], *PREDICTIONS[2:]],
                       [PREDICTIONS[0], PREDICTIONS[0], *PREDICTIONS[2:]],
                       [("amy", ["bad"]), *PREDICTIONS[1:-1]]]
        for bad in wrong_users:
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "R01_USERS"):
                self.evaluate(bad, past, truth)
        bad_ranks = [["c", "c", "e"], ["c", "d", "unknown"], ["c", "b", "d"],
                     ["c", "d"], ["c", "d", "e", "f"], ["c", "d", 1]]
        for rank in bad_ranks:
            with self.subTest(rank=rank), self.assertRaisesRegex(RuntimeError, "R01_CATALOG"):
                self.evaluate([("amy", rank), *PREDICTIONS[1:]], past, truth)
        bad_excluded = [(u, ["d", "e", "f"] if u == "dora" else rank) for u, rank in PREDICTIONS]
        with self.assertRaisesRegex(RuntimeError, "R01_CATALOG"):
            self.evaluate(bad_excluded, past, truth)
        collect = [["unchanged"]]
        with self.assertRaisesRegex(RuntimeError, "R01_USERS"):
            self.evaluate([], past, truth, collect=collect)
        self.assertEqual(collect, [["unchanged"]])

    def test_empty_eligibility_views_and_id_type_mismatch(self):
        past, truth = self.pair()
        no_truth = self.source([(10, "amy", "b", 1), (10, "other", "a", 1), (10, "amy", "new", 1)])
        for a, b in ((past, no_truth), (past.window(3, 5), truth), (past, truth.window(15, 20))):
            with self.assertRaisesRegex(RuntimeError, "R01_USERS"):
                self.evaluate(PREDICTIONS, a, b)
        integer_truth = self.source([(10, 1, 2, 1)])
        with self.assertRaisesRegex(RuntimeError, "R01_USERS"):
            self.evaluate(PREDICTIONS, past, integer_truth)

    def test_budget_and_file_backed_bounded_sql_work(self):
        past, truth = self.pair()
        with patch.object(events.EventRows, "read_connection", side_effect=AssertionError("opened before budget")):
            with self.assertRaisesRegex(RuntimeError, "R01_SQL_METRICS_MEMORY"):
                self.evaluate(PREDICTIONS, past, truth, max_bytes=1)
        original = sql._make_tables
        recorded = []

        def verify_pragmas(*args):
            result = original(*args)
            db = args[0]
            self.assertEqual(db.execute("PRAGMA temp_store").fetchone()[0], 1)
            for name in ("main", "temp", "r01_truth"):
                self.assertEqual(db.execute("PRAGMA " + name + ".cache_size").fetchone()[0], -1024)
            self.assertEqual(db.execute("PRAGMA main.mmap_size").fetchone()[0], 0)
            self.assertEqual(db.execute("PRAGMA r01_truth.mmap_size").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM temp.metric_seen").fetchone()[0], 13)
            self.assertEqual(db.execute("SELECT count(*) FROM temp.metric_labels").fetchone()[0], 4)
            recorded.append(True)
            return result

        with patch.object(sql, "_make_tables", verify_pragmas):
            self.evaluate(PREDICTIONS, past, truth)
        self.assertEqual(recorded, [True])
        long_id = "Ж" * 2000
        a = self.source([(0, "u", "seen", 1), (0, "v", long_id, 0)], end=5)
        b = self.source([(10, "u", long_id, 1)])
        with self.assertRaisesRegex(RuntimeError, "R01_SQL_METRICS_MEMORY"):
            self.evaluate([("u", [long_id])], a, b, k=1,
                          max_bytes=sql._CACHE_ALLOWANCE + sql._OVERHEAD + 20000)
        self.assertEqual(self.evaluate([("u", [long_id])], a, b, k=1)["ndcg"], 1)

    def test_cancellation_entry_sql_and_prediction_stream_cleanup(self):
        past, truth = self.pair()
        with self.assertRaises(InterruptedError):
            self.evaluate(PREDICTIONS, past, truth, stop=lambda: True)
        cancel, closed = [False], []

        def predictions():
            try:
                yield PREDICTIONS[0]
                cancel[0] = True
                yield PREDICTIONS[1]
            finally:
                closed.append(True)

        result = [["not-published"]]
        with self.assertRaises(InterruptedError):
            self.evaluate(predictions(), past, truth, stop=lambda: cancel[0], collect=result)
        self.assertEqual(result, [["not-published"]])
        self.assertEqual(closed, [True])
        large = self.source((PAST[index % len(PAST)] for index in range(6000)), end=5)
        cancel[0] = False
        original = events.EventRows.read_connection

        @contextmanager
        def hooked(obj, *args, **kwargs):
            with original(obj, *args, **kwargs) as db:
                if kwargs.get("temporary"):
                    def trace(statement):
                        if statement.startswith("INSERT OR IGNORE INTO metric_seen"):
                            cancel[0] = True
                    db.set_trace_callback(trace)
                yield db

        with patch.object(events.EventRows, "read_connection", hooked), self.assertRaises(InterruptedError):
            self.evaluate(PREDICTIONS, large, truth, stop=lambda: cancel[0])
        self.assertTrue(cancel[0])

    def test_corruption_rejected_before_publication_and_at_context_exit(self):
        past, truth = self.pair()
        original_bytes = past.path.read_bytes()
        changed = bytearray(original_bytes)
        changed[-1] ^= 1
        past.path.write_bytes(changed)
        collect = [["not-published"]]
        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_CHANGED"):
            self.evaluate(PREDICTIONS, past, truth, collect=collect)
        self.assertEqual(collect, [["not-published"]])
        a, b = self.pair()

        def mutate_after_last_prediction():
            yield from PREDICTIONS
            b.path.touch()

        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_CHANGED"):
            self.evaluate(mutate_after_last_prediction(), a, b, collect=collect)
        self.assertEqual(collect, [["not-published"]])


if __name__ == "__main__":
    print("PURPOSE: bounded SQL R01 metric parity, canonical IDs, cancellation and integrity controls")
    print("BOUNDARY: synthetic fixtures only; no scientific qualification or full study")
    unittest.main(verbosity=2)
