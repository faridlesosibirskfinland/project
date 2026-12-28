"""Tiny exactness/atomicity controls for the disk-backed R01 EventStore.

No full dataset, performance benchmark, study defaults, or RAM-cap claim.
Run through scripts/log_task.sh so every execution has a unique journal.
"""

from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "MAG_REAL/scripts"), str(ROOT / "MAG_Handoff/app")]

import numpy as np
from scipy import sparse
from thesis import digest as ordinary_digest
from ranking_core import prepare
import r01_event_store as storage


GO = lambda: False
BUDGET = 8 * 2**20  # Synthetic storage-control budget, not a research parameter.
ROWS = [(1, "a", "i2", True), (2.0, "b", "i1", 1), (3, "a", "i1", False),
        (2, "a", "i2", 1), (4, "negative", "cold", 0), (1, "a", "i2", True),
        (5, "b", "tail", 0), (6, "c", "late", True)]


def normalized(rows):
    return [(t, u, i, int(p)) for t, u, i, p in rows]


def scalar_catalog(rows, cut):
    past = [r for r in rows if r[0] < cut]
    users = sorted({u for _, u, _, p in past if p})
    items = sorted({i for _, _, i, _ in past})
    positive = np.zeros((len(users), len(items)))
    history = np.zeros_like(positive)
    for _, user, item, p in past:
        if user in users:
            u, i = users.index(user), items.index(item)
            history[u, i] = 1
            if p:
                positive[u, i] = 1
    return users, items, positive, history


class EventStore(unittest.TestCase):
    def setUp(self):
        (ROOT / "logs").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="event_store_control_", dir=ROOT / "logs")
        self.folder = Path(self.temporary.name)
        self.counter = 0

    def tearDown(self):
        self.temporary.cleanup()

    def create(self, rows=ROWS, **changes):
        self.counter += 1
        params = dict(stop=GO, max_events=1000, max_users=100, max_items=100,
                      start=None, end=10, identity={"fixture": "synthetic", "source": "explicit"})
        params.update(changes)
        return storage.create(self.folder / ("events_" + str(self.counter) + ".sqlite"), rows, **params)

    def assert_csr_equal(self, actual, expected):
        self.assertTrue(sparse.isspmatrix_csr(actual))
        self.assertTrue(actual.has_canonical_format)
        self.assertEqual(actual.dtype, np.dtype("float64"))
        if sparse.issparse(expected):
            self.assertEqual(actual.shape, expected.shape)
            np.testing.assert_array_equal(actual.indptr, expected.indptr)
            np.testing.assert_array_equal(actual.indices, expected.indices)
            np.testing.assert_array_equal(actual.data, expected.data)
        else:
            np.testing.assert_array_equal(actual.toarray(), expected)

    def test_order_duplicates_types_counts_views_and_exact_digests(self):
        rows = self.create()
        expected = normalized(ROWS)
        self.assertEqual(list(rows), expected)
        self.assertEqual(len(rows), len(ROWS))
        self.assertEqual(rows[0], expected[0])
        self.assertEqual(rows[-1], expected[-1])
        self.assertEqual(rows.id_types, (str, str))
        self.assertTrue(all(type(r[3]) is int for r in rows))
        self.assertEqual(type(rows[1][0]), float)
        self.assertEqual(type(rows[0][0]), int)
        self.assertEqual(rows.counts, {"events": 8, "users": 4, "items": 5, "positive_events": 5})
        self.assertEqual(rows.binding["events_sha256"], ordinary_digest(expected))
        self.assertEqual(storage.streaming_digest(rows), ordinary_digest(expected))
        view = rows.window(2, 6)
        want = [r for r in expected if 2 <= r[0] < 6]
        self.assertIsInstance(view, storage.EventRows)
        self.assertIs(storage.EventView, storage.EventRows)
        self.assertEqual(list(view), want)
        self.assertEqual(len(view), len(want))
        self.assertEqual(view.counts, dict(events=5, users=3, items=5 - 1, positive_events=2))
        self.assertEqual(list(view.window(None, 4)), [r for r in want if r[0] < 4])
        self.assertEqual(list(view.window(7, 9)), [])
        self.assertEqual(view.window(7, 9).counts, dict(events=0, users=0, items=0, positive_events=0))
        self.assertTrue(view.validate_window(2, 6))
        with self.assertRaisesRegex(RuntimeError, "EVENT_ROW_WINDOW"):
            view.validate_window(3, 6)
        with self.assertRaises(IndexError):
            rows[len(rows)]
        with self.assertRaises(TypeError):
            rows[True]
        with self.assertRaises(TypeError):
            rows[:1]
        mutation = rows.counts
        mutation["events"] = 0
        self.assertEqual(len(rows), 8)

    def test_streaming_json_matches_thesis_nested_scalars_and_failures(self):
        rows = self.create()
        examples = [None, False, True, 0, -0.0, 2**100, 1.25e-100,
                    "Кавычки \"\\\n 😀", (), [], {},
                    {3: "three", -1: [1, False], 1.5: None}, {None: "null key"},
                    {"z": [1, (2.0, "ё")], "a": {"nested": True}}]
        for value in examples:
            with self.subTest(value=value):
                self.assertEqual(storage.streaming_digest(value), ordinary_digest(value))
        actual = {"rows": rows, "nested": [rows.window(2, 6), [1, None]], "cfg": {"k": 2}}
        expected = {"rows": normalized(ROWS), "nested": [[r for r in normalized(ROWS) if 2 <= r[0] < 6], [1, None]],
                    "cfg": {"k": 2}}
        # A conversion via list(rows) would invoke the prohibited length hint.
        with patch.object(storage.EventRows, "__len__", side_effect=AssertionError("materialized EventRows")):
            self.assertEqual(storage.streaming_digest(actual), ordinary_digest(expected))
        for bad in (float("nan"), float("inf"), {"x": -float("inf")}):
            with self.assertRaises(ValueError):
                storage.streaming_digest(bad)
        cycle = []
        cycle.append(cycle)
        with self.assertRaises(ValueError):
            storage.streaming_digest(cycle)
        with self.assertRaises(TypeError):
            storage.streaming_digest({"a": 1, 2: 3})
        with self.assertRaises(InterruptedError):
            storage.streaming_digest(actual, stop=lambda: True)

    def test_exact_timestamp_comparison_above_float_and_int64_precision(self):
        for edge in (2**53, 2**63 + 17, 2**100):
            source = [(edge, "a", "x", 1), (edge + 1, "a", "y", 1),
                      (float(edge), "b", "cold", 0), (edge + 2, "b", "z", 1),
                      (edge + 3, "c", "tail", 1)]
            rows = self.create(source, end=edge + 5)
            expected = normalized(source)
            self.assertEqual(list(rows), expected)
            for start, end in ((edge + 1, edge + 3), (None, edge + 1), (edge, edge + 1)):
                want = [r for r in expected if (start is None or r[0] >= start) and r[0] < end]
                self.assertEqual(list(rows.window(start, end)), want)
            for cut in (edge + 1, edge + 3):
                want = scalar_catalog(expected, cut)
                got = rows.catalog(cut, GO, BUDGET)
                self.assertEqual(got[:2], want[:2])
                self.assert_csr_equal(got[2], want[2])
                self.assert_csr_equal(got[3], want[3])
            self.assertEqual(storage.streaming_digest(rows), ordinary_digest(expected))

    def test_multiset_numeric_equal_times_duplicates_order_and_history_prefix(self):
        a = [(1, "a", "x", 1), (1, "a", "x", True), (0, "b", "y", False), (2, "a", "z", 1)]
        b = [(2.0, "a", "z", 1), (-0.0, "b", "y", 0), (1.0, "a", "x", 1), (1, "a", "x", 1)]
        first, second = self.create(a), self.create(b)
        self.assertEqual(Counter(normalized(a)), Counter(normalized(b)))
        self.assertTrue(first.same_multiset(second))
        self.assertNotEqual(storage.streaming_digest(first), storage.streaming_digest(second))
        different = self.create([b[0], b[0], b[2], b[3]])
        self.assertFalse(first.same_multiset(different))
        validation = self.create([r for r in a if r[0] < 2], end=2)
        self.assertTrue(first.window(None, 2).same_multiset(validation))
        self.assertFalse(first.same_multiset(validation))
        self.assertTrue(first.window(3, 4).same_multiset(second.window(5, 6)))
        ints = self.create([(1, 1, 2, 1)])
        strings = self.create([(1, "1", "2", 1)])
        self.assertFalse(ints.same_multiset(strings))
        with self.assertRaisesRegex(RuntimeError, "MULTISET_SOURCE"):
            first.same_multiset(a)
        with self.assertRaises(InterruptedError):
            first.same_multiset(second, stop=lambda: True)

    def test_catalog_matches_independent_reference_and_existing_prepare(self):
        rows = self.create()
        for cut in (3, 6, 10):
            expected = scalar_catalog(normalized(ROWS), cut)
            legacy = prepare(normalized(ROWS), cut)
            # Catalog must query its SQL source, not iterate/materialize rows.
            with patch.object(storage.EventRows, "__iter__", side_effect=AssertionError("row materialization")):
                actual = rows.catalog(cut, GO, BUDGET)
            self.assertEqual(actual[:2], expected[:2])
            self.assertEqual(actual[:2], legacy[:2])
            self.assert_csr_equal(actual[2], expected[2])
            self.assert_csr_equal(actual[3], expected[3])
            self.assert_csr_equal(actual[2], legacy[2])
            self.assert_csr_equal(actual[3], legacy[3])
        users, items, positive, history = rows.catalog(6, GO, BUDGET)
        self.assertNotIn("negative", users)
        self.assertIn("cold", items)
        self.assertEqual(float(positive[:, items.index("cold")].sum()), 0)
        self.assertEqual(float(history[:, items.index("cold")].sum()), 0)
        self.assertEqual(float(positive[users.index("a"), items.index("i1")]), 0)
        self.assertEqual(float(history[users.index("a"), items.index("i1")]), 1)
        with self.assertRaisesRegex(RuntimeError, "CATALOG_MEMORY"):
            rows.catalog(10, GO, 1)
        with self.assertRaisesRegex(RuntimeError, "EMPTY_TRAIN"):
            rows.window(3, 6).catalog(6, GO, BUDGET)
        with self.assertRaises(InterruptedError):
            rows.catalog(10, lambda: True, BUDGET)

    def test_catalog_typed_id_order_and_batched_import(self):
        users = ["a", '"', "\\", "é", "😀", "\n", "10"]
        ids = [2**100 + 1, 10, 2, -1]
        records = [(index + 1, user, ids[index % len(ids)], bool(index % 2))
                   for index, user in enumerate(users)]
        records += [(9, user, ids[-1], 1) for user in users]
        rows = self.create(records, end=20)
        self.assertEqual(rows.id_types, (str, int))
        got = rows.catalog(20, GO, BUDGET)
        expected = prepare(records, 20)
        self.assertEqual(got[0], sorted(users))
        self.assertEqual(got[1], sorted(ids))
        self.assert_csr_equal(got[2], expected[2])
        self.assert_csr_equal(got[3], expected[3])
        # Cross the bounded import buffer once, without a volume/RAM benchmark.
        batch = [(i, i % 7, "item-" + str(i % 11), i % 2) for i in range(600)]
        store = self.create(iter(batch), end=601)
        self.assertEqual(store.counts, dict(events=600, users=7, items=11, positive_events=300))
        self.assertEqual(store.binding["events_sha256"], ordinary_digest(normalized(batch)))
        self.assertEqual(list(store), normalized(batch))

    def test_invalid_input_limits_stop_and_source_exception_leave_no_public_store(self):
        malformed = [[], [(float("nan"), "a", "x", 1)], [(True, "a", "x", 1)],
                     [(10, "a", "x", 1)], [(-1, "a", "x", 1)], [(1, "", "x", 1)],
                     [(1, True, "x", 1)], [(1, "a", "x", 2)], [(1, "a", "x", 1), (2, 1, "x", 1)]]
        for source in malformed:
            before = set(self.folder.iterdir())
            with self.subTest(source=source), self.assertRaises(RuntimeError):
                self.create(source, start=0)
            self.assertEqual(set(self.folder.iterdir()), before)
        for limits in (dict(max_events=2), dict(max_users=1), dict(max_items=1)):
            before = set(self.folder.iterdir())
            with self.assertRaisesRegex(RuntimeError, "LIMIT"):
                self.create(**limits)
            self.assertEqual(set(self.folder.iterdir()), before)
        consumed = []

        def untouched():
            consumed.append("opened")
            yield ROWS[0]

        with self.assertRaises(InterruptedError):
            self.create(untouched(), stop=lambda: True)
        self.assertEqual(consumed, [])
        flag = [False]

        def partial():
            for i, row in enumerate(ROWS):
                consumed.append(i)
                if i == 2:
                    flag[0] = True
                yield row

        with self.assertRaises(InterruptedError):
            self.create(partial(), stop=lambda: flag[0])
        self.assertEqual(consumed, [0, 1, 2])

        def failed_source():
            yield ROWS[0]
            raise ValueError("synthetic source failure")

        with self.assertRaisesRegex(ValueError, "synthetic source failure"):
            self.create(failed_source())
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_exclusive_publication_read_only_sql_and_progress_stop(self):
        destination = self.folder / "exists.sqlite"
        destination.write_bytes(b"preexisting sentinel")
        with self.assertRaises(FileExistsError):
            storage.create(destination, ROWS, stop=GO, max_events=100, max_users=100, max_items=100,
                           end=10, identity={"fixture": "collision"})
        self.assertEqual(destination.read_bytes(), b"preexisting sentinel")
        destination.unlink()

        def collision(source, target):
            Path(target).write_bytes(b"winner from another creator")
            raise FileExistsError("synthetic publication race")

        with patch.object(storage.os, "link", side_effect=collision), self.assertRaises(FileExistsError):
            self.create()
        remaining = list(self.folder.iterdir())
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0].read_bytes(), b"winner from another creator")
        remaining[0].unlink()
        rows = self.create()
        with rows.read_connection() as db:
            self.assertEqual(db.execute("PRAGMA temp_store").fetchone()[0], 1)
            self.assertEqual(db.execute("PRAGMA cache_size").fetchone()[0], -1024)
            self.assertEqual(db.execute("PRAGMA mmap_size").fetchone()[0], 0)
        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_SQLITE"):
            with rows.read_connection() as db:
                db.execute("DELETE FROM events")
        with rows.read_connection(temporary=True) as db:
            db.execute("CREATE TEMP TABLE work(value INTEGER)")
            db.execute("INSERT INTO work VALUES(1)")
            self.assertEqual(db.execute("SELECT value FROM work").fetchone(), (1,))
        flag = [False]
        with self.assertRaises(InterruptedError):
            with rows.read_connection(lambda: flag[0]) as db:
                flag[0] = True
                db.execute("WITH RECURSIVE seq(x) AS (VALUES(0) UNION ALL SELECT x+1 FROM seq WHERE x<10000) "
                           "SELECT sum(x) FROM seq").fetchone()
        self.assertTrue(rows.verify())

    def test_binding_reopen_corruption_change_and_cached_view_guards(self):
        rows = self.create()
        binding = rows.binding
        reopened = storage.EventRows.open(rows.path, binding=binding)
        self.assertEqual(list(reopened), normalized(ROWS))
        self.assertEqual(reopened.binding, binding)
        self.assertEqual(reopened.identity, binding["identity"])
        mutated = rows.binding
        mutated["file_sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            storage.EventRows.open(rows.path, binding=mutated)
        self.assertTrue(rows.verify())
        view = rows.window(2, 6)
        self.assertGreater(len(view), 0)
        _ = view.counts  # Populate the cache; subsequent reads must still guard.
        initial = rows.path.stat()
        os.utime(rows.path, ns=(initial.st_atime_ns, initial.st_mtime_ns + 1_000_000_000))
        for operation in (lambda: len(view), lambda: view.counts, lambda: view.id_types,
                          lambda: view.validate_window(2, 6), lambda: storage.streaming_digest(view)):
            with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_CHANGED"):
                operation()
        fresh = storage.EventRows.open(rows.path, binding=binding)
        self.assertEqual(list(fresh), normalized(ROWS))
        reader = fresh.iter_rows()
        next(reader)
        current = fresh.path.stat()
        os.utime(fresh.path, ns=(current.st_atime_ns, current.st_mtime_ns + 1_000_000_000))
        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_CHANGED"):
            reader.close()
        data = bytearray(rows.path.read_bytes())
        data[-1] ^= 1
        rows.path.write_bytes(data)
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            storage.EventRows.open(rows.path, binding=binding)

    def test_import_byte_bound_and_complete_long_id_rows(self):
        original = storage._database
        batches = []

        class Capture:
            def __init__(self, connection):
                self.connection = connection

            def __getattr__(self, name):
                return getattr(self.connection, name)

            def executemany(self, sql, rows):
                if sql.startswith("INSERT INTO events "):
                    batches.append((len(rows), sum(len(row[-1].encode("utf-8")) for row in rows)))
                return self.connection.executemany(sql, rows)

        @contextmanager
        def capture(path, **kwargs):
            with original(path, **kwargs) as connection:
                yield Capture(connection)

        records = [(i, "x" * 20000 + str(i), "item", i % 2) for i in range(20)]
        largest = max(len(storage._encode(normalized([r])[0]).encode("utf-8")) for r in records)
        with patch.object(storage, "_database", capture):
            rows = self.create(iter(records), end=21)
        self.assertGreater(len(batches), 1)
        self.assertEqual(sum(count for count, _ in batches), len(records))
        self.assertTrue(all(size <= storage._BATCH_BYTES + largest for _, size in batches))
        self.assertTrue(all(count < storage._BATCH for count, _ in batches))
        self.assertEqual(list(rows), normalized(records))
        self.assertEqual(rows.binding["events_sha256"], ordinary_digest(normalized(records)))

    def test_window_counts_and_sql_stop_propagation(self):
        rows = self.create()
        view = rows.window(2, 6)
        for operation in (lambda: rows.counts_for(lambda: True),
                          lambda: view.counts_for(lambda: True),
                          lambda: view.validate_window(2, 6, stop=lambda: True)):
            with self.assertRaises(InterruptedError):
                operation()
        self.assertEqual(view.counts_for(GO), view.counts)
        with self.assertRaises(InterruptedError):
            view.counts_for(lambda: True)  # Cached results still consult stop.
        self.assertTrue(view.validate_window(2, 6, stop=GO))
        flag = [False]

        def timeout():
            if flag[0]:
                raise TimeoutError("synthetic SQL timeout")
            return False

        with self.assertRaisesRegex(TimeoutError, "synthetic SQL timeout"):
            with rows.read_connection(timeout) as db:
                flag[0] = True
                db.execute("WITH RECURSIVE seq(x) AS (VALUES(0) UNION ALL SELECT x+1 FROM seq WHERE x<10000) "
                           "SELECT sum(x) FROM seq").fetchone()
        self.assertTrue(rows.verify())

    def test_nested_multiset_sql_interrupt_reaches_its_origin_handler(self):
        duplicates = [(1, "a", "x", 1)] * 600
        first, second = self.create(duplicates), self.create(duplicates)
        configure = storage.configure_connection
        translate = storage._Progress.translate
        flag, visits = [False], []

        def traced(db, *, stop):
            progress = configure(db, stop=stop)

            def trace(statement):
                if statement.startswith("SELECT time_key,user_key,item_key,positive,count(*)"):
                    flag[0] = True

            db.set_trace_callback(trace)
            return progress

        def captured(handler, error):
            visits.append((handler.error is None, getattr(error, "sqlite_errorcode", None)))
            return translate(handler, error)

        with patch.object(storage, "configure_connection", traced), \
                patch.object(storage._Progress, "translate", captured), \
                self.assertRaises(InterruptedError):
            first.same_multiset(second, stop=lambda: flag[0])
        self.assertIn((True, sqlite3.SQLITE_INTERRUPT), visits)
        self.assertIn((False, sqlite3.SQLITE_INTERRUPT), visits)
        self.assertTrue(first.same_multiset(second))

    def test_owned_temporary_fsync_uses_a_writable_descriptor(self):
        opened, normal_open, normal_fsync = {}, Path.open, storage.os.fsync

        def record_open(path, mode="r", *args, **kwargs):
            stream = normal_open(path, mode, *args, **kwargs)
            if ".import-" in path.name:
                opened[stream.fileno()] = mode
            return stream

        checked = []

        def writable_fsync(descriptor):
            mode = opened[descriptor]
            self.assertEqual(mode, "r+b")
            checked.append(mode)
            return normal_fsync(descriptor)

        with patch.object(Path, "open", record_open), patch.object(storage.os, "fsync", writable_fsync):
            rows = self.create()
        self.assertEqual(checked, ["r+b"])
        self.assertEqual(list(rows), normalized(ROWS))
        self.assertTrue(rows.verify())


if __name__ == "__main__":
    print("PURPOSE: Bounded EventStore exactness/atomicity controls on tiny synthetic inputs; no benchmark", flush=True)
    unittest.main(verbosity=2)
