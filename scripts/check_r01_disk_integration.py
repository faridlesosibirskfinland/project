"""Controls for the disk-backed R01 path; fixture settings are not study defaults.

Checks mathematical parity, the prediction-before-truth barrier, cache-only
restore, source integrity, cancellation and retention of every training row.
It is not a full-data benchmark, a Windows acceptance test or an RSS guarantee.
"""
import argparse
import copy
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--dependency-path", action="append", default=[])
options, remainder = parser.parse_known_args()
sys.path[:0] = [str(Path(p).resolve()) for p in options.dependency_path]
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")]

import executor_core
from r01_block import R01Block
from r01_event_store import EventRows, create, streaming_digest
from validation_core import evaluate
from check_r01_block import PAST, VALID, TRUTH, GO, arguments, validate, outcomes, digest

BUDGET = 16 * 2**20


class DiskIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r01_disk_controls_", dir=ROOT / "logs")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, name, records, end, start=None):
        return create(self.root / (name + ".sqlite"), records, stop=GO,
            max_events=1000, max_users=100, max_items=100, start=start, end=end,
            identity={"purpose": "synthetic control", "source": name})

    def test_full_block_has_identical_values_and_never_materializes_event_iterator(self):
        records = PAST + VALID
        validation = self.rows("validation", records, 5)
        training = self.rows("training", records, 5)
        truth = self.rows("truth", TRUTH, 7, 5)
        ordinary_holder, disk_holder, reads = {}, {}, []
        ordinary = R01Block(**arguments(self.root / "ordinary", ordinary_holder, lambda rid: TRUTH))
        expected_trials = validate(ordinary, ordinary_holder)
        expected_outcomes = outcomes(ordinary, ordinary_holder)
        expected_analysis = ordinary.analyze(expected_outcomes, GO)
        kw = arguments(self.root / "disk", disk_holder, lambda rid: reads.append(rid) or truth)
        kw.update(validation_events=validation, final_training=training)
        # The streaming hash uses iter_rows(); direct __iter__ signals an eager
        # list/tuple conversion or Counter path, neither of which is permitted.
        with patch.object(EventRows, "__iter__", side_effect=AssertionError("eager event iteration")):
            block = R01Block(**kw)
            self.assertIs(block.events, validation)
            self.assertIs(block.past, training)
            self.assertEqual(block.design_sha, ordinary.design_sha)
            self.assertEqual(block.validation.info, ordinary.validation.info)
            got_trials = validate(block, disk_holder)
            self.assertEqual(reads, [])
            for left, right in zip(expected_trials, got_trials):
                self.assertEqual([r["metrics"] for r in left["trials"]],
                                 [r["metrics"] for r in right["trials"]])
                self.assertTrue(all(r["status"] == "OK" for r in right["trials"]))
            got_outcomes = outcomes(block, disk_holder)
            self.assertEqual(reads, ["control"])
            for left, right in zip(expected_outcomes, got_outcomes):
                self.assertEqual(left["window"], right["window"])
                self.assertEqual(left["repeats"], right["repeats"])
            got_analysis = block.analyze(got_outcomes, GO)
            # The two real validation runs have different measured seconds;
            # their freeze/outcome receipts must retain those distinct bindings.
            receipt_fields = {"freeze", "outcomes_sha"}
            self.assertEqual({key: value for key, value in got_analysis.items() if key not in receipt_fields},
                             {key: value for key, value in expected_analysis.items() if key not in receipt_fields})
            self.assertEqual(got_analysis["freeze"], digest(disk_holder["lock"]))
            self.assertEqual(got_analysis["outcomes_sha"], digest(sorted(got_outcomes, key=lambda row: row["key"][2])))
            self.assertIs(block._truth_memory[("control", digest(disk_holder["lock"]))], truth)
            with patch.object(executor_core, "fit", side_effect=AssertionError("retrained")), \
                 patch.object(EventRows, "catalog", side_effect=AssertionError("rebuilt completed catalog")):
                self.assertEqual(outcomes(block, disk_holder), got_outcomes)
            self.assertEqual(reads, ["control"])

    def test_predictions_continue_and_completed_cache_never_rebuilds_catalog(self):
        events = self.rows("past", PAST, 3)
        params = dict(k=1, rank=1, alpha=1., reg=.1, steps=1, lr=.01, max_bytes=2**20, seed=3)
        path = self.root / "predictions.sqlite"
        def stop_after_row():
            if not path.exists():
                return False
            with sqlite3.connect(path) as db:
                return db.execute("select count(*) from predictions").fetchone()[0] >= 1
        with self.assertRaises(InterruptedError):
            executor_core.predict_catalog(path, events, 3, "MostPopular", params, 2,
                                          stop_after_row, max_bytes=BUDGET)
        with sqlite3.connect(path) as db:
            before = db.execute("select * from predictions where pos=0").fetchone()
        got = executor_core.predict_catalog(path, events, 3, "MostPopular", params, 2, GO, max_bytes=BUDGET)
        expected = executor_core.predict_catalog(self.root / "list.sqlite", PAST, 3,
            "MostPopular", params, 2, GO)
        self.assertEqual(got, expected)
        with sqlite3.connect(path) as db:
            self.assertEqual(db.execute("select * from predictions where pos=0").fetchone(), before)
        with patch.object(EventRows, "catalog", side_effect=AssertionError("rebuilt completed catalog")):
            self.assertEqual(executor_core.predict_catalog(path, events, 3, "MostPopular", params,
                             2, lambda: True, max_bytes=BUDGET), got)

    def test_temporal_route_observes_full_order_duplicate_and_negative_contacts(self):
        records = PAST + [(2, 1, 1, 0), (1, 1, 1, 1), (2, 99, 77, 0)]
        events = self.rows("recent", records, 3)
        params = dict(quantile=.6, timestamp_rule="latest_contact", quantile_rule="linear",
                      max_bytes=2**20, seed=3)
        expected = executor_core.predict_catalog(self.root / "recent_list.sqlite", records, 3,
            "RecentPop", params, 3, GO)
        got = executor_core.predict_catalog(self.root / "recent_disk.sqlite", events, 3,
            "RecentPop", params, 3, GO, max_bytes=BUDGET)
        self.assertEqual(got, expected)
        self.assertEqual(len(events), len(records))
        self.assertEqual(streaming_digest(events), digest(records))

    def test_resource_limits_mixed_storage_and_changed_source_fail_closed(self):
        events = self.rows("bounded", PAST + VALID, 5)
        holder = {}
        kw = arguments(self.root / "mixed", holder, lambda rid: TRUTH)
        kw["validation_events"] = events
        with self.assertRaisesRegex(RuntimeError, "R01_MIXED_STORAGE"):
            R01Block(**kw)
        kw["final_training"] = events
        kw["resources"]["max_events"] = len(PAST)
        with self.assertRaisesRegex(RuntimeError, "R01_EVENT_LIMIT"):
            R01Block(**kw)
        past = events.window(None, 3)
        params = dict(k=1, rank=1, alpha=1., reg=.1, steps=1, lr=.01, max_bytes=2**20, seed=3)
        with self.assertRaisesRegex(RuntimeError, "EVENT_CATALOG_MEMORY"):
            executor_core.predict_catalog(self.root / "tiny.sqlite", past, 3, "MostPopular",
                                          params, 2, GO, max_bytes=1)
        with self.assertRaises(InterruptedError):
            executor_core.predict_catalog(self.root / "stopped.sqlite", past, 3, "MostPopular",
                                          params, 2, lambda: True, max_bytes=BUDGET)
        with events.path.open("ab") as target:
            target.write(b"changed fixture")
        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_CHANGED"):
            executor_core.predict_catalog(self.root / "changed.sqlite", past, 3, "MostPopular",
                                          params, 2, GO, max_bytes=BUDGET)

    def test_completed_validation_refuses_changed_backing_source(self):
        events = self.rows("validation_guard", PAST + VALID, 5)
        holder = {}
        kw = arguments(self.root / "guarded_block", holder, lambda rid: TRUTH)
        kw.update(validation_events=events, final_training=events)
        block = R01Block(**kw)
        split = block.prepare("control", GO)
        grid = block.grids["MostPopular"]
        record = block.validate_trial_set("control", ["R01", "CONTROL", "MostPopular"], grid, split, GO)
        self.assertEqual(record["trials"][0]["status"], "OK")
        with events.path.open("ab") as target:
            target.write(b"changed after completed trial")
        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_CHANGED"):
            block.validate_trial_set("control", ["R01", "CONTROL", "MostPopular"], grid, split, GO)

    def test_read_cancellation_is_independent_of_sealed_fit_denial(self):
        events = self.rows("read_stop", PAST, 3)
        params = dict(k=1, rank=1, alpha=1., reg=.1, steps=1, lr=.01, max_bytes=2**20, seed=3)
        path = self.root / "read_stop_predictions.sqlite"
        calls = 0
        def pause_during_stream():
            nonlocal calls
            calls += 1
            return calls >= 20
        with patch.object(EventRows, "catalog", side_effect=AssertionError("fit preparation before hash")), \
             self.assertRaises(InterruptedError):
            executor_core.predict_catalog(path, events, 3, "MostPopular", params, 2, GO,
                                          max_bytes=BUDGET, read_stop=pause_during_stream)
        self.assertFalse(path.exists())
        got = executor_core.predict_catalog(path, events, 3, "MostPopular", params, 2, GO,
                                            max_bytes=BUDGET, read_stop=GO)
        with patch.object(EventRows, "catalog", side_effect=AssertionError("sealed cache rebuilt")):
            self.assertEqual(executor_core.predict_catalog(path, events, 3, "MostPopular", params,
                2, lambda: True, max_bytes=BUDGET, read_stop=GO), got)
            with self.assertRaises(InterruptedError):
                executor_core.predict_catalog(path, events, 3, "MostPopular", params,
                    2, lambda: True, max_bytes=BUDGET, read_stop=lambda: True)

    def test_existing_design_rejects_replaced_inputs_and_validation_settings(self):
        events = self.rows("bound_inputs", PAST + VALID, 5)
        replacement = self.rows("replacement_inputs", PAST + VALID[:-1], 5)
        holder = {}
        kw = arguments(self.root / "bound_block", holder, lambda rid: TRUTH)
        kw.update(validation_events=events, final_training=events)
        block = R01Block(**kw)
        original_design = block.design_sha
        for owner, attribute, value in ((block, "past", replacement),
                (block, "events", replacement),
                (block.validation, "train", replacement.window(None, 3)),
                (block.validation, "k", block.validation.k + 1)):
            original = getattr(owner, attribute)
            setattr(owner, attribute, value)
            try:
                with self.assertRaisesRegex(RuntimeError, "R01_CHANGED_INPUTS"):
                    block.prepare("control", GO)
                self.assertEqual(block.design_sha, original_design)
            finally:
                setattr(owner, attribute, original)
        self.assertEqual(block.prepare("control", GO)["r01_design"], original_design)

    def test_accepted_truth_cache_cannot_be_substituted_between_outcomes(self):
        events = self.rows("truth_guard_inputs", PAST + VALID, 5)
        original = self.rows("truth_guard_original", TRUTH, 7, 5)
        replacement = self.rows("truth_guard_replacement", TRUTH[1:], 7, 5)
        holder, reads = {}, []
        kw = arguments(self.root / "truth_guard_block", holder,
                       lambda rid: reads.append(rid) or original)
        kw.update(validation_events=events, final_training=events)
        block = R01Block(**kw)
        validate(block, holder)
        freeze = digest(holder["lock"])
        first, second = holder["lock"]["choices"][:2]
        baseline = block.evaluate("control", first["key"], first["config"], freeze, GO)
        self.assertEqual(baseline["repeats"][0]["metrics"]["eligible"], 5)
        block._truth_memory[("control", freeze)] = replacement
        for choice in (second, first):
            with self.assertRaisesRegex(RuntimeError, "R01_CHANGED_TRUTH_CACHE"):
                block.evaluate("control", choice["key"], choice["config"], freeze, GO)
        block._truth_memory[("control", freeze)] = original
        result = block.evaluate("control", second["key"], second["config"], freeze, GO)
        self.assertEqual(result["repeats"][0]["metrics"]["eligible"], 5)
        self.assertEqual(reads, ["control"])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *remainder], verbosity=2)
