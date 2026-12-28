"""Synthetic numerical controls for R01Block. This is not a scientific series.

Run from the repository root through scripts/log_task.sh on Ubuntu. All numbers
below belong only to tiny control fixtures and are not production defaults.
"""

import copy
import math
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / name) for name in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts")]

import numpy as np
import executor_core
import r01_block
import validation_core
from r01_block import R01Block, SUPPORTED_METHODS, digest


PAST = [
    (1, 1, 1, 1), (2, 1, 5, 0), (1, 2, 2, 1), (1, 2, 3, 1),
    (1, 3, 2, 1), (1, 4, 4, 1), (1, 5, 5, 1), (1, 5, 3, 1),
    (1, 6, 6, 1),
]
VALID = [(3, 1, 3, 1), (3, 2, 4, 1), (3, 3, 1, 1), (3, 4, 3, 1), (4, 5, 2, 1)]
TRUTH = [
    (5, 1, 2, 1), (5, 2, 5, 1), (5, 3, 3, 1), (5, 4, 2, 1), (5, 5, 4, 1),
    (5, 1, 99, 1), (5, 99, 1, 1), (6, 2, 2, 1), (6, 3, 4, 0),
]
METHODS = ("MostPopular", "ItemKNN", "EASE")
GO = lambda: False


def reference_predictions(events, method, params, k):
    """Independent dense control equations, with explicit stable identifier ties."""
    users = sorted({u for _, u, _, positive in events if positive})
    items = sorted({i for _, _, i, _ in events})
    history = {u: {i for _, v, i, _ in events if v == u} for u in users}
    positives = {(u, i) for _, u, i, p in events if p}
    matrix = np.array([[float((u, i) in positives) for i in items] for u in users])
    if method == "MostPopular":
        scores = np.tile(matrix.sum(axis=0), (len(users), 1))
    elif method == "EASE":
        precision = np.linalg.inv(matrix.T @ matrix + params["reg"] * np.eye(len(items)))
        weights = -precision / np.diag(precision)
        np.fill_diagonal(weights, 0)
        scores = matrix @ weights
    else:
        weights = np.zeros((len(items), len(items)))
        for i in range(len(items)):
            candidates = []
            for j in range(len(items)):
                if i == j:
                    continue
                product = float(matrix[:, i] @ matrix[:, j])
                if product:
                    cosine = product / math.sqrt(float(matrix[:, i].sum() * matrix[:, j].sum()))
                    candidates.append((j, cosine))
            for j, cosine in sorted(candidates, key=lambda x: (-x[1], items[x[0]]))[:params["k"]]:
                weights[i, j] = cosine
        scores = matrix @ weights.T
    output = []
    for row, user in enumerate(users):
        eligible = [j for j, item in enumerate(items) if item not in history[user]]
        ranked = sorted(eligible, key=lambda j: (-float(scores[row, j]), items[j]))[:k]
        output.append([user, [items[j] for j in ranked]])
    return output


def reference_metrics(predictions, training, truth, k):
    catalog = {i for _, _, i, _ in training}
    scores = []
    for user, ranked in predictions:
        seen = {i for _, u, i, _ in training if u == user}
        labels = {i for _, u, i, p in truth if u == user and p and i in catalog and i not in seen}
        if not labels:
            continue
        hits = [position for position, item in enumerate(ranked, 1) if item in labels]
        ideal = sum(1 / math.log2(j + 1) for j in range(1, min(k, len(labels)) + 1))
        scores.append((sum(1 / math.log2(j + 1) for j in hits) / ideal, len(hits) / len(labels)))
    return dict(ndcg=sum(x for x, _ in scores) / len(scores),
                recall=sum(x for _, x in scores) / len(scores),
                eligible=len(scores), excluded=len(predictions) - len(scores))


def arguments(root, holder, reader):
    base = dict(k=1, rank=1, alpha=1.0, reg=0.1, steps=1, lr=0.01, max_bytes=2**20)
    return dict(
        root=root, profile="CONTROL", validation_events=PAST + VALID,
        validation_cut=3, validation_end=5, final_training=PAST + VALID,
        final_cut=5, final_end=7, k=2, signature="synthetic-r01-control",
        plan_sha=digest(["synthetic-control-only"]),
        expected_truth_sha=digest(TRUTH),
        grids={
            "MostPopular": {"fixed": dict(base)},
            "ItemKNN": {"one": dict(base), "two": dict(base, k=2)},
            "EASE": {"low": dict(base), "high": dict(base, reg=10.0)},
        },
        validation_seeds={m: 3 for m in METHODS},
        final_seeds={"MostPopular": [7], "ItemKNN": [11, 13], "EASE": [19]},
        analysis=dict(baseline="MostPopular", contrasts=["ItemKNN", "EASE"],
                      alpha=0.05, draws=100, seed=5),
        resources=dict(max_events=100, max_users=20, max_items=20, max_seconds=20.0, max_bytes=16 * 2**20),
        read_freeze=lambda rid: holder["lock"], read_truth=reader,
    )


def validate(block, holder, rid="control"):
    split = block.prepare(rid, GO)
    records = []
    for method, grid in block.grids.items():
        records.append(block.validate_trial_set(rid, ["R01", "CONTROL", method], grid, split, GO))
    choices = []
    for record in records:
        good = [trial for trial in record["trials"] if trial["status"] == "OK"]
        best = max(trial["value"] for trial in good)
        selected = next(trial for trial in good if trial["value"] == best)
        choices.append(dict(key=record["key"], config=selected["config"],
                            validation=digest(record), params_sha=selected["params_sha"]))
    holder["lock"] = dict(plan=block.plan_sha, code=block.signature, choices=choices)
    return records


def outcomes(block, holder, rid="control"):
    lock = holder["lock"]
    return [block.evaluate(rid, c["key"], c["config"], digest(lock), GO) for c in lock["choices"]]


class R01BlockChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.holder = {}
        self.reads = []
        self.kw = arguments(self.root, self.holder, self.reader)

    def tearDown(self):
        self.tmp.cleanup()

    def reader(self, rid):
        self.reads.append(rid)
        return TRUTH

    def test_numeric_full_block_and_barrier(self):
        block = R01Block(**self.kw)
        records = validate(block, self.holder)
        self.assertFalse(self.reads)
        for record in records:
            method = record["key"][2]
            for trial in record["trials"]:
                params = block.grids[method][trial["config"]]
                prediction = reference_predictions(PAST, method, params, 2)
                metric = reference_metrics(prediction, PAST, VALID, 2)
                for field, value in metric.items():
                    self.assertAlmostEqual(trial["metrics"][field], value, places=12)
                self.assertEqual(trial["params_sha"], digest(params))
                self.assertEqual(trial["validation_params_sha"], digest(dict(params, seed=3)))
        expected = {(m, seed) for m in METHODS for seed in block.final_seeds[m]}
        finished = set()
        original = r01_block.predict_catalog

        def observed(path, events, cut, method, params, k, stop, *, max_bytes=None, read_stop=None):
            self.assertEqual(max_bytes, self.kw["resources"]["max_bytes"])
            self.assertTrue(callable(read_stop))
            result = original(path, events, cut, method, params, k, stop,
                              max_bytes=max_bytes, read_stop=read_stop)
            finished.add((method, params["seed"]))
            return result

        def private(rid):
            self.assertEqual(finished, expected)
            store, _ = block._session(rid)
            self.assertEqual(len(store.get("prediction_set")["outputs"]), len(expected))
            return self.reader(rid)

        block.read_truth = private
        with patch.object(r01_block, "predict_catalog", observed):
            results = outcomes(block, self.holder)
        self.assertEqual(self.reads, ["control"])
        for result in results:
            method = result["key"][2]
            params = block.grids[method][result["config"]]
            expected_predictions = reference_predictions(PAST + VALID, method, params, 2)
            metric = reference_metrics(expected_predictions, PAST + VALID, TRUTH, 2)
            for repeat in result["repeats"]:
                self.assertEqual(repeat["predictions"], digest(expected_predictions))
                for field, value in metric.items():
                    self.assertAlmostEqual(repeat["metrics"][field], value, places=12)
                self.assertEqual(len(repeat["units"]), 5)
                self.assertEqual(repeat["metrics"]["excluded"], 1)
        popular = results[0]["repeats"][0]["metrics"]["ndcg"]
        self.assertAlmostEqual(popular, (3 + 2 / math.log2(3)) / 5, places=12)
        analysis = block.analyze(results, GO)
        self.assertEqual(analysis["users"], 5)
        for method in ("ItemKNN", "EASE"):
            self.assertAlmostEqual(analysis["vs_baseline"][method]["difference"],
                                   analysis["quality"][method]["ndcg"] - popular, places=12)
        self.assertEqual(analysis, block.analyze(results, GO))
        restored = R01Block(**self.kw)
        with patch.object(executor_core, "fit", side_effect=AssertionError("unexpected refit")):
            self.assertEqual(outcomes(restored, self.holder), results)
            self.assertEqual(restored.analyze(results, GO), analysis)
        self.assertEqual(self.reads, ["control"])

    def test_explicit_settings_and_windows(self):
        for field in ("k", "validation_cut", "final_cut", "analysis", "resources", "final_seeds", "expected_truth_sha"):
            args = dict(self.kw)
            del args[field]
            with self.subTest(missing=field), self.assertRaises(TypeError):
                R01Block(**args)
        mutations = [
            dict(k=0), dict(k=True), dict(final_cut=4), dict(validation_end=3),
            dict(final_end=float("inf")), dict(signature=""), dict(plan_sha="bad"),
            dict(expected_truth_sha="bad"),
            dict(validation_events=PAST + VALID + [(5, 1, 2, 1)]),
            dict(final_training=PAST), dict(final_training=PAST + VALID + [(5, 1, 2, 1)]),
            dict(validation_events=[(1, "mixed", 1, 1)] + PAST + VALID,
                 final_training=[(1, "mixed", 1, 1)] + PAST + VALID),
            dict(resources=dict(self.kw["resources"], max_events=1)),
            dict(resources=dict(self.kw["resources"], max_users=1)),
            dict(resources=dict(self.kw["resources"], max_seconds=0)),
            dict(resources={"max_events": 100}),
            dict(analysis=dict(self.kw["analysis"], baseline="absent")),
            dict(analysis=dict(self.kw["analysis"], alpha=0)),
            dict(analysis=dict(self.kw["analysis"], draws=True)),
            dict(validation_seeds={}),
            dict(final_seeds=dict(self.kw["final_seeds"], EASE=[1, 1])),
            dict(final_seeds=dict(self.kw["final_seeds"], EASE=[True])),
            dict(grids={"RecentPop": {"one": {}}}),
            dict(grids={"MostPopular": {"one": {"rank": 1}}}),
        ]
        for change in mutations:
            with self.subTest(fields=sorted(change)), self.assertRaises((RuntimeError, ValueError)):
                R01Block(**dict(self.kw, **change))
        self.assertTrue(set(METHODS) <= SUPPORTED_METHODS)
        self.assertFalse(self.reads)

    def test_boolean_readers_and_failed_candidate(self):
        self.kw["validation_events"] = [(t, u, i, bool(p)) for t, u, i, p in PAST + VALID]
        self.kw["final_training"] = copy.deepcopy(self.kw["validation_events"])
        self.kw["read_truth"] = lambda rid: [(t, u, i, bool(p)) for t, u, i, p in TRUTH]
        self.kw["grids"]["EASE"]["low"]["max_bytes"] = 1
        block = R01Block(**self.kw)
        self.assertTrue(all(type(r[3]) is int for r in block.events))
        records = validate(block, self.holder)
        ease = next(r for r in records if r["key"][2] == "EASE")
        self.assertEqual([r["status"] for r in ease["trials"]], ["FAILED", "OK"])
        self.assertEqual(ease["trials"][0]["error_code"], "EASE_MEMORY")
        self.assertNotIn("value", ease["trials"][0])
        self.assertEqual(self.holder["lock"]["choices"][-1]["config"], "high")
        results = outcomes(block, self.holder)
        self.assertEqual(block.analyze(results, GO)["users"], 5)
        bad = dict(self.kw, validation_events=[(t, u, i, float(p)) for t, u, i, p in PAST + VALID])
        with self.assertRaisesRegex(RuntimeError, "ROW_WINDOW"):
            R01Block(**bad)

    def test_timeout_receipts_and_no_successful_selection(self):
        block = R01Block(**self.kw)
        split = block.prepare("control", GO)
        key = ["R01", "CONTROL", "EASE"]
        with patch.object(block.validation, "validate_trial_set", side_effect=TimeoutError("CONTROL_TIMEOUT")):
            record = block.validate_trial_set("control", key, block.grids["EASE"], split, GO)
        self.assertEqual([r["status"] for r in record["trials"]], ["TIMEOUT", "TIMEOUT"])
        self.assertTrue(all("value" not in trial and trial["seconds"] >= 0 for trial in record["trials"]))
        choices = []
        for method in METHODS:
            result = block.validate_trial_set("control", ["R01", "CONTROL", method],
                                              block.grids[method], split, GO)
            good = [t for t in result["trials"] if t["status"] == "OK"]
            chosen = max(good, key=lambda t: t["value"]) if good else result["trials"][0]
            choices.append(dict(key=result["key"], config=chosen["config"],
                                validation=digest(result), params_sha=chosen["params_sha"]))
        self.holder["lock"] = dict(plan=block.plan_sha, code=block.signature, choices=choices)
        with self.assertRaisesRegex(RuntimeError, "NO_VALID_TRIAL"):
            outcomes(block, self.holder)
        self.assertFalse(self.reads)

    def test_freeze_selection_hashes_and_coverage(self):
        block = R01Block(**self.kw)
        key = ["R01", "CONTROL", "MostPopular"]
        with self.assertRaisesRegex(RuntimeError, "VALIDATION_INCOMPLETE"):
            block.evaluate("control", key, "fixed", "missing", GO)
        split = block.prepare("control", GO)
        with self.assertRaisesRegex(RuntimeError, "VALIDATION_REQUEST"):
            block.validate_trial_set("control", key, block.grids[key[2]], dict(split, pool="other"), GO)
        bad_grid = copy.deepcopy(block.grids[key[2]])
        bad_grid["fixed"]["rank"] = 2
        with self.assertRaisesRegex(RuntimeError, "VALIDATION_REQUEST"):
            block.validate_trial_set("control", key, bad_grid, split, GO)
        records = validate(block, self.holder)
        self.assertEqual(records[0], block.validate_trial_set(
            "control", key, block.grids[key[2]], split, GO))
        good = copy.deepcopy(self.holder["lock"])
        changes = []
        changed = copy.deepcopy(good); changed["choices"] = changed["choices"][:-1]; changes.append(changed)
        changed = copy.deepcopy(good); changed["choices"][0]["params_sha"] = "other"; changes.append(changed)
        changed = copy.deepcopy(good); changed["choices"][0]["validation"] = "other"; changes.append(changed)
        changed = copy.deepcopy(good); changed["choices"][0]["config"] = "absent"; changes.append(changed)
        changed = copy.deepcopy(good); changed["code"] = "other"; changes.append(changed)
        changed = copy.deepcopy(good); changed["plan"] = digest("other"); changes.append(changed)
        for changed in changes:
            self.holder["lock"] = changed
            with self.assertRaises(RuntimeError):
                block.evaluate("control", key, "fixed", digest(changed), GO)
        self.holder["lock"] = good
        with self.assertRaisesRegex(RuntimeError, "R01_FREEZE"):
            block.evaluate("control", key, "fixed", "other", GO)
        with self.assertRaisesRegex(RuntimeError, "R01_KEY"):
            block.evaluate("control", ["R01", "OTHER", key[2]], "fixed", digest(good), GO)
        self.assertFalse(self.reads)
        results = outcomes(block, self.holder)
        with self.assertRaisesRegex(RuntimeError, "AFTER_FREEZE"):
            block.validate_trial_set("control", key, block.grids[key[2]], split, GO)
        altered = copy.deepcopy(results); altered[0]["repeats"][0]["metrics"]["ndcg"] = 0
        with self.assertRaisesRegex(RuntimeError, "OUTCOME_RECEIPT"):
            block.analyze(altered, GO)
        with self.assertRaisesRegex(RuntimeError, "OUTCOMES"):
            block.analyze(results[:-1], GO)
        changed = R01Block(**dict(self.kw, k=3))
        with self.assertRaisesRegex(RuntimeError, "CHANGED_RECEIPT:design"):
            changed.prepare("control", GO)
        block.grids["MostPopular"]["fixed"]["rank"] = 2
        with self.assertRaisesRegex(RuntimeError, "CHANGED_DESIGN"):
            block.prepare("control", GO)

    def test_interruption_and_prediction_recovery(self):
        block = R01Block(**self.kw)
        validate(block, self.holder)
        original = r01_block.predict_catalog
        partial = []

        def interrupted(path, events, cut, method, params, k, stop, *, max_bytes=None, read_stop=None):
            if method == "ItemKNN":
                calls = 0

                def halt():
                    nonlocal calls
                    calls += 1
                    return stop() or calls >= 3

                partial.append(path)
                return original(path, events, cut, method, params, k, halt,
                                max_bytes=max_bytes, read_stop=read_stop)
            return original(path, events, cut, method, params, k, stop,
                            max_bytes=max_bytes, read_stop=read_stop)

        first = self.holder["lock"]["choices"][0]
        with patch.object(r01_block, "predict_catalog", interrupted), self.assertRaises(InterruptedError):
            block.evaluate("control", first["key"], first["config"], digest(self.holder["lock"]), GO)
        self.assertFalse(self.reads)
        with sqlite3.connect(partial[0]) as db:
            count = db.execute("select done from checkpoint where id=1").fetchone()[0]
        self.assertGreater(count, 0)
        self.assertLess(count, 6)
        fits = []
        real_fit = executor_core.fit

        def traced(method, *args, **kwargs):
            fits.append(method)
            return real_fit(method, *args, **kwargs)

        restored = R01Block(**self.kw)
        with patch.object(executor_core, "fit", traced):
            results = outcomes(restored, self.holder)
        self.assertNotIn("MostPopular", fits)
        self.assertIn("ItemKNN", fits)
        self.assertEqual(len(results), 3)
        self.assertEqual(self.reads, ["control"])
        self.assertEqual(restored.analyze(results, GO)["users"], 5)

    def test_sealed_prediction_corruption_never_retrains(self):
        block = R01Block(**self.kw)
        validate(block, self.holder)
        first = self.holder["lock"]["choices"][0]
        freeze = digest(self.holder["lock"])
        block.evaluate("control", first["key"], first["config"], freeze, GO)
        _, root = block._session("control")
        path = root / (digest(["control", ["R01", "CONTROL", "ItemKNN"], freeze, 11]) + ".sqlite")
        with sqlite3.connect(path) as db:
            db.execute("update predictions set checksum='corrupt' where pos=0")
        with patch.object(executor_core, "fit", side_effect=AssertionError("unexpected refit")):
            with self.assertRaisesRegex(RuntimeError, "CORRUPT_RESULT"):
                outcomes(R01Block(**self.kw), self.holder)
        self.assertEqual(self.reads, ["control"])

    def test_validation_checkpoint_corruption_stops_block(self):
        block = R01Block(**self.kw)
        split = block.prepare("control", GO)
        key = ["R01", "CONTROL", "ItemKNN"]
        original = validation_core.predict_catalog
        partial = []

        def interrupted(path, events, cut, method, params, k, stop, *, max_bytes=None, read_stop=None):
            calls = 0

            def halt():
                nonlocal calls
                calls += 1
                return stop() or calls >= 3

            partial.append(path)
            return original(path, events, cut, method, params, k, halt,
                            max_bytes=max_bytes, read_stop=read_stop)

        with patch.object(validation_core, "predict_catalog", interrupted), self.assertRaises(InterruptedError):
            block.validate_trial_set("control", key, block.grids[key[2]], split, GO)
        self.assertEqual(len(partial), 1)
        with sqlite3.connect(partial[0]) as db:
            self.assertGreater(db.execute("select done from checkpoint where id=1").fetchone()[0], 0)
            db.execute("update predictions set checksum='corrupt' where pos=0")
        with self.assertRaisesRegex(RuntimeError, "CORRUPT_RESULT"):
            block.validate_trial_set("control", key, block.grids[key[2]], split, GO)
        store, _ = block._session("control")
        self.assertIsNone(store.get("validation:ItemKNN"))
        self.assertIsNone(store.get("trial:" + digest(["ItemKNN", "one"])))
        self.assertIsNone(store.get("trial:" + digest(["ItemKNN", "two"])))
        self.assertFalse(self.reads)

    def test_truth_window_change_and_stop(self):
        block = R01Block(**self.kw)
        validate(block, self.holder)
        with self.assertRaises(InterruptedError):
            outcomes_stop = self.holder["lock"]["choices"][0]
            block.evaluate("control", outcomes_stop["key"], outcomes_stop["config"],
                           digest(self.holder["lock"]), lambda: True)
        self.assertFalse(self.reads)
        block.read_truth = lambda rid: [(4, 1, 2, 1)]
        with self.assertRaisesRegex(RuntimeError, "ROW_WINDOW"):
            outcomes(block, self.holder)
        block.read_truth = self.reader
        first = self.holder["lock"]["choices"][0]
        block.evaluate("control", first["key"], first["config"], digest(self.holder["lock"]), GO)
        changed = R01Block(**dict(self.kw, read_truth=lambda rid: TRUTH + [(6, 3, 5, 1)]))
        second = self.holder["lock"]["choices"][1]
        with self.assertRaisesRegex(RuntimeError, "TRUTH_HASH"):
            changed.evaluate("control", second["key"], second["config"], digest(self.holder["lock"]), GO)

    def test_first_truth_must_match_predeclared_hash(self):
        block = R01Block(**dict(self.kw, expected_truth_sha=digest("wrong source")))
        validate(block, self.holder)
        self.assertFalse(self.reads)
        with self.assertRaisesRegex(RuntimeError, "TRUTH_HASH"):
            outcomes(block, self.holder)
        store, _ = block._session("control")
        self.assertIsNotNone(store.get("prediction_set"))
        self.assertIsNone(store.get("truth"))
        self.assertTrue(all(store.get("outcome:" + method) is None for method in METHODS))
        self.assertEqual(self.reads, ["control"])


if __name__ == "__main__":
    print("PURPOSE: synthetic R01Block numerical, barrier, binding and recovery controls", flush=True)
    unittest.main(verbosity=2)
