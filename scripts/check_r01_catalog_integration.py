"""Exercise the new real catalog routes through R01 prediction and block contracts.

Every number here belongs to a tiny control fixture. No experiment parameters,
method qualification, data download or scientific release are registered.
"""
import argparse
import builtins
from contextlib import closing
import copy
import importlib
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--dependency-path", action="append", default=[])
parser.add_argument("--include-neural", action="store_true")
options, remainder = parser.parse_known_args()
sys.path[:0] = [str(Path(p).resolve()) for p in options.dependency_path]
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")]

import numpy as np
import executor_core
import r01_adapters as registry
from r01_block import R01Block, SUPPORTED_METHODS, digest
from ranking_core import prepare
from check_r01_block import PAST, VALID, TRUTH, arguments, validate, outcomes, reference_metrics
from check_r01_graph_adapters import CONFIGS as GRAPH_PARAMS, loop_weights, loop_scores
from check_r01_cluster_adapters import scalar_clustering, scalar_scores
from check_r01_temporal_adapters import reference as temporal_reference

GO = lambda: False
CLUSTER = dict(clusters=2, n_init=2, steps=50, tolerance=1e-8, max_bytes=8 * 2**20)
PARAMS = dict(GRAPH_PARAMS)
PARAMS.update({"KMeans-Pop": dict(CLUSTER), "KMeans-UserKNN": dict(CLUSTER, k=2),
    "RecentPop": dict(quantile=0.6, timestamp_rule="latest_contact", quantile_rule="linear", max_bytes=2**20)})
TRAIN = PAST + [(2, 1, 77, 0)]  # Historical catalog item without positive training edges.
APPROVED_MODULES = {"Two-Tower": "r01_two_tower", "SGL": "r01_sgl", "IRGAN": "r01_irgan"}


def approved_parameters(method):
    """Use isolated tiny control recipes; no scientific parameter registration."""
    return importlib.import_module("check_" + APPROVED_MODULES[method]).control_parameters()


def reference(rows, method, params, k, seed):
    users, items, x, history = prepare(rows, 5)
    values = x.toarray()  # Independent tiny oracle only.
    if method in GRAPH_PARAMS:
        scores = loop_scores(values, loop_weights(method, values, params))
    elif method.startswith("KMeans"):
        labels, _, _ = scalar_clustering(values, seed=seed, clusters=params["clusters"],
            n_init=params["n_init"], steps=params["steps"])
        scores = scalar_scores(values, labels, method, params.get("k"))
    else:
        scores = np.tile(temporal_reference(rows, params["quantile"]), (len(users), 1))
    result = []
    for row, user in enumerate(users):
        available = set(range(len(items))) - set(history[row].indices)
        order = sorted(available, key=lambda item: (-float(scores[row, item]), items[item]))[:k]
        result.append([user, [items[item] for item in order]])
    return result


class CatalogIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r01_catalog_controls_", dir=ROOT / "logs")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_static_scope_lazy_optional_import_and_explicit_parameters(self):
        import json
        scope = json.loads((ROOT / "checked/scope.json").read_text())
        expected = {row["method"] for row in scope["cells"] if row["task"] == "R01"}
        self.assertEqual(expected - SUPPORTED_METHODS, set())
        self.assertFalse(SUPPORTED_METHODS - expected)
        self.assertEqual(len(SUPPORTED_METHODS), 26)
        program = """import builtins,sys
from pathlib import Path
sys.path.insert(0,str(Path('MAG_REAL/scripts').resolve()))
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise AssertionError('optional Torch imported during registry metadata load')
    return original(name,*args,**kwargs)
builtins.__import__=checked
import r01_adapters as r
assert len(r.METHODS)==15
assert r.all_source_files()
assert 'torch' not in sys.modules
print('PASS: full registry metadata without importing Torch')
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=ROOT, check=True)
        for method, params in PARAMS.items():
            registry.validate_parameters(method, params)
            with self.subTest(method=method), self.assertRaises(RuntimeError):
                registry.validate_parameters(method, dict(params, unexpected=1))

    @unittest.skipUnless(options.include_neural, "pass --include-neural with the pinned CPU test dependencies")
    def test_approved_three_routes_full_catalog_mask_and_cache(self):
        users, items, matrix, history = prepare(TRAIN, 3)
        for method, name in APPROVED_MODULES.items():
            with self.subTest(method=method):
                params = approved_parameters(method)
                module = importlib.import_module(name)
                score = module.fit(method, matrix, seed=3, stop=GO, **params)
                expected = []
                for row, user in enumerate(users):
                    values = score(row)
                    self.assertEqual(values.shape, (len(items),))
                    self.assertTrue(np.isfinite(values).all())
                    available = set(range(len(items))) - set(history[row].indices)
                    ranked = sorted(available, key=lambda item: (-float(values[item]), items[item]))[:3]
                    expected.append([user, [items[item] for item in ranked]])
                path = self.root / (name + ".sqlite")
                got = executor_core.predict_catalog(path, TRAIN, 3, method, dict(params, seed=3), 3, GO)
                self.assertEqual(got, expected)
                with patch.object(registry, "fit", side_effect=AssertionError("completed cache must not retrain")):
                    self.assertEqual(executor_core.predict_catalog(path, TRAIN, 3, method,
                        dict(params, seed=3), 3, lambda: True), got)

    @unittest.skipUnless(options.include_neural, "pass --include-neural with the pinned CPU test dependencies")
    def test_approved_three_methods_validation_freeze_predictions_truth_and_analysis(self):
        from r01_event_store import create
        holder, reads = {}, []
        rows = create(self.root / "approved_events.sqlite", PAST + VALID, end=5,
            max_events=100, max_users=20, max_items=20, stop=GO,
            identity={"purpose": "synthetic approved-variant integration"})
        truth = create(self.root / "approved_truth.sqlite", TRUTH, start=5, end=7,
            max_events=100, max_users=20, max_items=20, stop=GO,
            identity={"purpose": "synthetic private evaluation labels"})
        kw = arguments(self.root / "approved_block", holder, lambda rid: reads.append(rid) or truth)
        kw.update(validation_events=rows, final_training=rows)
        kw["grids"] = {method: {"tiny-control": approved_parameters(method)} for method in APPROVED_MODULES}
        kw["validation_seeds"] = {method: 3 for method in APPROVED_MODULES}
        kw["final_seeds"] = {method: [7] for method in APPROVED_MODULES}
        kw["analysis"] = dict(baseline="Two-Tower", contrasts=["SGL", "IRGAN"], alpha=.05, draws=20, seed=5)
        block = R01Block(**kw)
        records = validate(block, holder)
        self.assertEqual(reads, [])
        self.assertTrue(all(trial["status"] == "OK" for record in records for trial in record["trials"]))
        result = outcomes(block, holder)
        self.assertEqual(reads, ["control"])
        self.assertEqual({row["key"][2] for row in result}, set(APPROVED_MODULES))
        analysis = block.analyze(result, GO)
        self.assertEqual(analysis["users"], 5)
        self.assertEqual(set(analysis["quality"]), set(APPROVED_MODULES))

    def test_seven_new_classical_routes_match_independent_catalog_oracles(self):
        for method, params in PARAMS.items():
            with self.subTest(method=method):
                path = self.root / (str(len(list(self.root.iterdir()))) + ".sqlite")
                got = executor_core.predict_catalog(path, TRAIN, 3, method, dict(params, seed=3), 3, GO)
                self.assertEqual(got, reference(TRAIN, method, params, 3, 3))
                with patch.object(registry, "fit", side_effect=AssertionError("completed cache must not retrain")):
                    again = executor_core.predict_catalog(path, TRAIN, 3, method, dict(params, seed=3), 3, GO)
                self.assertEqual(again, got)

    def test_source_pins_and_interrupted_predictions_preserve_earlier_rows(self):
        method, params = "AsymKNN", dict(PARAMS["AsymKNN"], seed=3)
        path = self.root / "partial.sqlite"
        def stop_after_row():
            if not path.exists():
                return False
            with closing(sqlite3.connect(path)) as db:
                return db.execute("select count(*) from predictions").fetchone()[0] >= 1
        with self.assertRaises(InterruptedError):
            executor_core.predict_catalog(path, TRAIN, 3, method, params, 3, stop_after_row)
        with closing(sqlite3.connect(path)) as db:
            before = db.execute("select * from predictions order by pos").fetchall()
        self.assertEqual(len(before), 1)
        got = executor_core.predict_catalog(path, TRAIN, 3, method, params, 3, GO)
        self.assertEqual(got, reference(TRAIN, method, PARAMS[method], 3, 3))
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("select * from predictions where pos=0").fetchall(), before)
        read_bytes = Path.read_bytes
        def changed(file):
            data = read_bytes(file)
            return data + b"\n# controlled source-binding mutation\n" if file.name == "r01_graph_adapters.py" else data
        with patch.object(Path, "read_bytes", changed), self.assertRaisesRegex(RuntimeError, "CHANGED_REQUEST"):
            executor_core.predict_catalog(path, TRAIN, 3, method, params, 3, GO)

    def test_real_block_validation_freeze_predictions_truth_and_analysis(self):
        holder, reads = {}, []
        def truth(rid):
            reads.append(rid)
            return TRUTH
        args = arguments(self.root, holder, truth)
        args.update(validation_events=TRAIN + VALID, final_training=TRAIN + VALID)
        args["grids"] = {"MostPopular": args["grids"]["MostPopular"],
                         **{method: {"fixture": copy.deepcopy(params)} for method, params in PARAMS.items()}}
        args["validation_seeds"] = {method: 3 for method in args["grids"]}
        args["final_seeds"] = {method: [7] for method in args["grids"]}
        args["analysis"]["contrasts"] = list(PARAMS)
        block = R01Block(**args)
        records = validate(block, holder)
        self.assertFalse(reads)
        self.assertTrue(all(row["trials"][0]["status"] == "OK" for row in records))
        values = outcomes(block, holder)
        self.assertEqual(reads, ["control"])
        for value in values:
            method = value["key"][2]
            if method in PARAMS:
                pred = reference(TRAIN + VALID, method, PARAMS[method], 2, 7)
                self.assertEqual(value["repeats"][0]["predictions"], digest(pred))
                metrics = reference_metrics(pred, TRAIN + VALID, TRUTH, 2)
                for name, expected in metrics.items():
                    self.assertAlmostEqual(value["repeats"][0]["metrics"][name], expected)
        analysis = block.analyze(values, GO)
        self.assertTrue(analysis)
        self.assertEqual(block.analyze(values, GO), analysis)
        from full_study_approval import REVIEWED_RELEASE_SHA256
        self.assertIsNone(REVIEWED_RELEASE_SHA256)

    @unittest.skipUnless(options.include_neural, "neural integration requires the explicitly supplied isolated dependency path")
    def test_neural_routes_real_fit_catalog_mask_and_cached_replay(self):
        from check_r01_neural_adapters import fixture_parameters
        for method in ("MultiDAE", "MultiVAE", "LightGCN"):
            params = fixture_parameters(method)
            params.update(epochs=1)
            registry.validate_parameters(method, params)
            path = self.root / (method + ".sqlite")
            with self.subTest(method=method), patch.object(registry, "fit", wraps=registry.fit) as dispatch:
                got = executor_core.predict_catalog(path, TRAIN, 3, method, dict(params, seed=3), 3, GO)
                self.assertEqual(dispatch.call_count, 1)
            users, items, _, history = prepare(TRAIN, 3)
            self.assertEqual([u for u, _ in got], users)
            for index, (_, ranked) in enumerate(got):
                self.assertEqual(len(ranked), min(3, len(items) - history[index].nnz))
                self.assertEqual(len(set(ranked)), len(ranked))
                self.assertFalse(set(ranked) & {items[j] for j in history[index].indices})
            with patch.object(registry, "fit", side_effect=AssertionError("completed cache must not retrain")):
                self.assertEqual(executor_core.predict_catalog(path, TRAIN, 3, method,
                    dict(params, seed=3), 3, GO), got)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *remainder])
