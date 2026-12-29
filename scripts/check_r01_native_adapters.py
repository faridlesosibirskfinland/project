"""Focused synthetic controls for Random/SLIM R01 routes; no study or benchmark.

Run: bash scripts/log_task.sh r01_native python -I -X utf8 -B -u scripts/check_r01_native_adapters.py
All fixture parameters below are test inputs, never scientific defaults.
"""

import copy
import hashlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in
                ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")]
import numpy as np
from scipy import sparse
import executor_core
import r01_native_adapters as native
from factor_checks import slim as checked_slim
from r01_block import R01Block, SUPPORTED_METHODS, digest
from check_r01_block import PAST, VALID, TRUTH, arguments, validate, outcomes


PARAMS = dict(l1=0.1, l2=0.4, tolerance=1e-9, max_iter=5000, max_bytes=8 * 2**20)
GO = lambda: False


def binary():
    value = (np.random.default_rng(59).random((180, 12)) < 0.3).astype(float)
    value[:, -1] = 0  # Known historical item with no positive training signal.
    value[-1] = 0
    return value


def weights(scorer):
    return dict(zip(scorer.__code__.co_freevars,
                    (c.cell_contents for c in scorer.__closure__)))['w']


class NativeAdapters(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="r01_native_", dir=ROOT / "logs")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_explicit_schemas_reject_missing_extra_and_invalid_values(self):
        self.assertEqual(native.METHODS, {"Random", "SLIM"})
        self.assertTrue({"Random", "SLIM", "MostPopular", "ItemKNN", "UserKNN", "EASE",
                         "PureSVD", "iALS", "BPR-MF", "NeuMF", "RecVAE", "DiffRec", "NGCF"}
                        <= SUPPORTED_METHODS)
        native.validate_parameters("Random", {})
        native.validate_parameters("SLIM", PARAMS)
        for key in PARAMS:
            missing = dict(PARAMS)
            missing.pop(key)
            with self.subTest(missing=key), self.assertRaisesRegex(RuntimeError, "EXPLICIT_NATIVE_PARAMETERS"):
                native.validate_parameters("SLIM", missing)
        for key, bad in (("l1", -1), ("l2", 0), ("tolerance", float("nan")),
                         ("max_iter", True), ("max_bytes", 1.0)):
            with self.subTest(invalid=key), self.assertRaisesRegex(RuntimeError, "NATIVE_PARAMETERS"):
                native.validate_parameters("SLIM", dict(PARAMS, **{key: bad}))
        with self.assertRaisesRegex(RuntimeError, "EXPLICIT_NATIVE_PARAMETERS"):
            native.validate_parameters("Random", {"seed": 42})
        with self.assertRaisesRegex(RuntimeError, "NATIVE_METHOD"):
            native.validate_parameters("RecentPop", {})
        with self.assertRaises(TypeError):
            native.fit("Random", sparse.csr_matrix(binary()), stop=GO)

    def test_random_canonical_uniform_stream_and_call_order(self):
        x = sparse.csr_matrix(binary())
        old_state = np.random.get_state()
        score = native.fit("Random", x, seed=17, stop=GO)
        reference = np.random.default_rng(17).random(x.shape)
        for user in reversed(range(x.shape[0])):
            self.assertEqual(score(user).tobytes(), reference[user].tobytes())
        self.assertEqual(score(9).tobytes(), score(9).tobytes())
        self.assertFalse(np.array_equal(score(9), native.fit("Random", x, seed=29, stop=GO)(9)))
        new_state = np.random.get_state()
        self.assertEqual(old_state[0], new_state[0])
        np.testing.assert_array_equal(old_state[1], new_state[1])
        self.assertEqual(old_state[2:], new_state[2:])
        with self.assertRaisesRegex(RuntimeError, "NATIVE_USER"):
            score(True)

    def test_slim_matches_checked_solver_and_independent_kkt(self):
        x = binary()
        original = x.copy()
        score = native.fit("SLIM", sparse.csr_matrix(x), seed=17, stop=GO, **PARAMS)
        w = weights(score)
        reference, _ = checked_slim(x, l1=PARAMS["l1"], l2=PARAMS["l2"],
                                    tolerance=PARAMS["tolerance"], limit=PARAMS["max_iter"], stop=GO)
        self.assertEqual(w.tobytes(order="C"), reference.tobytes(order="C"))
        self.assertTrue(w.flags.c_contiguous)
        self.assertTrue(np.shares_memory(w, w.ravel()))
        self.assertTrue((w >= 0).all())
        self.assertTrue((np.diag(w) == 0).all())
        gram = x.T @ x
        gradient = gram @ w - gram + PARAMS["l2"] * w + PARAMS["l1"]
        np.fill_diagonal(gradient, 0)
        active = w > 0
        self.assertLessEqual(float(np.abs(gradient[active]).max()), 2 * PARAMS["tolerance"])
        self.assertGreaterEqual(float(gradient[~active].min()), -2 * PARAMS["tolerance"])
        np.testing.assert_array_equal(x, original)
        for user in (0, 7, len(x) - 1):
            expected = (sparse.csr_matrix(x)[user] @ reference)[0]
            self.assertEqual(score(user).tobytes(), expected.tobytes())
        repeat = native.fit("SLIM", sparse.csr_matrix(x), seed=29, stop=GO, **PARAMS)
        self.assertEqual(repeat(7).tobytes(), score(7).tobytes())

    def test_sparse_slim_same_cyclic_kkt_across_catalog(self):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            x = sparse.csr_matrix((rng.random((90, 500)) < .012).astype(float))
            params = dict(PARAMS, tolerance=1.e-8, max_iter=5000)
            csr = x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
            expected = native._slim_weights(x, dict(params, max_bytes=20000000), GO)
            with patch.object(sparse.csc_matrix, "toarray", side_effect=AssertionError("dense")):
                actual = native._slim_weights(x, dict(params, max_bytes=2000000), GO)
            self.assertTrue(sparse.issparse(actual))
            np.testing.assert_allclose(actual.toarray(), expected, rtol=1.e-12, atol=1.e-12)
            self.assertEqual(native._sparse_slim(x, dict(params, l1=100.), GO, csr).nnz, 0)

    def test_slim_csr_guard_no_truncation_and_no_false_convergence(self):
        x = sparse.csr_matrix(binary())
        original_toarray = sparse.csr_matrix.toarray

        def guarded(matrix, *args, **kwargs):
            self.assertNotEqual(matrix.shape, x.shape, "densified users by items")
            return original_toarray(matrix, *args, **kwargs)

        with patch.object(sparse.csr_matrix, "toarray", guarded):
            fitted = native.fit("SLIM", x, seed=17, stop=GO, **PARAMS)
        self.assertEqual(len(fitted(x.shape[0] - 1)), x.shape[1])
        with patch.object(sparse.csc_matrix, "__matmul__", side_effect=AssertionError("allocated before guard")):
            with self.assertRaisesRegex(RuntimeError, "SLIM_MEMORY"):
                native.fit("SLIM", x, seed=17, stop=GO, **dict(PARAMS, max_bytes=1))
        with self.assertRaisesRegex(RuntimeError, "SLIM_KKT"):
            native.fit("SLIM", x, seed=17, stop=GO, **dict(PARAMS, max_iter=1, tolerance=1e-15))
        with self.assertRaises(InterruptedError):
            native.fit("SLIM", x, seed=17, stop=lambda: True, **PARAMS)

    def test_prediction_resume_and_exact_request_binding(self):
        path = self.root / "random.sqlite"
        calls = 0

        def stop():
            nonlocal calls
            calls += 1
            return calls > 8

        with self.assertRaises(InterruptedError):
            executor_core.predict_catalog(path, PAST, 3, "Random", dict(seed=17), 2, stop)
        with sqlite3.connect(path) as db:
            first = db.execute("select done from checkpoint").fetchone()[0]
            self.assertGreater(first, 0)
        actual = executor_core.predict_catalog(path, PAST, 3, "Random", dict(seed=17), 2, GO)
        expected = executor_core.predict_catalog(self.root / "fresh.sqlite", PAST, 3, "Random", dict(seed=17), 2, GO)
        self.assertEqual(actual, expected)
        with patch.object(native, "fit", side_effect=AssertionError("retrains completed prediction")):
            self.assertEqual(executor_core.predict_catalog(path, PAST, 3, "Random", dict(seed=17), 2,
                                                           lambda: True), expected)
        with self.assertRaisesRegex(RuntimeError, "CHANGED_REQUEST"):
            executor_core.predict_catalog(path, PAST, 3, "Random", dict(seed=29), 2, GO)
        real_read = Path.read_bytes

        def changed_source(file):
            value = real_read(file)
            return value + b"\n# changed adapter\n" if file.name == "r01_native_adapters.py" else value

        with patch.object(Path, "read_bytes", changed_source), self.assertRaisesRegex(RuntimeError, "CHANGED_REQUEST"):
            executor_core.predict_catalog(path, PAST, 3, "Random", dict(seed=17), 2, GO)

    def test_real_block_validation_freeze_predictions_truth_and_analysis(self):
        holder, reads = {}, []

        def truth(rid):
            folders = list(self.root.glob("runs/*/predictions/*.sqlite"))
            self.assertEqual(len(folders), 4)
            for path in folders:
                with sqlite3.connect(path) as db:
                    self.assertEqual(db.execute("select done from checkpoint").fetchone()[0], 6)
            reads.append(rid)
            return TRUTH

        kw = arguments(self.root, holder, truth)
        kw.update(grids={"Random": {"fixed": {}}, "SLIM": {"registered": dict(PARAMS)}},
                  validation_seeds={"Random": 17, "SLIM": 17},
                  final_seeds={"Random": [17, 29], "SLIM": [17, 29]},
                  analysis=dict(baseline="Random", contrasts=["SLIM"], alpha=0.05, draws=100, seed=11))
        block = R01Block(**kw)
        self.assertIn("r01_native_adapters.py", block.design["sources"])
        reports = validate(block, holder)
        self.assertEqual([r["trials"][0]["status"] for r in reports], ["OK", "OK"])
        self.assertEqual(reads, [])
        results = outcomes(block, holder)
        self.assertEqual(reads, ["control"])
        self.assertEqual({r["key"][2] for r in results}, {"Random", "SLIM"})
        report = block.analyze(results, GO)
        self.assertEqual(set(report["quality"]), {"Random", "SLIM"})
        self.assertEqual(set(report["vs_baseline"]), {"SLIM"})
        with patch.object(native, "fit", side_effect=AssertionError("retrained completed block")):
            self.assertEqual(outcomes(block, holder), results)


if __name__ == "__main__":
    (ROOT / "logs").mkdir(exist_ok=True)
    print("PURPOSE: Random/SLIM R01 adapters; synthetic numerical and integration controls only", flush=True)
    unittest.main(verbosity=2)
