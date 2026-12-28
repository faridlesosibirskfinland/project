"""Independent numerical/control fixtures for the four R01 graph adapters.

Run with scripts/log_task.sh. These parameters are test inputs, not study grids.
No dataset experiment, benchmark, qualification or scientific admission occurs.
"""

import math
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
import numpy as np
from scipy import sparse
import graph_core
import r01_graph_adapters as adapter


GO = lambda: False
COMMON = dict(block_items=2, max_bytes=32 * 2**20)
CONFIGS = {
    "P3α": dict(COMMON, alpha=0.8),
    "RP3β": dict(COMMON, alpha=0.8, beta=0.45),
    "AsymKNN": dict(COMMON, alpha=0.3, k=2),
    "ItemKNN-BM25": dict(COMMON, k1=1.2, b=0.75, k=2),
}


def fixture():
    return np.array([[1, 1, 0, 0, 0, 1, 0],
                     [1, 0, 1, 0, 0, 0, 0],
                     [1, 0, 0, 1, 1, 0, 0],
                     [0, 1, 1, 0, 1, 0, 0],
                     [1, 1, 0, 0, 0, 0, 0],
                     [0, 0, 1, 1, 0, 0, 0],
                     [1, 0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0, 0]], dtype=float)


def loop_weights(method, x, params):
    """Set/path definitions, scalar math and Python sorting; no sparse product."""
    n, m = x.shape
    users = [{u for u in range(n) if x[u, item]} for item in range(m)]
    items = [{item for item in range(m) if x[u, item]} for u in range(n)]
    result = np.zeros((m, m))
    if method == "ItemKNN-BM25":
        # An independently simplified expression: binary TF length factors
        # cancel in cosine. Compare to actual unsimplified production weighting.
        q = [math.log((m + 1) / (len(items[u]) + 0.5)) ** 2 for u in range(n)]
        length = [math.sqrt(math.fsum(q[u] for u in row)) for row in users]
    for source in range(m):
        for target in range(m):
            if source == target or not users[source] or not users[target]:
                continue
            shared = sorted(users[source] & users[target])
            if method in ("P3α", "RP3β"):
                value = math.fsum((1 / (len(users[source]) * len(items[u]))) ** params["alpha"]
                                  for u in shared)
                if method == "RP3β":
                    value /= len(users[target]) ** params["beta"]
            elif method == "AsymKNN":
                value = len(shared) / (len(users[source]) ** params["alpha"]
                                       * len(users[target]) ** (1 - params["alpha"]))
            else:
                value = math.fsum(q[u] for u in shared) / (length[source] * length[target])
            result[source, target] = value
        if "k" in params:
            order = sorted(range(m), key=lambda target: (-result[source, target], target))
            for target in order[params["k"]:]:
                result[source, target] = 0
    return result


def loop_scores(x, weights):
    return np.array([[math.fsum(weights[item, target] for item in range(x.shape[1]) if x[user, item])
                      for target in range(x.shape[1])] for user in range(x.shape[0])])


def actual(method, x, params=None, seed=17):
    source = sparse.csr_matrix(x)
    score = adapter.fit(method, source, seed=seed, stop=GO, **(params or CONFIGS[method]))
    return np.stack([score(user) for user in range(source.shape[0])])


class GraphAdapters(unittest.TestCase):
    def test_explicit_parameters_and_strict_inputs(self):
        self.assertEqual(adapter.METHODS, set(CONFIGS))
        for method, params in CONFIGS.items():
            adapter.validate_parameters(method, params)
            for key in params:
                missing = dict(params)
                missing.pop(key)
                with self.subTest(method=method, missing=key), self.assertRaisesRegex(RuntimeError, "EXPLICIT_GRAPH"):
                    adapter.validate_parameters(method, missing)
            with self.assertRaisesRegex(RuntimeError, "EXPLICIT_GRAPH"):
                adapter.validate_parameters(method, dict(params, seed=17))
            for key, bad in (("block_items", True), ("block_items", 0), ("max_bytes", 1.0)):
                with self.subTest(method=method, bad=key), self.assertRaisesRegex(RuntimeError, "GRAPH_PARAMETERS"):
                    adapter.validate_parameters(method, dict(params, **{key: bad}))
        for method, key, bad in (("P3α", "alpha", 0), ("P3α", "alpha", float("inf")),
                                 ("P3α", "alpha", 10**999), ("RP3β", "beta", -0.1),
                                 ("AsymKNN", "alpha", 1.01), ("AsymKNN", "k", 1.0),
                                 ("ItemKNN-BM25", "k1", 0), ("ItemKNN-BM25", "b", -0.1),
                                 ("ItemKNN-BM25", "k1", float("nan"))):
            with self.subTest(method=method, bad=bad), self.assertRaisesRegex(RuntimeError, "GRAPH_PARAMETERS"):
                adapter.validate_parameters(method, dict(CONFIGS[method], **{key: bad}))
        x = sparse.csr_matrix(fixture())
        with self.assertRaises(TypeError):
            adapter.fit("P3α", x, stop=GO, **CONFIGS["P3α"])
        with self.assertRaisesRegex(RuntimeError, "GRAPH_SEED_STOP"):
            adapter.fit("P3α", x, seed=True, stop=GO, **CONFIGS["P3α"])
        bad_inputs = [fixture(), x.tocsc(), sparse.csr_matrix((2, 3)),
                      sparse.csr_matrix([[1, -1]]), sparse.csr_matrix([[1, np.nan]]),
                      sparse.csr_matrix([[1, 0.5]]), sparse.csr_matrix([[1 + 1j]]),
                      sparse.csr_matrix(([1.0, 0.0], [0, 1], [0, 2]), shape=(1, 2)),
                      sparse.csr_matrix(([0.5, 0.5], [0, 0], [0, 2]), shape=(1, 2))]
        if np.finfo(np.longdouble).eps < np.finfo(np.float64).eps:
            precise = np.longdouble(1) + 2 * np.finfo(np.longdouble).eps
            self.assertNotEqual(precise, 1)
            self.assertEqual(float(precise), 1)
            bad_inputs.append(sparse.csr_matrix(np.array([[precise]], dtype=np.longdouble)))
        for bad in bad_inputs:
            with self.subTest(shape=bad.shape), self.assertRaisesRegex(RuntimeError, "GRAPH_BINARY_CSR"):
                adapter.fit("P3α", bad, seed=17, stop=GO, **CONFIGS["P3α"])

    def test_walks_hand_rational_values_path_oracle_and_beta_zero(self):
        x = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0]])
        p3 = actual("P3α", x, dict(COMMON, alpha=1))
        np.testing.assert_allclose(p3[0], list(map(float, [Fraction(1, 4), Fraction(1, 6),
                                                          Fraction(5, 12), Fraction(1, 6)])), rtol=0, atol=1e-15)
        rp3 = actual("RP3β", x, dict(COMMON, alpha=1, beta=1))
        np.testing.assert_allclose(rp3[0], list(map(float, [Fraction(1, 12), Fraction(1, 12),
                                                           Fraction(5, 24), Fraction(1, 6)])), rtol=0, atol=1e-15)
        for alpha in (0.25, 0.8, 1, 1.3):
            for beta in (0, 0.45, 1):
                params = dict(COMMON, alpha=alpha, beta=beta)
                got = actual("RP3β", fixture(), params)
                want = loop_scores(fixture(), loop_weights("RP3β", fixture(), params))
                np.testing.assert_allclose(got, want, rtol=2e-14, atol=1e-15)
                if beta == 0:
                    np.testing.assert_array_equal(got, actual("P3α", fixture(), dict(COMMON, alpha=alpha)))
        # The paper's initial user->item probability only changes an unseen
        # item's score by user_degree**(-alpha), not its within-user ordering.
        self.assertAlmostEqual(p3[0, 2] / 2, float(Fraction(5, 24)), places=14)
        self.assertAlmostEqual(p3[0, 3] / 2, float(Fraction(1, 12)), places=14)
        wrong_source_penalty = loop_weights("P3α", x, dict(alpha=1)) / np.maximum(1, x.sum(0))[:, None]
        self.assertFalse(np.allclose(rp3, loop_scores(x, wrong_source_penalty)))

    def test_asymmetric_source_orientation_and_neighbor_ties(self):
        x = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1], [1, 0, 0, 0]])
        for alpha in (0, 0.3, 0.5, 1):
            params = dict(COMMON, alpha=alpha, k=1)
            weight = loop_weights("AsymKNN", x, params)
            got = actual("AsymKNN", x, params)
            np.testing.assert_allclose(got, loop_scores(x, weight), rtol=1e-14, atol=1e-15)
            self.assertFalse(np.allclose(got, loop_scores(x, weight.T)))
        tie_x = np.vstack([np.ones((1, 4)), np.eye(4)])
        got = actual("AsymKNN", tie_x, dict(COMMON, alpha=0.5, k=1))
        want = np.array([[0, .5, 0, 0], [.5, 0, 0, 0], [.5, 0, 0, 0], [.5, 0, 0, 0]])
        np.testing.assert_allclose(got[1:], want, rtol=0, atol=1e-15)
        # alpha endpoints are conditional co-occurrence denominators.
        all_links = dict(COMMON, alpha=0, k=99)
        np.testing.assert_allclose(actual("AsymKNN", x, all_links),
                                   loop_scores(x, loop_weights("AsymKNN", x, all_links)), atol=1e-15)

    def test_bm25_weighted_cosine_cancellation_and_nonidentity_to_implicit(self):
        x = fixture()
        baseline = None
        for k1, b in ((0.1, 0), (1.2, .75), (20, 1), (1e300, 1), (1e-300, 0)):
            params = dict(COMMON, k1=k1, b=b, k=99)
            got = actual("ItemKNN-BM25", x, params)
            want = loop_scores(x, loop_weights("ItemKNN-BM25", x, params))
            np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15)
            if baseline is not None:
                np.testing.assert_allclose(got, baseline, rtol=1e-14, atol=1e-15)
            baseline = got
        # Independent implementation of the author's different BM25 weighting:
        # idf=log(items)-log(1+user_degree), TF length weighting, no row cosine.
        n, m = x.shape
        weighted = np.zeros((m, n))
        for item in range(m):
            length = sum(x[:, item])
            for user in range(n):
                if x[user, item]:
                    weighted[item, user] = (2.2 / (1 + 1.2 * (.25 + .75 * length / x.sum(0).mean()))
                                             * math.log(m / (1 + sum(x[user]))))
        original = np.array([[0 if i == j else math.fsum(weighted[i] * weighted[j])
                              for j in range(m)] for i in range(m)])
        self.assertFalse(np.allclose(baseline, loop_scores(x, original)))
        tie_x = np.vstack([np.ones((1, 4)), np.eye(4)])
        got = actual("ItemKNN-BM25", tie_x, dict(COMMON, k1=1.2, b=.75, k=1))
        self.assertEqual([list(np.flatnonzero(row)) for row in got[1:]], [[1], [0], [0], [0]])

    def test_registered_legacy_reduction_and_block_seed_invariance(self):
        x = fixture()
        # Full neighbors avoid treating platform-roundoff near a top-k cutoff as
        # a different scientific formula. Direction/ties have dedicated controls.
        for method, config in CONFIGS.items():
            params = dict(config)
            if "k" in params:
                params["k"] = x.shape[1] + 2
            reference = graph_core.score(method, x, k=x.shape[1] + 2)
            got = actual(method, x, params)
            np.testing.assert_allclose(got, reference, rtol=1e-14, atol=1e-15)
            for block_items in (1, 3, 100):
                changed = actual(method, x, dict(params, block_items=block_items), seed=987)
                np.testing.assert_array_equal(got, changed)
            np.testing.assert_array_equal(got[-1], np.zeros(x.shape[1]))
            np.testing.assert_array_equal(got[:, -1], np.zeros(x.shape[0]))

    def test_full_catalog_sparse_execution_immutable_input_and_scores(self):
        rows, columns = [], []
        for user in range(616):
            rows.extend([user, user])
            columns.extend([user % 131, (user + 17) % 131])
        rows.extend([617, 617, 618])
        columns.extend([138, 139, 138])
        x = sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(619, 141))
        # Unsort one row on purpose; caller buffers and flags must stay intact.
        x.indices[:2] = x.indices[:2][::-1]
        x.has_sorted_indices = False
        before = (x.data.tobytes(), x.indices.tobytes(), x.indptr.tobytes())
        for method, config in CONFIGS.items():
            with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("dense conversion")):
                score = adapter.fit(method, x, seed=17, stop=GO, **config)
                row = score(618)
                self.assertEqual(row.shape, (141,))
                self.assertGreater(row[139], 0)
                self.assertEqual(row[140], 0)
                np.testing.assert_array_equal(score(616), np.zeros(141))
            row[:] = -9
            self.assertGreater(score(618)[139], 0)
            self.assertEqual(before, (x.data.tobytes(), x.indices.tobytes(), x.indptr.tobytes()))
            self.assertFalse(x.has_sorted_indices)
            for bad_user in (True, -1, 619, 1.0):
                with self.assertRaisesRegex(RuntimeError, "GRAPH_USER"):
                    score(bad_user)

    def test_memory_preflight_retained_growth_and_stop(self):
        x = sparse.csr_matrix(fixture())
        with patch.object(adapter, "_operators", side_effect=AssertionError("allocation before guard")):
            with self.assertRaisesRegex(RuntimeError, "GRAPH_MEMORY"):
                adapter.fit("P3α", x, seed=17, stop=GO, **dict(CONFIGS["P3α"], max_bytes=1))
        dense_links = sparse.vstack([sparse.csr_matrix(np.ones((1, 256))), sparse.eye(256)], format="csr")
        finished = []
        real_finish = adapter._finish_block

        def finish(*args, **kwargs):
            result = real_finish(*args, **kwargs)
            finished.append(args[2])
            return result

        with patch.object(adapter, "_finish_block", finish), self.assertRaisesRegex(RuntimeError, "GRAPH_MEMORY"):
            adapter.fit("P3α", dense_links, seed=17, stop=GO,
                        alpha=.8, block_items=1, max_bytes=250000)
        self.assertGreater(len(finished), 1)
        self.assertLess(len(finished), 256)
        with self.assertRaises(InterruptedError):
            adapter.fit("P3α", x, seed=17, stop=lambda: True, **CONFIGS["P3α"])
        cancel = [False]

        def finish_and_cancel(*args, **kwargs):
            result = real_finish(*args, **kwargs)
            cancel[0] = True
            return result

        with patch.object(adapter, "_finish_block", finish_and_cancel), self.assertRaises(InterruptedError):
            adapter.fit("P3α", x, seed=17, stop=lambda: cancel[0], **CONFIGS["P3α"])
        cancel[0] = False
        score = adapter.fit("P3α", x, seed=17, stop=lambda: cancel[0], **CONFIGS["P3α"])
        cancel[0] = True
        with self.assertRaises(InterruptedError):
            score(0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
