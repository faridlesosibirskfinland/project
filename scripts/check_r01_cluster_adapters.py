"""Synthetic controls for full-CSR cluster adapters, not a scientific run.

Run with scripts/log_task.sh. Every numerical setting below is a test fixture;
none registers a research grid, a budget, or QUALIFIED admission.
"""

import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))

import numpy as np
from scipy import sparse
from graph_core import clustered as component_clustering, score as component_score
import r01_cluster_adapters as adapter


GO = lambda: False
PARAMS = dict(clusters=5, n_init=1, steps=100, tolerance=1e-8, max_bytes=8 * 2**20)


def separated():
    """Five groups with shared and private items, plus a cold catalog item."""
    x = np.zeros((20, 27))
    x[:, 0] = 1
    for group in range(5):
        x[4 * group:4 * group + 4, 1 + 3 * group:4 + 3 * group] = 1
        x[4 * group + 1:4 * group + 3, 16 + 2 * group] = 1
        x[4 * group + 3, 17 + 2 * group] = 1
    return x


def scalar_clustering(x, *, seed, clusters, n_init, steps):
    """Independent direct squared-distance/mean implementation for small data."""
    rng = np.random.default_rng(seed)
    n, m = x.shape

    def distances(centers):
        return [[sum((float(x[u, j]) - float(center[j])) ** 2 for j in range(m))
                 for center in centers] for u in range(n)]

    def assign(centers):
        d = distances(centers)
        labels = [min(range(len(centers)), key=lambda g: (d[u][g], g)) for u in range(n)]
        return labels, sum(d[u][labels[u]] for u in range(n))

    winner = None
    for _ in range(n_init):
        centers = [x[int(rng.integers(n))].tolist()]
        while len(centers) < clusters:
            nearest = [min(row) for row in distances(centers)]
            total = sum(nearest)
            if not total:
                break
            centers.append(x[int(rng.choice(n, p=np.array(nearest) / total))].tolist())
        labels, _ = assign(centers)
        for _ in range(steps):
            groups = sorted(set(labels))
            compact = [groups.index(g) for g in labels]
            means = []
            for group in groups:
                members = [u for u in range(n) if labels[u] == group]
                means.append([sum(float(x[u, j]) for u in members) / len(members)
                              for j in range(m)])
            labels, objective = assign(means)
            if labels == compact:
                candidate = (np.array(labels), np.array(means), objective)
                if winner is None or objective < winner[2]:
                    winner = candidate
                break
        else:
            raise RuntimeError("reference did not converge")
    return winner


def scalar_scores(x, labels, method, k=None):
    """Direct registered formula, including self exclusion and stable ties."""
    result = np.zeros_like(x)
    for user in range(len(x)):
        peers = [v for v in range(len(x)) if v != user and labels[v] == labels[user]]
        if method == "KMeans-Pop":
            for item in range(x.shape[1]):
                result[user, item] = sum(float(x[v, item]) for v in peers)
            continue
        norm_u = math.sqrt(sum(float(v) ** 2 for v in x[user]))
        weighted = []
        for peer in peers:
            norm_v = math.sqrt(sum(float(v) ** 2 for v in x[peer]))
            weight = (sum((float(a) / norm_u) * (float(b) / norm_v)
                          for a, b in zip(x[user], x[peer])) if norm_u and norm_v else 0)
            weighted.append((weight, peer))
        weighted.sort(key=lambda pair: (-pair[0], pair[1]))
        for item in range(x.shape[1]):
            result[user, item] = sum(weight * float(x[peer, item]) for weight, peer in weighted[:k])
    return result


class ClusterAdapters(unittest.TestCase):
    def test_explicit_parameter_input_and_user_contracts(self):
        self.assertEqual(adapter.METHODS, {"KMeans-Pop", "KMeans-UserKNN"})
        for method in adapter.METHODS:
            params = dict(PARAMS, **({"k": 3} if method.endswith("UserKNN") else {}))
            adapter.validate_parameters(method, params)
            for key in params:
                missing = dict(params)
                missing.pop(key)
                with self.subTest(method=method, missing=key), self.assertRaisesRegex(
                        RuntimeError, "EXPLICIT_CLUSTER_PARAMETERS"):
                    adapter.validate_parameters(method, missing)
            for key, bad in (("clusters", True), ("n_init", 0), ("steps", 1.5),
                             ("max_bytes", -1), ("tolerance", float("nan")),
                             ("tolerance", -1), ("tolerance", True)):
                with self.subTest(method=method, bad=(key, bad)), self.assertRaisesRegex(
                        RuntimeError, "CLUSTER_PARAMETERS"):
                    adapter.validate_parameters(method, dict(params, **{key: bad}))
            with self.assertRaisesRegex(RuntimeError, "EXPLICIT_CLUSTER_PARAMETERS"):
                adapter.validate_parameters(method, dict(params, seed=17))
        with self.assertRaisesRegex(RuntimeError, "CLUSTER_METHOD"):
            adapter.validate_parameters("KMeans", PARAMS)
        x = sparse.csr_matrix(separated())
        for value in (separated(), sparse.csr_matrix((2, 4)), sparse.csc_matrix(x)):
            with self.assertRaisesRegex(RuntimeError, "CLUSTER_CSR"):
                adapter.fit("KMeans-Pop", value, seed=17, stop=GO, **PARAMS)
        for bad in (0.5, float("nan"), 1 + 1j):
            invalid = x.astype(complex if isinstance(bad, complex) else float)
            invalid.data[0] = bad
            with self.assertRaisesRegex(RuntimeError, "CLUSTER_BINARY"):
                adapter.fit("KMeans-Pop", invalid, seed=17, stop=GO, **PARAMS)
        duplicate = sparse.csr_matrix(([1., 1.], [0, 0], [0, 2]), shape=(1, 2))
        with self.assertRaisesRegex(RuntimeError, "CLUSTER_BINARY"):
            adapter.fit("KMeans-Pop", duplicate, seed=17, stop=GO, **PARAMS)
        fitted = adapter.fit("KMeans-Pop", x, seed=17, stop=GO, **PARAMS)
        for user in (-1, x.shape[0], True, np.int64(0)):
            with self.assertRaisesRegex(RuntimeError, "CLUSTER_USER"):
                fitted(user)

    def test_registered_graph_component_and_independent_scalar_predictions(self):
        x = separated()
        csr = sparse.csr_matrix(x)
        before = (csr.data.tobytes(), csr.indices.tobytes(), csr.indptr.tobytes())
        for seed in (17, 42):
            labels, centers, trace = adapter.clustering(csr, seed=seed, stop=GO, **PARAMS)
            old_labels, old_centers, old_trace = component_clustering(x, 5, seed, limit=100)
            np.testing.assert_array_equal(labels, old_labels)
            np.testing.assert_allclose(centers.toarray(), old_centers, atol=1e-14, rtol=1e-14)
            np.testing.assert_allclose(trace, old_trace, atol=1e-12, rtol=1e-12)
            reference = scalar_clustering(x, seed=seed, clusters=5, n_init=1, steps=100)
            np.testing.assert_array_equal(labels, reference[0])
            np.testing.assert_allclose(centers.toarray(), reference[1], atol=1e-14, rtol=1e-14)
            for method in adapter.METHODS:
                params = dict(PARAMS, **({"k": 2} if method.endswith("UserKNN") else {}))
                fitted = adapter.fit(method, csr, seed=seed, stop=GO, **params)
                actual = np.stack([fitted(u) for u in range(len(x))])
                np.testing.assert_allclose(actual, component_score(method, x, seed=seed, k=2),
                                           atol=1e-13, rtol=1e-13)
                np.testing.assert_allclose(actual, scalar_scores(x, labels, method, k=2),
                                           atol=1e-13, rtol=1e-13)
                self.assertTrue((actual[:, -1] == 0).all())
        self.assertEqual(before, (csr.data.tobytes(), csr.indices.tobytes(), csr.indptr.tobytes()))

    def test_restarts_determinism_fixed_points_and_objective(self):
        x = separated()
        params = dict(PARAMS, n_init=4)
        actual = adapter.clustering(sparse.csr_matrix(x), seed=29, stop=GO, **params)
        again = adapter.clustering(sparse.csr_matrix(x), seed=29, stop=GO, **params)
        reference = scalar_clustering(x, seed=29, clusters=5, n_init=4, steps=100)
        np.testing.assert_array_equal(actual[0], again[0])
        self.assertEqual(actual[1].data.tobytes(), again[1].data.tobytes())
        self.assertEqual(actual[2], again[2])
        np.testing.assert_array_equal(actual[0], reference[0])
        np.testing.assert_allclose(actual[1].toarray(), reference[1], atol=1e-14, rtol=1e-14)
        dense_centers = actual[1].toarray()
        distances = ((x[:, None, :] - dense_centers[None, :, :]) ** 2).sum(2)
        np.testing.assert_array_equal(actual[0], distances.argmin(1))
        for group in np.unique(actual[0]):
            np.testing.assert_allclose(dense_centers[group], x[actual[0] == group].mean(0))
        self.assertTrue((np.diff(actual[2]) <= params["tolerance"]).all())
        self.assertAlmostEqual(float(distances[np.arange(len(x)), actual[0]].sum()), reference[2])
        first = adapter.clustering(sparse.csr_matrix(x), seed=29, stop=GO, **PARAMS)
        first_cost = float(((x - first[1].toarray()[first[0]]) ** 2).sum())
        self.assertLessEqual(reference[2], first_cost + 1e-12)
        # A local-optimum counterexample: ignoring the additional restarts
        # would return a strictly worse fixed point on this reproducible input.
        tricky = (np.random.default_rng(411).random((28, 9)) < 0.35).astype(float)
        p = dict(PARAMS, clusters=3)
        first = adapter.clustering(sparse.csr_matrix(tricky), seed=17, stop=GO, **p)
        chosen = adapter.clustering(sparse.csr_matrix(tricky), seed=17, stop=GO, **dict(p, n_init=4))
        independent = scalar_clustering(tricky, seed=17, clusters=3, n_init=4, steps=100)
        first_cost = float(((tricky - first[1].toarray()[first[0]]) ** 2).sum())
        chosen_cost = float(((tricky - chosen[1].toarray()[chosen[0]]) ** 2).sum())
        self.assertLess(chosen_cost, first_cost - 1.)
        np.testing.assert_array_equal(chosen[0], independent[0])
        self.assertAlmostEqual(chosen_cost, independent[2])
        # All restarts attain zero SSE; the first center-index order must win.
        exact = sparse.csr_matrix([[1., 0], [0., 1], [1., 0], [0., 1]])
        p = dict(PARAMS, clusters=2)
        initial = adapter.clustering(exact, seed=17, stop=GO, **p)
        tied = adapter.clustering(exact, seed=17, stop=GO, **dict(p, n_init=4))
        np.testing.assert_array_equal(initial[0], tied[0])
        np.testing.assert_array_equal(initial[1].toarray(), tied[1].toarray())

    def test_self_exclusion_neighbor_ties_empty_rows_and_correct_scores(self):
        x = np.array([[1., 1, 0, 0, 0], [1., 0, 1, 0, 0],
                      [1., 0, 0, 1, 0], [0., 0, 0, 0, 0]])
        params = dict(PARAMS, clusters=1)
        pop = adapter.fit("KMeans-Pop", sparse.csr_matrix(x), seed=0, stop=GO, **params)
        knn = adapter.fit("KMeans-UserKNN", sparse.csr_matrix(x), seed=0, stop=GO, k=1, **params)
        np.testing.assert_array_equal(pop(0), [2., 0, 1, 1, 0])
        np.testing.assert_allclose(knn(0), [0.5, 0, 0.5, 0, 0], atol=1e-15, rtol=1e-15)
        np.testing.assert_array_equal(knn(3), np.zeros(5))
        # Index 1 wins the equal cosine tie for user 0; self must never use k.
        self.assertEqual(int(knn(0)[2] > 0), 1)
        self.assertEqual(float(knn(0)[3]), 0)
        # User row order is an explicit tie rule, not a permutation-invariance
        # claim. Swapping the two equally similar peers swaps the selected item.
        permuted = adapter.fit("KMeans-UserKNN", sparse.csr_matrix(x[[0, 2, 1, 3]]),
                               seed=0, stop=GO, k=1, **params)
        np.testing.assert_allclose(permuted(0), [0.5, 0, 0, 0.5, 0], atol=1e-15, rtol=1e-15)
        for method in adapter.METHODS:
            one = sparse.csr_matrix([[1., 0, 1.]])
            p = dict(params, clusters=20, **({"k": 20} if method.endswith("UserKNN") else {}))
            score = adapter.fit(method, one, seed=5, stop=GO, **p)
            np.testing.assert_array_equal(score(0), [0., 0, 0])

    def test_duplicate_vectors_empty_center_removal_and_no_false_convergence(self):
        x = sparse.csr_matrix(np.ones((9, 3)))
        labels, centers, trace = adapter.clustering(x, seed=17, stop=GO, **dict(PARAMS, clusters=20))
        np.testing.assert_array_equal(labels, np.zeros(9, dtype=int))
        self.assertEqual(centers.shape, (1, 3))
        self.assertEqual(trace, [0.])
        # Explicitly enter the empty-group path. Duplicate candidate centers
        # assign all rows to the first index, and no division by zero is allowed.
        with patch.object(adapter, "_initial_centers", return_value=x[:3].copy()):
            labels, centers, _ = adapter.clustering(x, seed=17, stop=GO, **PARAMS)
        self.assertEqual(centers.shape, (1, 3))
        np.testing.assert_array_equal(labels, np.zeros(9, dtype=int))
        messy = sparse.csr_matrix((np.random.default_rng(59).random((50, 12)) < 0.3).astype(float))
        for tolerance in (0., 1e30):
            with self.subTest(tolerance=tolerance), self.assertRaisesRegex(RuntimeError, "LLOYD_NOT_CONVERGED"):
                adapter.clustering(messy, seed=17, stop=GO,
                                   **dict(PARAMS, steps=1, tolerance=tolerance))

    def test_full_sparse_input_and_catalog_without_dense_pair_tables(self):
        n, m = 5001, 8003
        x = sparse.csr_matrix((np.ones(n + 1),
                               (np.r_[np.arange(n), n - 1], np.r_[np.zeros(n, dtype=int), m - 1])),
                              shape=(n, m))
        original = sparse.csr_matrix.toarray

        def guarded(matrix, *args, **kwargs):
            self.assertNotIn(matrix.shape, ((n, m), (n, n)), "dense full user table")
            return original(matrix, *args, **kwargs)

        with patch.object(sparse.csr_matrix, "toarray", guarded):
            pop = adapter.fit("KMeans-Pop", x, seed=17, stop=GO, **dict(PARAMS, clusters=1))
            actual = pop(0)
            self.assertEqual(actual.shape, (m,))
            self.assertEqual(actual[0], n - 1)
            self.assertEqual(actual[-1], 1.)  # Last source row/item is retained.
            self.assertEqual(pop(n - 1)[-1], 0.)  # Its self contribution is removed.
            knn = adapter.fit("KMeans-UserKNN", x, seed=17, stop=GO, k=n,
                              **dict(PARAMS, clusters=1))
            self.assertAlmostEqual(knn(0)[-1], 1 / math.sqrt(2))
            self.assertEqual(knn(n - 1).shape, (m,))

    def test_preflight_stop_and_order_independent_predictions(self):
        x = sparse.csr_matrix(separated())
        with patch.object(sparse.csr_matrix, "__matmul__", side_effect=AssertionError("guard came too late")):
            with self.assertRaisesRegex(RuntimeError, "CLUSTER_MEMORY"):
                adapter.fit("KMeans-Pop", x, seed=17, stop=GO, **dict(PARAMS, max_bytes=1))
        with self.assertRaises(InterruptedError):
            adapter.clustering(x, seed=17, stop=lambda: True, **PARAMS)
        calls = 0

        def interrupted():
            nonlocal calls
            calls += 1
            return calls >= 9

        with self.assertRaises(InterruptedError):
            adapter.fit("KMeans-Pop", x, seed=17, stop=interrupted, **PARAMS)
        flag = [False]
        for method in adapter.METHODS:
            p = dict(PARAMS, **({"k": 3} if method.endswith("UserKNN") else {}))
            fitted = adapter.fit(method, x, seed=17, stop=lambda: flag[0], **p)
            expected = [fitted(u).tobytes() for u in range(x.shape[0])]
            for user in reversed(range(x.shape[0])):
                self.assertEqual(expected[user], fitted(user).tobytes())
            flag[0] = True
            with self.assertRaises(InterruptedError):
                fitted(0)
            flag[0] = False
            self.assertEqual(expected[0], fitted(0).tobytes())


if __name__ == "__main__":
    print("PURPOSE: Full-CSR KMeans-Pop/UserKNN numerical and allocation controls; synthetic data only", flush=True)
    unittest.main(verbosity=2)
