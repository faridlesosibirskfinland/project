"""Independent tiny SGL-ED controls; all numbers are fixtures, not study grids.

Use scripts/log_task.sh and optional repeated --dependency-path arguments.
Importing this file exposes control_parameters() without executing training.
"""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--dependency-path", action="append", default=[])
options, remainder = parser.parse_known_args()
sys.path[:0] = [str(Path(p).resolve()) for p in options.dependency_path]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))

import numpy as np
from scipy import sparse
from scipy.special import logsumexp
import torch
import r01_sgl as adapter

GO = lambda: False


def control_parameters():
    return dict(epochs=2, batch_size=5, learning_rate=0.004, optimizer="adam",
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, l2=0.01,
        dtype="float64", device="cpu", threads=1, max_bytes=64 * 2**20,
        catalog_policy="all_input_columns", rank=3, layers=2,
        layer_weights=[1/3, 1/3, 1/3], weight_init="xavier_uniform", init_gain=1.0,
        sampling="uniform_user_positive", negative_sampling="uniform_unobserved",
        samples_per_epoch="positive_edge_count", graph_augmentation="edge_dropout",
        edge_sampling="uniform_fixed_size_without_replacement", view_resampling="epoch",
        ssl_temperature=0.4, ssl_weight=0.2, ssl_ratio=0.35,
        ssl_normalization_epsilon=1e-12, ssl_groups="separate_users_items",
        ssl_direction="view1_to_view2", ssl_anchors="batch_occurrences",
        loss="bpr_plus_infonce", loss_reduction="sum",
        contrastive_anchor_chunk=2, contrastive_candidate_chunk=3)


def binary():
    return sparse.csr_matrix(np.array([
        [1, 1, 0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 1, 0, 0],
        [0, 0, 1, 0, 1, 1, 0],
    ], dtype=float))


def dense_graph(x):
    """Independent scalar graph construction; no adapter normalization calls."""
    n, m = x.shape
    result = np.zeros((n + m, n + m))
    row_degree = [0] * n
    column_degree = [0] * m
    pairs = []
    for user in range(n):
        for item in range(m):
            if x[user, item] != 0:
                pairs.append((user, item))
                row_degree[user] += 1
                column_degree[item] += 1
    for user, item in pairs:
        value = 1 / math.sqrt(row_degree[user] * column_degree[item])
        result[user, n + item] = value
        result[n + item, user] = value
    return result


def propagate(graph, initial, layers):
    terms = [initial.copy()]
    for _ in range(layers):
        terms.append(graph @ terms[-1])
    return np.stack(terms).mean(0)


def normalized(value, epsilon):
    return value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), epsilon)


def fixed_parameters(model):
    with torch.no_grad():
        for index, value in enumerate(model.parameters()):
            data = np.sin(np.arange(value.numel()) * 0.7 + index * 0.3) * 0.29 + 0.04
            value.copy_(torch.from_numpy(data.reshape(tuple(value.shape))))


def explicit_views(x):
    first, second = x.copy(), x.copy()
    first.data[[1, 5, 8]] = 0
    second.data[[0, 4, 9, 10]] = 0
    first.eliminate_zeros()
    second.eliminate_zeros()
    return first, second


def numpy_loss(model, x, views, batch, p):
    n, _ = x.shape
    initial = np.concatenate((model.users.detach().numpy(), model.items.detach().numpy()))
    original = propagate(dense_graph(x), initial, p["layers"])
    first, second = (normalized(propagate(dense_graph(view), initial, p["layers"]),
                                p["ssl_normalization_epsilon"]) for view in views)
    users, positives, negatives = (value.numpy() for value in batch)
    margins = np.sum(original[users] * (original[positives] - original[negatives]), axis=1)
    bpr = np.logaddexp(0, -margins).sum()
    l2 = sum((initial[index] ** 2).sum() for index in (users, positives, negatives)) / 2
    ssl = 0.0
    for anchor, group, offset in ((users, second[:n], 0), (positives, second[n:], n)):
        for index in anchor:
            logits = np.array([np.dot(first[index], key) for key in group]) / p["ssl_temperature"]
            ssl += logsumexp(logits) - logits[index - offset]
    return bpr + p["l2"] * l2 + p["ssl_weight"] * ssl, (bpr, l2, ssl)


class SGLControls(unittest.TestCase):
    def test_metadata_and_exact_mandatory_schema(self):
        code = """
import sys
from importlib.abc import MetaPathFinder
class NoTorch(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('EAGER_TORCH_IMPORT')
sys.meta_path.insert(0, NoTorch())
sys.path.insert(0, sys.argv[1])
import r01_sgl as a
assert a.METHODS == {'SGL'}
assert a.dependencies('SGL') == ('numpy','scipy','torch')
assert a.source_files('SGL') == ('r01_sgl.py','r01_neural_adapters.py')
assert 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT / "MAG_REAL/scripts")], check=True)
        p = control_parameters()
        adapter.validate_parameters("SGL", p)
        for key in p:
            value = deepcopy(p)
            value.pop(key)
            with self.subTest(missing=key), self.assertRaisesRegex(RuntimeError, "EXPLICIT_SGL_PARAMETERS"):
                adapter.validate_parameters("SGL", value)
        for key, value in (("epochs", True), ("adam_beta2", 1), ("ssl_temperature", 0),
            ("ssl_ratio", float("nan")), ("ssl_weight", -1), ("device", "cuda"),
            ("loss_reduction", "mean"), ("view_resampling", "batch"), ("ssl_anchors", "unique_batch"),
            ("ssl_groups", "merged_users_items"), ("samples_per_epoch", 12),
            ("edge_sampling", "bernoulli"), ("ssl_direction", "symmetric"),
            ("dtype", "float16"), ("sampling", "uniform_edge")):
            with self.subTest(invalid=key), self.assertRaisesRegex(RuntimeError, "SGL_PARAMETERS"):
                adapter.validate_parameters("SGL", dict(p, **{key: value}))
        with self.assertRaisesRegex(RuntimeError, "SGL_UNIFORM_LAYER_WEIGHTS"):
            adapter.validate_parameters("SGL", dict(p, layer_weights=[0.1, 0.2, 0.7]))
        with self.assertRaises(TypeError):
            adapter.fit("SGL", binary(), stop=GO, **p)

    def test_edge_subsets_normalization_isolates_and_independent_streams(self):
        x, p = binary(), control_parameters()
        selected = np.array([0, 3, 4, 8, 10, 11])
        class Selection:
            def choice(self, n, size, replace):
                self.args = (n, size, replace)
                return selected.copy()
        rng = Selection()
        view = adapter._edge_view(x, rng, 0.5, GO)
        self.assertEqual(rng.args, (x.nnz, 6, False))
        pairs = [(u, i) for u in range(x.shape[0]) for i in range(x.shape[1]) if x[u, i]]
        expected = np.zeros(x.shape)
        for position in selected:
            expected[pairs[position]] = 1
        np.testing.assert_array_equal(view.toarray(), expected)
        actual = adapter._common._normalized_graph(torch, view)
        np.testing.assert_allclose(actual.to_dense().numpy(), dense_graph(view), rtol=2e-15, atol=2e-15)
        self.assertEqual(actual._nnz(), 2 * len(selected))
        full = adapter._edge_view(x, np.random.default_rng(1), 0, GO)
        empty = adapter._edge_view(x, np.random.default_rng(1), 1, GO)
        np.testing.assert_array_equal(full.toarray(), x.toarray())
        self.assertEqual(empty.shape, x.shape)
        self.assertEqual(empty.nnz, 0)
        self.assertEqual(adapter._common._normalized_graph(torch, empty)._nnz(), 0)
        seeds = np.random.SeedSequence(13).spawn(2)
        streams = [np.random.default_rng(seed) for seed in seeds]
        views = [adapter._edge_view(x, stream, p["ssl_ratio"], GO) for stream in streams]
        self.assertEqual([v.nnz for v in views], [int(x.nnz * (1 - p["ssl_ratio"]))] * 2)
        self.assertNotEqual(views[0].toarray().tobytes(), views[1].toarray().tobytes())
        for stream, seed in zip(streams, seeds):
            reference = np.random.default_rng(seed)
            reference.choice(x.nnz, size=views[0].nnz, replace=False)
            self.assertEqual(stream.bit_generator.state, reference.bit_generator.state)

    def test_author_forward_summed_loss_and_independent_finite_difference(self):
        x, p = binary(), control_parameters()
        model = adapter._make_model(torch, x, p)
        fixed_parameters(model)
        views = explicit_views(x)
        graphs = tuple(adapter._common._normalized_graph(torch, view) for view in views)
        initial = np.concatenate((model.users.detach().numpy(), model.items.detach().numpy()))
        for matrix, graph in zip((x, *views), (model.adjacency, *graphs)):
            expected = propagate(dense_graph(matrix), initial, p["layers"])
            np.testing.assert_allclose(model.propagate(graph, GO).detach().numpy(), expected,
                                       rtol=3e-15, atol=3e-15)
        n = x.shape[0]
        batch = tuple(torch.tensor(value, dtype=torch.int64) for value in
                      ([0, 0, 3], [n, n + 1, n + 4], [n + 6, n + 6, n + 6]))
        expected, _ = numpy_loss(model, x, views, batch, p)
        loss = adapter._objective(torch, model, batch, graphs, p, GO)
        self.assertAlmostEqual(loss.item(), expected, places=12)
        loss.backward()
        for parameter, coordinate in ((model.users, (0, 0)), (model.users, (2, 1)),
                                       (model.items, (6, 2)), (model.items, (1, 0))):
            analytic = parameter.grad[coordinate].item()
            original = parameter[coordinate].item()
            values = []
            for delta in (1e-6, -1e-6):
                with torch.no_grad():
                    parameter[coordinate] = original + delta
                values.append(numpy_loss(model, x, views, batch, p)[0])
            with torch.no_grad():
                parameter[coordinate] = original
            self.assertAlmostEqual(analytic, (values[0] - values[1]) / 2e-6, places=6)

    def test_exact_chunked_forward_backward_matches_dense_autograd(self):
        rng = np.random.default_rng(107)
        p = control_parameters()
        raw_first = torch.tensor(rng.normal(size=(11, 4)), dtype=torch.float64, requires_grad=True)
        raw_second = torch.tensor(rng.normal(size=(11, 4)), dtype=torch.float64, requires_grad=True)
        ids = torch.tensor([1, 2, 1, 0, 5, 9, 1], dtype=torch.int64)
        first = torch.nn.functional.normalize(raw_first, dim=1, eps=p["ssl_normalization_epsilon"])
        second = torch.nn.functional.normalize(raw_second, dim=1, eps=p["ssl_normalization_epsilon"])
        loss = adapter._info_nce(torch, first[ids], second, ids, p, GO)
        loss.backward()
        actual = (loss.item(), raw_first.grad.clone(), raw_second.grad.clone())
        raw_first.grad = None
        raw_second.grad = None
        first = torch.nn.functional.normalize(raw_first, dim=1, eps=p["ssl_normalization_epsilon"])
        second = torch.nn.functional.normalize(raw_second, dim=1, eps=p["ssl_normalization_epsilon"])
        logits = first[ids] @ second.T / p["ssl_temperature"]
        reference = (torch.logsumexp(logits, dim=1) - logits[torch.arange(len(ids)), ids]).sum()
        reference.backward()
        self.assertAlmostEqual(actual[0], reference.item(), places=12)
        torch.testing.assert_close(actual[1], raw_first.grad, rtol=2e-13, atol=2e-13)
        torch.testing.assert_close(actual[2], raw_second.grad, rtol=2e-13, atol=2e-13)
        self.assertGreater(raw_second.grad[10].abs().sum().item(), 0)  # Candidate never used as an anchor.

    def test_mechanism_ablations_differ_from_wrong_groups_and_reductions(self):
        x, p = binary(), control_parameters()
        model = adapter._make_model(torch, x, p)
        fixed_parameters(model)
        views = explicit_views(x)
        graphs = tuple(adapter._common._normalized_graph(torch, view) for view in views)
        n = x.shape[0]
        batch = tuple(torch.tensor(value) for value in
                      ([0, 0, 3], [n, n + 1, n + 4], [n + 6] * 3))
        full, (bpr, reg, ssl) = numpy_loss(model, x, views, batch, p)
        no_ssl = adapter._objective(torch, model, batch, graphs, dict(p, ssl_weight=0), GO)
        self.assertAlmostEqual(no_ssl.item(), bpr + p["l2"] * reg, places=13)
        self.assertGreater(abs(full - no_ssl.item()), 1e-3)
        no_drop = adapter._objective(torch, model, batch, (model.adjacency, model.adjacency), p, GO)
        self.assertGreater(abs(full - no_drop.item()), 1e-4)
        initial = np.concatenate((model.users.detach().numpy(), model.items.detach().numpy()))
        first, second = (normalized(propagate(dense_graph(view), initial, p["layers"]),
                                    p["ssl_normalization_epsilon"]) for view in views)
        merged, restricted = 0.0, 0.0
        for anchors, candidates, offset in ((batch[0].numpy(), second[:n], 0),
                                             (batch[1].numpy(), second[n:], n)):
            for index in anchors:
                positive = np.dot(first[index], second[index]) / p["ssl_temperature"]
                merged += logsumexp(first[index] @ second.T / p["ssl_temperature"]) - positive
                restricted += logsumexp(first[index] @ candidates[anchors - offset].T / p["ssl_temperature"]) - positive
        self.assertGreater(abs(ssl - merged), 0.1)
        self.assertGreater(abs(ssl - restricted), 0.1)
        unique = (batch[0][[0, 2]], batch[1][[0, 2]], batch[2][[0, 2]])
        self.assertGreater(abs(full - adapter._objective(torch, model, unique, graphs, p, GO).item()), 0.1)
        self.assertGreater(abs(full - full / len(batch[0])), 0.1)

    def test_contrastive_saved_tensors_and_both_passes_are_chunk_bounded(self):
        p = dict(control_parameters(), contrastive_anchor_chunk=3, contrastive_candidate_chunk=7)
        query = torch.linspace(-1, 1, 13 * 5, dtype=torch.float64).reshape(13, 5).requires_grad_()
        keys = torch.linspace(1, -1, 101 * 5, dtype=torch.float64).reshape(101, 5).requires_grad_()
        ids = torch.arange(13, dtype=torch.int64)
        saved, products = [], []
        original_matmul = torch.Tensor.__matmul__
        def matmul(a, b):
            result = original_matmul(a, b)
            products.append((tuple(a.shape), tuple(b.shape), tuple(result.shape)))
            return result
        def save(value):
            saved.append(tuple(value.shape))
            return value
        with torch.autograd.graph.saved_tensors_hooks(save, lambda value: value), \
             patch.object(torch.Tensor, "__matmul__", matmul):
            loss = adapter._info_nce(torch, query, keys, ids, p, GO)
            loss.backward()
        self.assertNotIn((13, 101), saved)
        self.assertNotIn((101, 101), saved)
        self.assertEqual(set(saved), {(13, 5), (101, 5), (13,)})
        logits = [out for left, right, out in products if left[1] == right[0] == 5]
        self.assertTrue(logits)
        self.assertTrue(all(rows <= 3 and cols <= 7 for rows, cols in logits))
        self.assertTrue(torch.isfinite(keys.grad).all())
        self.assertGreater(keys.grad[100].abs().sum().item(), 0)
        with self.assertRaises(InterruptedError):
            adapter._info_nce(torch, query, keys, ids, p, lambda: True)
        state = {"backward": False, "calls": 0}
        def stop():
            if state["backward"]:
                state["calls"] += 1
                return state["calls"] == 4
            return False
        loss = adapter._info_nce(torch, query, keys, ids, p, stop)
        state["backward"] = True
        with self.assertRaises(InterruptedError):
            loss.backward()

    def test_real_fit_full_catalog_sparse_views_and_epoch_contract(self):
        n, m = 181, 193
        rows = np.repeat(np.arange(n), 2)
        cols = np.array([(u + shift) % (m - 1) for u in range(n) for shift in (0, 7)])
        x = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, m))
        p = dict(control_parameters(), epochs=2, batch_size=200,
                 contrastive_anchor_chunk=31, contrastive_candidate_chunk=37)
        calls, batches = [], []
        edge_view, objective = adapter._edge_view, adapter._objective
        def record_view(matrix, rng, ratio, stop):
            result = edge_view(matrix, rng, ratio, stop)
            calls.append(result)
            return result
        def record_objective(torch_arg, model, batch, views, params, stop):
            batches.append((tuple(id(view) for view in views), len(batch[0])))
            return objective(torch_arg, model, batch, views, params, stop)
        with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("DENSE_USER_ITEM")), \
             patch.object(adapter, "_edge_view", record_view), \
             patch.object(adapter, "_objective", record_objective):
            result = adapter.fit("SGL", x, seed=39, stop=GO, **p)
        self.assertEqual(result.info["rows"], n)
        self.assertEqual(result.info["columns"], m)
        self.assertEqual(result.info["positive_edges"], x.nnz)
        self.assertEqual(result.info["samples_per_epoch"], x.nnz)
        self.assertEqual(result.info["updates"], 4)
        self.assertEqual(len(calls), 2 * p["epochs"])
        self.assertTrue(all(view.shape == x.shape for view in calls))
        self.assertTrue(all(view.nnz == int(x.nnz * (1 - p["ssl_ratio"])) for view in calls))
        self.assertEqual([count for _, count in batches], [200, 162, 200, 162])
        self.assertEqual(batches[0][0], batches[1][0])
        self.assertEqual(batches[2][0], batches[3][0])
        self.assertFalse(result.info["checkpoint"])
        self.assertFalse(result.info["early_stopping"])
        self.assertEqual(result(180).shape, (m,))
        self.assertTrue(np.isfinite(result(180)).all())
        self.assertNotEqual(result(180)[-1], 0.0)
        expected = result.embeddings[180].numpy() @ result.embeddings[n:].numpy().T
        np.testing.assert_allclose(result(180), expected, rtol=2e-14, atol=2e-14)

    def test_actual_stop_restart_and_restored_runtime_rng(self):
        x, p = binary(), control_parameters()
        torch.manual_seed(991)
        before = torch.get_rng_state().clone()
        old_threads = torch.get_num_threads()
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        before_np = deepcopy(np.random.get_state())
        baseline = adapter.fit("SGL", x, seed=29, stop=GO, **p)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        steps = {"count": 0}
        original_step = torch.optim.Adam.step
        def step(optimizer, *args, **kwargs):
            value = original_step(optimizer, *args, **kwargs)
            steps["count"] += 1
            return value
        with patch.object(torch.optim.Adam, "step", step), self.assertRaises(InterruptedError):
            adapter.fit("SGL", x, seed=29, stop=lambda: steps["count"] >= 2, **p)
        self.assertEqual(steps["count"], 2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), old_threads)
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), old_deterministic)
        after_np = np.random.get_state()
        self.assertEqual(before_np[0], after_np[0])
        np.testing.assert_array_equal(before_np[1], after_np[1])
        self.assertEqual(before_np[2:], after_np[2:])
        restarted = adapter.fit("SGL", x, seed=29, stop=GO, **p)
        for user in range(x.shape[0]):
            np.testing.assert_array_equal(baseline(user), restarted(user))
        stopped = {"yes": False}
        result = adapter.fit("SGL", x, seed=29, stop=lambda: stopped["yes"], **dict(p, epochs=1))
        stopped["yes"] = True
        with self.assertRaises(InterruptedError):
            result(0)

    def test_memory_preflight_and_strict_untrimmed_inputs(self):
        p, x = control_parameters(), binary()
        with patch.object(adapter, "_make_model", side_effect=AssertionError("MODEL_ALLOCATED")):
            with self.assertRaisesRegex(RuntimeError, "SGL_MEMORY_BUDGET"):
                adapter.fit("SGL", x, seed=1, stop=GO, **dict(p, max_bytes=1))
            huge = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [0, 2])), shape=(2, 10**9))
            with self.assertRaisesRegex(RuntimeError, "SGL_MEMORY_BUDGET"):
                adapter.fit("SGL", huge, seed=1, stop=GO, **p)
        cases = []
        bad = x.copy(); bad.data[0] = 0.5; cases.append((bad, "SGL_BINARY_MATRIX"))
        bad = x.astype(complex); cases.append((bad, "SGL_BINARY_MATRIX"))
        bad = x.copy(); bad.data[0] = np.nan; cases.append((bad, "SGL_BINARY_MATRIX"))
        bad = x.copy(); bad.indices[0] = x.shape[1]; cases.append((bad, "SGL_CSR_MATRIX"))
        bad = x.copy(); bad.data[:bad.indptr[1]] = 0; cases.append((bad, "SGL_EMPTY_TRAINING_USER"))
        bad = sparse.csr_matrix(np.ones((2, 3))); cases.append((bad, "SGL_NO_NEGATIVE"))
        bad = sparse.csr_matrix((np.array([1.0, 1.0]), np.array([0, 0]), np.array([0, 2])), shape=(1, 3))
        cases.append((bad, "SGL_BINARY_MATRIX"))
        if np.finfo(np.longdouble).eps < np.finfo(np.float64).eps:
            bad = x.astype(np.longdouble)
            bad.data[0] = np.longdouble(1) + 2 * np.finfo(np.longdouble).eps
            cases.append((bad, "SGL_BINARY_MATRIX"))
        for matrix, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                adapter.fit("SGL", matrix, seed=1, stop=GO, **p)
        with self.assertRaisesRegex(RuntimeError, "SGL_CSR_MATRIX"):
            adapter.fit("SGL", x.toarray(), seed=1, stop=GO, **p)
        with self.assertRaises(InterruptedError):
            adapter.fit("SGL", x, seed=1, stop=lambda: True, **p)
        self.assertGreater(adapter.memory_estimate(x.shape, x.nnz, dict(p, rank=10)),
                           adapter.memory_estimate(x.shape, x.nnz, p))

    def test_float32_declared_dtype_dense_gradient_and_real_score(self):
        p = dict(control_parameters(), dtype="float32", epochs=1)
        rng = np.random.default_rng(16)
        first = torch.tensor(rng.normal(size=(5, 3)), dtype=torch.float32, requires_grad=True)
        second = torch.tensor(rng.normal(size=(7, 3)), dtype=torch.float32, requires_grad=True)
        ids = torch.tensor([1, 3, 1, 6, 2])
        value = adapter._info_nce(torch, first, second, ids, p, GO)
        value.backward()
        actual = value.item(), first.grad.clone(), second.grad.clone()
        first.grad = second.grad = None
        logits = first @ second.T / p["ssl_temperature"]
        dense = (torch.logsumexp(logits, dim=1) - logits[torch.arange(5), ids]).sum()
        dense.backward()
        self.assertAlmostEqual(actual[0], dense.item(), delta=2e-5)
        torch.testing.assert_close(actual[1], first.grad, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(actual[2], second.grad, rtol=2e-5, atol=2e-5)
        score = adapter.fit("SGL", binary(), seed=39, stop=GO, **p)
        self.assertEqual(score(0).dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(score(0)).all())
        self.assertEqual(score(0).shape, (7,))


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("ENVIRONMENT", "numpy=" + np.__version__, "scipy=" + __import__("scipy").__version__,
          "torch=" + torch.__version__)
    unittest.main(argv=[sys.argv[0], *remainder], verbosity=2)
