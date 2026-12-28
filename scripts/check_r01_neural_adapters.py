"""Small independent F04 controls; fixture settings are not study defaults.

Use scripts/log_task.sh. Optional --dependency-path adds an isolated local test
environment. No data downloads, study series or performance pilot are run.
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
import r01_neural_adapters as adapter

torch.set_num_threads(1)
GO = lambda: False


def fixture_parameters(method):
    value = dict(epochs=2, batch_size=4, learning_rate=0.004, optimizer="adam",
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, l2=0.01,
        dtype="float64", device="cpu", threads=1, max_bytes=64 * 2**20,
        catalog_policy="all_input_columns")
    if method in ("MultiDAE", "MultiVAE"):
        value.update(input_dropout=0.25, weight_init="xavier_uniform", bias_std=0.001)
        if method == "MultiDAE":
            value.update(loss="multinomial_nll", hidden_dims=[6, 3, 6])
        else:
            value.update(loss="negative_elbo", encoder_dims=[6, 3], decoder_dims=[6],
                         kl_warmup_updates=10, kl_max_weight=0.2)
    else:
        value.update(loss="bpr", rank=3, layers=2, layer_weights=[1/3, 1/3, 1/3],
            embedding_std=0.1, samples_per_epoch=13, sampling="uniform_user_positive",
            negative_sampling="uniform_unobserved", graph_augmentation="none")
    return value


def binary(n=7, m=9):
    x = (np.random.default_rng(907).random((n, m)) < 0.3).astype(float)
    x[:, 0] = 1
    x[:, -1] = 0  # Canonical historical item with no positive training edges.
    return sparse.csr_matrix(x)


def fixed_parameters(model):
    with torch.no_grad():
        for index, value in enumerate(model.parameters()):
            start = -0.21 + index * 0.013
            value.copy_(torch.linspace(start, start + 0.42, value.numel(), dtype=value.dtype).reshape(value.shape))


def numpy_network(values, network):
    layers = [module for module in network if isinstance(module, torch.nn.Linear)]
    for index, layer in enumerate(layers):
        values = values @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()
        if index != len(layers) - 1:
            values = np.tanh(values)
    return values


def numpy_auto(model, values, variational, epsilon=0.0):
    normalized = values / np.maximum(np.sqrt((values * values).sum(1, keepdims=True)), 1.0)
    encoded = numpy_network(normalized, model.encoder)
    kl = np.zeros(len(values))
    if variational:
        mean, logvar = np.split(encoded, 2, axis=1)
        kl = 0.5 * (mean * mean + np.exp(logvar) - 1 - logvar).sum(1)
        encoded = numpy_network(mean + epsilon * np.exp(0.5 * logvar), model.decoder)
    return encoded, kl


def weight_penalty(model):
    return sum((layer.weight.detach().numpy() ** 2).sum()
               for layer in model.modules() if isinstance(layer, torch.nn.Linear))


class NeuralAdapters(unittest.TestCase):
    def test_metadata_import_without_torch_and_explicit_configuration(self):
        code = """
import sys
from importlib.abc import MetaPathFinder
class NoTorch(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('EAGER_TORCH_IMPORT')
sys.meta_path.insert(0, NoTorch())
sys.path.insert(0, sys.argv[1])
import r01_neural_adapters as a
assert a.METHODS == {'MultiDAE','MultiVAE','LightGCN'}
assert a.DEPENDENCIES == ('numpy','scipy','torch')
assert a.SOURCE_FILES == ('r01_neural_adapters.py',)
assert 'torch' not in sys.modules
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT / "MAG_REAL/scripts")], check=True)
        for method in adapter.METHODS:
            params = fixture_parameters(method)
            adapter.validate_parameters(method, params)
            for name in params:
                incomplete = deepcopy(params)
                incomplete.pop(name)
                with self.subTest(method=method, missing=name), self.assertRaisesRegex(RuntimeError, "EXPLICIT_NEURAL_PARAMETERS"):
                    adapter.validate_parameters(method, incomplete)
            for name, value in (("epochs", True), ("adam_beta2", 1), ("learning_rate", float("nan")),
                                ("device", "cuda"), ("catalog_policy", "drop_cold_items"), ("loss", "mse")):
                with self.subTest(method=method, invalid=name), self.assertRaisesRegex(RuntimeError, "NEURAL_PARAMETERS"):
                    adapter.validate_parameters(method, dict(params, **{name: value}))
            with self.assertRaises(TypeError):
                adapter.fit(method, binary(), stop=GO, **params)
        with self.assertRaisesRegex(RuntimeError, "NEURAL_PARAMETERS"):
            adapter.validate_parameters("LightGCN", dict(fixture_parameters("LightGCN"), layer_weights=[1, 1, 1]))
        with self.assertRaisesRegex(RuntimeError, "NEURAL_PARAMETERS"):
            adapter.validate_parameters("MultiVAE", dict(fixture_parameters("MultiVAE"), encoder_dims=[True]))

    def test_multidae_primary_tanh_multinomial_l2_and_gradient(self):
        x = binary()
        p = dict(fixture_parameters("MultiDAE"), input_dropout=0.0)
        model = adapter._make_model(torch, "MultiDAE", x, p)
        fixed_parameters(model)
        model.eval()
        values = torch.from_numpy(x.toarray())
        expected, kl = numpy_auto(model, values.numpy(), False)
        actual, actual_kl = model(values)
        np.testing.assert_allclose(actual.detach().numpy(), expected, atol=2e-15, rtol=2e-15)
        np.testing.assert_array_equal(actual_kl.detach().numpy(), kl)
        layers = list(model.encoder)
        self.assertEqual(sum(isinstance(layer, torch.nn.Tanh) for layer in layers), len(p["hidden_dims"]))
        expected_loss = -(values.numpy() * (expected - logsumexp(expected, axis=1, keepdims=True))).sum(1).mean()
        expected_loss += p["l2"] * weight_penalty(model)
        loss = adapter._objective(torch, "MultiDAE", model, values, p, 0)
        self.assertAlmostEqual(loss.item(), expected_loss, places=12)
        loss.backward()
        weight = next(model.parameters())
        analytic = weight.grad[0, 0].item()
        original = weight[0, 0].item()
        estimates = []
        for delta in (1e-6, -1e-6):
            with torch.no_grad():
                weight[0, 0] = original + delta
            logits, _ = numpy_auto(model, values.numpy(), False)
            estimates.append(-(values.numpy() * (logits - logsumexp(logits, axis=1, keepdims=True))).sum(1).mean()
                             + p["l2"] * weight_penalty(model))
        self.assertAlmostEqual(analytic, (estimates[0] - estimates[1]) / 2e-6, places=7)

    def test_multivae_elbo_schedule_reparameterization_and_mean_inference(self):
        x = binary()
        p = dict(fixture_parameters("MultiVAE"), input_dropout=0.0)
        model = adapter._make_model(torch, "MultiVAE", x, p)
        fixed_parameters(model)
        values = torch.from_numpy(x.toarray())
        model.train()
        with patch.object(torch, "randn_like", lambda z: torch.full_like(z, 0.25)):
            logits, kl = model(values)
            expected, expected_kl = numpy_auto(model, values.numpy(), True, epsilon=0.25)
            np.testing.assert_allclose(logits.detach().numpy(), expected, atol=2e-15, rtol=2e-15)
            np.testing.assert_allclose(kl.detach().numpy(), expected_kl, atol=2e-15, rtol=2e-15)
            for updates, weight in ((0, 0.0), (1, 0.1), (2, 0.2), (200, 0.2)):
                expected_loss = -(values.numpy() * (expected - logsumexp(expected, axis=1, keepdims=True))).sum(1).mean()
                expected_loss += weight * expected_kl.mean() + p["l2"] * weight_penalty(model)
                self.assertAlmostEqual(adapter._objective(torch, "MultiVAE", model, values, p, updates).item(),
                                       expected_loss, places=12)
            loss = adapter._objective(torch, "MultiVAE", model, values, p, 2)
            loss.backward()
            last = [layer for layer in model.encoder if isinstance(layer, torch.nn.Linear)][-1]
            self.assertGreater(last.weight.grad[:3].abs().sum().item(), 0)
            self.assertGreater(last.weight.grad[3:].abs().sum().item(), 0)
        self.assertEqual(adapter._kl_weight(dict(p, kl_warmup_updates=0), 0), p["kl_max_weight"])
        model.eval()
        before = torch.get_rng_state().clone()
        expected, _ = numpy_auto(model, values.numpy(), True)
        np.testing.assert_allclose(model(values)[0].detach().numpy(), expected, atol=2e-15, rtol=2e-15)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(model(values)[0], model(values)[0]))

    def test_multivae_matches_existing_checked_component_for_registered_shape(self):
        from neural_core import Multinomial
        x = binary()
        p = dict(fixture_parameters("MultiVAE"), encoder_dims=[32, 8], decoder_dims=[32], input_dropout=0.5)
        new = adapter._make_model(torch, "MultiVAE", x, p)
        old = Multinomial(x.shape[1], True).double()
        fixed_parameters(new)
        new_layers = [layer for layer in new.modules() if isinstance(layer, torch.nn.Linear)]
        old_layers = [layer for layer in old.modules() if isinstance(layer, torch.nn.Linear)]
        for left, right in zip(new_layers, old_layers, strict=True):
            right.load_state_dict(left.state_dict())
        old.eval(); new.eval()
        values = torch.from_numpy(x.toarray())
        for left, right in zip(new(values), old(values), strict=True):
            torch.testing.assert_close(left, right, atol=1e-13, rtol=1e-13)

    def test_lightgcn_normalized_graph_dense_oracle_bpr_and_gradients(self):
        x = binary(5, 6)
        p = fixture_parameters("LightGCN")
        model = adapter._make_model(torch, "LightGCN", x, p)
        fixed_parameters(model)
        n, m = x.shape
        dense = np.zeros((n + m, n + m))
        dense[:n, n:], dense[n:, :n] = x.toarray(), x.toarray().T
        degree = dense.sum(1)
        scale = np.divide(1, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
        normalized = scale[:, None] * dense * scale[None, :]
        np.testing.assert_allclose(model.adjacency.to_dense().numpy(), normalized, rtol=1e-15, atol=1e-15)
        self.assertEqual(model.adjacency._nnz(), 2 * x.nnz)
        user = np.array([0, 1, 3])
        positive = np.array([n + x.indices[x.indptr[u]] for u in user])
        negative = np.full(3, n + m - 1)
        batch = tuple(torch.from_numpy(a) for a in (user, positive, negative))

        def oracle():
            embedding = model.embedding.detach().numpy()
            propagated = embedding.copy()
            final = p["layer_weights"][0] * embedding
            for weight in p["layer_weights"][1:]:
                propagated = normalized @ propagated
                final = final + weight * propagated
            margin = (final[user] * (final[negative] - final[positive])).sum(1)
            penalty = sum((embedding[a] ** 2).sum() for a in (user, positive, negative)) / (2 * len(user))
            return final, np.logaddexp(0, margin).mean() + p["l2"] * penalty

        expected, expected_loss = oracle()
        np.testing.assert_allclose(model.propagate().detach().numpy(), expected, atol=1e-15, rtol=1e-15)
        loss = adapter._objective(torch, "LightGCN", model, batch, p, 0)
        self.assertAlmostEqual(loss.item(), expected_loss, places=13)
        loss.backward()
        for coordinate in ((0, 0), (n, 1), (n + m - 1, 2)):
            analytic = model.embedding.grad[coordinate].item()
            original = model.embedding[coordinate].item()
            results = []
            for delta in (1e-6, -1e-6):
                with torch.no_grad():
                    model.embedding[coordinate] = original + delta
                results.append(oracle()[1])
            with torch.no_grad():
                model.embedding[coordinate] = original
            self.assertAlmostEqual(analytic, (results[0] - results[1]) / 2e-6, places=8)

    def test_uniform_unobserved_sampler_exact_complement_mapping(self):
        x = binary(5, 9)
        class Chosen:
            def __init__(self, user, rank): self.user, self.rank, self.stage = user, rank, 0
            def integers(self, high, size=None, dtype=None):
                self.stage += 1
                if size is not None: return np.full(size, self.user, dtype=np.int64)
                return 0 if self.stage == 2 else self.rank
        for user in range(x.shape[0]):
            pos = x.getrow(user).indices
            complement = sorted(set(range(x.shape[1])) - set(pos))
            for rank, expected in enumerate(complement):
                result = adapter._triples(torch, x, Chosen(user, rank), 1, GO)
                self.assertEqual(result[0].item(), user)
                self.assertIn(result[1].item() - x.shape[0], pos)
                self.assertEqual(result[2].item() - x.shape[0], expected)

    def test_full_fit_determinism_cold_catalog_and_rng_isolation(self):
        x = binary()
        original = x.toarray()
        for method in adapter.METHODS:
            p = fixture_parameters(method)
            state_torch = torch.get_rng_state().clone()
            state_numpy = np.random.get_state()
            threads = torch.get_num_threads()
            deterministic = torch.are_deterministic_algorithms_enabled()
            score = adapter.fit(method, x, seed=17, stop=GO, **p)
            output = np.stack([score(u) for u in range(x.shape[0])])
            self.assertEqual(output.shape, x.shape)
            self.assertTrue(np.isfinite(output).all())
            self.assertTrue(torch.equal(state_torch, torch.get_rng_state()))
            self.assertEqual(threads, torch.get_num_threads())
            self.assertEqual(deterministic, torch.are_deterministic_algorithms_enabled())
            after = np.random.get_state()
            self.assertEqual(state_numpy[0], after[0]); np.testing.assert_array_equal(state_numpy[1], after[1])
            self.assertEqual(state_numpy[2:], after[2:])
            replay = adapter.fit(method, x, seed=17, stop=GO, **p)
            for user in reversed(range(x.shape[0])):
                self.assertEqual(output[user].tobytes(), replay(user).tobytes())
            changed = adapter.fit(method, x, seed=29, stop=GO, **p)
            self.assertFalse(np.array_equal(output[0], changed(0)))
            self.assertEqual(score.info["recovery_status"], "DETERMINISTIC_FULL_FIT_RESTART")
            self.assertFalse(score.info["checkpoint"])
            total = p["samples_per_epoch"] if method == "LightGCN" else x.shape[0]
            self.assertEqual(score.info["updates"], p["epochs"] * math.ceil(total / p["batch_size"]))
            with self.assertRaisesRegex(RuntimeError, "NEURAL_USER"): score(True)
        np.testing.assert_array_equal(x.toarray(), original)

    def test_full_rows_bounded_dense_batches_stop_and_restart(self):
        x = binary(181, 17)
        original_dense = adapter._dense_batch
        for method in ("MultiDAE", "MultiVAE"):
            p = dict(fixture_parameters(method), epochs=1, batch_size=13)
            seen = []
            def observed(torch_module, matrix, rows):
                self.assertLessEqual(len(rows), p["batch_size"])
                seen.extend(map(int, rows))
                return original_dense(torch_module, matrix, rows)
            with patch.object(adapter, "_dense_batch", observed):
                score = adapter.fit(method, x, seed=17, stop=GO, **p)
            self.assertEqual(sorted(seen), list(range(x.shape[0])))
            self.assertEqual(score(180).shape, (17,))
        for method in adapter.METHODS:
            p = dict(fixture_parameters(method), dtype="float32")
            expected = adapter.fit(method, binary(), seed=71, stop=GO, **p)(0)
            calls = [0]
            original_objective = adapter._objective
            def objective(*args):
                value = original_objective(*args)
                calls[0] += 1
                return value
            with patch.object(adapter, "_objective", objective), self.assertRaises(InterruptedError):
                adapter.fit(method, binary(), seed=71, stop=lambda: calls[0] >= 1, **p)
            replay = adapter.fit(method, binary(), seed=71, stop=GO, **p)
            self.assertEqual(expected.tobytes(), replay(0).tobytes())

    def test_memory_refusal_before_model_allocation_and_sparse_graph_training(self):
        for method in adapter.METHODS:
            with patch.object(adapter, "_make_model", side_effect=AssertionError("ALLOCATION_BEFORE_BUDGET")):
                with self.assertRaisesRegex(RuntimeError, "NEURAL_MEMORY_BUDGET"):
                    adapter.fit(method, binary(), seed=17, stop=GO,
                                **dict(fixture_parameters(method), max_bytes=1))
        x = binary(181, 17)
        with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("DENSE_TRAIN_MATRIX")):
            score = adapter.fit("LightGCN", x, seed=17, stop=GO, **fixture_parameters("LightGCN"))
            self.assertEqual(score.info["positive_edges"], x.nnz)
            self.assertEqual(score(180).shape, (17,))
        bad = binary()
        bad.data[0] = 1 + 1e-10
        with self.assertRaisesRegex(RuntimeError, "NEURAL_BINARY_MATRIX"):
            adapter.fit("MultiDAE", bad, seed=17, stop=GO,
                        **dict(fixture_parameters("MultiDAE"), dtype="float32"))
        # A mathematically real complex array is still not the registered real
        # binary input type. Reject it before casting or emitting ComplexWarning.
        for method in adapter.METHODS:
            with self.assertRaisesRegex(RuntimeError, "NEURAL_MATRIX"):
                adapter.fit(method, binary().astype(np.complex128), seed=17, stop=GO,
                            **fixture_parameters(method))
        with self.assertRaisesRegex(RuntimeError, "NEURAL_NO_NEGATIVES"):
            adapter.fit("LightGCN", sparse.csr_matrix(np.ones((2, 3))), seed=17, stop=GO,
                        **fixture_parameters("LightGCN"))


if __name__ == "__main__":
    import importlib.metadata
    print("PURPOSE: independent small numerical/contract/recovery controls for three full R01 neural adapters")
    print("VERSIONS:", {name: importlib.metadata.version(name) for name in adapter.DEPENDENCIES})
    print("BOUNDARY: synthetic fixture settings only; no scientific admission, full-data training, speed pilot, GPU or Windows acceptance")
    unittest.main(argv=[sys.argv[0], *remainder], verbosity=2)
