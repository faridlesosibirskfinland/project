"""Independent tiny controls for the approved ID-MLP cosine/BPR variant.

All numeric settings below are fixture inputs, not scientific study defaults.
Run with scripts/log_task.sh and explicit isolated --dependency-path arguments.
"""
import argparse
import copy
import importlib.metadata
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--dependency-path", action="append", default=[])
options, remainder = parser.parse_known_args()
sys.path[:0] = [str(Path(path).resolve()) for path in options.dependency_path]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
import numpy as np
from scipy import sparse
import torch
import r01_two_tower as adapter

GO = lambda: False


def fixture_parameters():
    return dict(user_hidden_dims=[4, 3], item_hidden_dims=[5, 3], output_dim=3,
        activation="tanh", normalization_epsilon=1e-10, weight_init="xavier_uniform", bias_std=0.01,
        epochs=2, batch_size=4, samples_per_epoch=13, learning_rate=0.005, optimizer="adam",
        adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, l2=0.01, l2_scope="all_parameters",
        dtype="float64", device="cpu", threads=1, max_bytes=32 * 2**20, loss="bpr",
        catalog_policy="all_input_columns", input_encoding="canonical_id",
        sampling="uniform_user_positive", negative_sampling="uniform_unobserved",
        empty_user_policy="error", saturated_user_policy="error")


def control_parameters():
    """Fresh tiny integration fixture; these values are not study defaults."""
    return fixture_parameters()


def binary(n=7, m=9):
    rows, cols = [], []
    for user in range(n):
        for item in sorted({user % (m - 1), (user + 2) % (m - 1)}):
            rows.append(user); cols.append(item)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, m))


def numpy_tower(tower, ids, p, *, nonlinear=True):
    lookup = tower.lookup.weight.detach().numpy()
    value = np.eye(len(lookup))[ids] @ lookup + tower.bias.detach().numpy()
    activation = np.tanh if p["activation"] == "tanh" else lambda x: np.maximum(x, 0)
    if nonlinear:
        value = activation(value)
    for index, layer in enumerate(tower.layers):
        value = value @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()
        if nonlinear and index + 1 < len(tower.layers):
            value = activation(value)
    return value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), p["normalization_epsilon"])


def numpy_objective(model, batch, p):
    user, positive, negative = [value.numpy() for value in batch]
    a = numpy_tower(model.user, user, p)
    b = numpy_tower(model.item, positive, p)
    c = numpy_tower(model.item, negative, p)
    bpr = np.logaddexp(0, np.sum(a * (c - b), axis=1)).mean()
    return bpr + p["l2"] * sum(float(np.square(parameter.detach().numpy()).sum())
                               for parameter in model.parameters()) / 2


class TwoTowerControls(unittest.TestCase):
    def test_metadata_is_lazy_and_all_settings_explicit(self):
        program = """import builtins,sys
from pathlib import Path
sys.path.insert(0,str(Path('MAG_REAL/scripts').resolve()))
original=builtins.__import__
def guarded(name,*args,**kwargs):
    if name=='torch' or name.startswith('torch.'):
        raise AssertionError('EAGER_TORCH')
    return original(name,*args,**kwargs)
builtins.__import__=guarded
import r01_two_tower as module
assert module.METHODS == {'Two-Tower'}
assert module.SOURCE_FILES == ('r01_two_tower.py','r01_neural_adapters.py')
assert 'torch' not in sys.modules
print('PASS: Two-Tower metadata without Torch')
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=ROOT, check=True)
        p = fixture_parameters()
        adapter.validate_parameters("Two-Tower", p)
        for key in p:
            bad = dict(p); bad.pop(key)
            with self.subTest(missing=key), self.assertRaisesRegex(RuntimeError, "EXPLICIT_TWO_TOWER"):
                adapter.validate_parameters("Two-Tower", bad)
        for key, bad in (("user_hidden_dims", []), ("item_hidden_dims", []), ("activation", "linear"),
                         ("device", "cuda"), ("loss", "in_batch_softmax"), ("output_dim", True),
                         ("normalization_epsilon", 0), ("learning_rate", 10**999),
                         ("saturated_user_policy", "skip"), ("catalog_policy", "drop_cold")):
            with self.subTest(field=key), self.assertRaisesRegex(RuntimeError, "TWO_TOWER_PARAMETERS"):
                adapter.validate_parameters("Two-Tower", dict(p, **{key: bad}))

    def test_independent_onehot_mlp_cosine_bpr_l2_and_gradients(self):
        p = fixture_parameters()
        model = adapter._make_model(torch, (3, 5), p)
        with torch.no_grad():
            for index, parameter in enumerate(model.parameters()):
                values = np.arange(parameter.numel()).reshape(tuple(parameter.shape))
                parameter.copy_(torch.from_numpy(np.sin(values * .37 + index * .71) * .8))
        ids = torch.tensor([0, 1, 2])
        for tower, size in ((model.user, 3), (model.item, 5)):
            actual = tower(torch.arange(size)).detach().numpy()
            expected = numpy_tower(tower, np.arange(size), p)
            np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
            np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, rtol=0, atol=2e-14)
            self.assertFalse(np.allclose(actual, numpy_tower(tower, np.arange(size), p, nonlinear=False)))
        batch = (ids, torch.tensor([0, 2, 1]), torch.tensor([4, 3, 4]))
        loss = adapter._objective(torch, model, batch, p)
        self.assertAlmostEqual(loss.item(), numpy_objective(model, batch, p), places=13)
        loss.backward()
        for parameter, location in ((model.user.lookup.weight, (1, 0)),
                                    (model.item.layers[-1].weight, (0, 1)),
                                    (model.user.bias, (0,))):
            analytic = parameter.grad[location].item()
            original = parameter.detach()[location].item()
            step = 1e-6
            with torch.no_grad(): parameter[location] = original + step
            plus = numpy_objective(model, batch, p)
            with torch.no_grad(): parameter[location] = original - step
            minus = numpy_objective(model, batch, p)
            with torch.no_grad(): parameter[location] = original
            self.assertAlmostEqual(analytic, (plus - minus) / (2 * step), delta=2e-7)
        self.assertGreater(sum(float(parameter.grad.abs().sum()) for parameter in model.user.parameters()), 0)
        self.assertGreater(sum(float(parameter.grad.abs().sum()) for parameter in model.item.parameters()), 0)

    def test_sampler_exact_ids_and_full_negative_pool(self):
        x = binary()
        batch = adapter._sample(torch, x, np.random.default_rng(23), 400, GO)
        users, positive, negative = [value.numpy() for value in batch]
        self.assertEqual(len(users), 400)
        self.assertEqual(set(users), set(range(x.shape[0])))
        self.assertIn(x.shape[1] - 1, negative)
        for u, i, j in zip(users, positive, negative):
            self.assertEqual(x[u, i], 1)
            self.assertEqual(x[u, j], 0)
            self.assertTrue(0 <= j < x.shape[1])
        with self.assertRaises(InterruptedError):
            adapter._sample(torch, x, np.random.default_rng(23), 1, lambda: True)

    def test_real_fit_full_catalog_no_dense_onehot_and_reproducibility(self):
        p = fixture_parameters()
        x = binary(181, 17)
        before = (x.data.tobytes(), x.indices.tobytes(), x.indptr.tobytes())
        with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("DENSE_INPUT")), \
             patch.object(torch, "eye", side_effect=AssertionError("DENSE_ONEHOT")):
            score = adapter.fit("Two-Tower", x, seed=17, stop=GO, **p)
        self.assertEqual(score.model.user.lookup.num_embeddings, 181)
        self.assertEqual(score.model.item.lookup.num_embeddings, 17)
        self.assertEqual(score.items.shape, (17, p["output_dim"]))
        self.assertEqual(score.info["positive_edges"], x.nnz)
        row = score(180)
        self.assertEqual(row.shape, (17,))
        self.assertTrue(np.isfinite(row).all())
        self.assertLessEqual(float(np.abs(row).max()), 1 + 1e-12)
        self.assertNotEqual(float(row[-1]), 0)
        self.assertEqual(score.info["updates"], p["epochs"] * math.ceil(p["samples_per_epoch"] / p["batch_size"]))
        self.assertFalse(score.info["checkpoint"])
        self.assertEqual(score.info["recovery_status"], "DETERMINISTIC_FULL_FIT_RESTART")
        replay = adapter.fit("Two-Tower", x, seed=17, stop=GO, **p)
        for user in (180, 90, 0):
            self.assertEqual(score(user).tobytes(), replay(user).tobytes())
        other = adapter.fit("Two-Tower", x, seed=19, stop=GO, **p)
        self.assertFalse(np.array_equal(score(0), other(0)))
        self.assertEqual(before, (x.data.tobytes(), x.indices.tobytes(), x.indptr.tobytes()))
        row[:] = 99
        self.assertFalse(np.any(score(180) == 99))

    def test_optimizer_updates_and_stop_restart_restore_global_state(self):
        p = dict(fixture_parameters(), dtype="float32")
        x = binary()
        state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        initial = []
        make = adapter._make_model
        def capture(*args):
            model = make(*args)
            initial.extend(parameter.detach().clone() for parameter in model.parameters())
            return model
        with patch.object(adapter, "_make_model", capture):
            score = adapter.fit("Two-Tower", x, seed=41, stop=GO, **p)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(initial, score.model.parameters())))
        calls = [0]
        objective = adapter._objective
        def counted(*args):
            value = objective(*args); calls[0] += 1
            return value
        with patch.object(adapter, "_objective", counted), self.assertRaises(InterruptedError):
            adapter.fit("Two-Tower", x, seed=41, stop=lambda: calls[0] >= 1, **p)
        replay = adapter.fit("Two-Tower", x, seed=41, stop=GO, **p)
        self.assertEqual(score(0).tobytes(), replay(0).tobytes())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(threads, torch.get_num_threads())
        self.assertEqual(deterministic, torch.are_deterministic_algorithms_enabled())
        after = np.random.get_state()
        self.assertEqual(numpy_state[0], after[0]); np.testing.assert_array_equal(numpy_state[1], after[1])
        self.assertEqual(numpy_state[2:], after[2:])
        flag = [False]
        stopped_score = adapter.fit("Two-Tower", x, seed=41, stop=lambda: flag[0], **p)
        flag[0] = True
        with self.assertRaises(InterruptedError): stopped_score(0)

    def test_memory_and_input_refusal_before_model_allocation(self):
        p = fixture_parameters()
        with patch.object(adapter, "_make_model", side_effect=AssertionError("MODEL_BEFORE_BUDGET")), \
             self.assertRaisesRegex(RuntimeError, "TWO_TOWER_MEMORY_BUDGET"):
            adapter.fit("Two-Tower", binary(), seed=17, stop=GO, **dict(p, max_bytes=1))
        for bad, error in ((sparse.csr_matrix([[1, 1], [1, 0]]), "SATURATED_USER"),
                           (sparse.csr_matrix([[0, 0], [1, 0]]), "EMPTY_USER"),
                           (binary().astype(complex), "MATRIX")):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, "TWO_TOWER_" + error):
                adapter.fit("Two-Tower", bad, seed=17, stop=GO, **p)
        duplicate = sparse.csr_matrix((np.ones(257), np.zeros(257, dtype=int), np.array([0, 257])), shape=(1, 2))
        with self.assertRaisesRegex(RuntimeError, "TWO_TOWER_BINARY_MATRIX"):
            adapter.fit("Two-Tower", duplicate, seed=17, stop=GO, **p)
        bad = binary(); bad.data[0] = 1 + 1e-10
        with self.assertRaisesRegex(RuntimeError, "TWO_TOWER_BINARY_MATRIX"):
            adapter.fit("Two-Tower", bad, seed=17, stop=GO, **dict(p, dtype="float32"))


if __name__ == "__main__":
    print("PURPOSE: independent Two-Tower ID-MLP cosine/BPR component controls")
    print("VERSIONS:", {name: importlib.metadata.version(name) for name in adapter.DEPENDENCIES})
    print("BOUNDARY: synthetic fixtures only; no scientific admission, full dataset, pilot or Windows acceptance")
    unittest.main(argv=[sys.argv[0], *remainder], verbosity=2)
