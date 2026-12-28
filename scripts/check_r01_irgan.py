"""Independent tiny IRGAN controls. All numbers below are test fixtures only.

Run with scripts/log_task.sh. Optional --dependency-path specifies isolated
local libraries. The checks run no scientific series or speed benchmark.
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
from scipy.special import expit, logsumexp
import torch
import r01_irgan as adapter

torch.set_num_threads(1)
GO = lambda: False


def control_parameters():
    """Complete SMALL test configuration, not scientific study defaults."""
    return dict(g_rank=2, d_rank=3, rounds=2, d_epochs=3, g_epochs=2,
        d_batch_pairs=3, d_sample_refresh=2, d_temperature=0.7,
        g_samples_per_positive=2, g_positive_mixture=0.3,
        g_learning_rate=0.025, d_learning_rate=0.018, g_l2=0.013, d_l2=0.017,
        g_init_scale=0.12, d_init_scale=0.17, g_pretrain_epochs=1,
        g_pretrain_candidates=3, g_pretrain_learning_rate=0.03,
        g_pretrain_l2=0.011, threads=1, max_bytes=32 * 2**20,
        dtype="float64", device="cpu", optimizer="sgd", variant="pointwise_mf",
        initialization="uniform_zero_bias", pretraining="generator_bpr_dns",
        pretrain_selection="last_epoch", d_loss_reduction="sum_bce_plus_batch_l2",
        g_reward="two_sigmoid_minus_one", g_proposal="model_positive_mixture",
        catalog_policy="all_input_columns", returned_model="generator")


def binary():
    return sparse.csr_matrix(np.array([[1, 0, 1, 0, 0, 0, 0],
                                      [0, 1, 0, 1, 0, 0, 0],
                                      [0, 0, 1, 0, 1, 0, 0],
                                      [1, 0, 0, 0, 0, 1, 0]], dtype=float))


def arrays(model):
    return [value.detach().numpy().copy() for value in (model.users, model.items, model.bias)]


def assign(model, values):
    with torch.no_grad():
        for target, source in zip((model.users, model.items, model.bias), values):
            target.copy_(torch.tensor(source, dtype=target.dtype))


def fixed(model):
    with torch.no_grad():
        for index, value in enumerate(model.parameters()):
            value.copy_(torch.linspace(-0.31 + index * 0.13, 0.42 + index * 0.13,
                                      value.numel(), dtype=value.dtype).reshape(value.shape))


def score(values, user):
    u, v, b = values
    return v @ u[user] + b


def sampled_l2(values, users, items):
    u, v, b = values
    return 0.5 * ((u[users] ** 2).sum() + (v[items] ** 2).sum() + (b[items] ** 2).sum())


def d_oracle(values, users, items, labels, coefficient):
    u, v, b = values
    logits = (u[users] * v[items]).sum(axis=-1) + b[items]
    return np.logaddexp(0, logits).sum() - np.dot(labels, logits) + len(labels) * coefficient * sampled_l2(values, users, items)


def pretrain_oracle(values, user, positive, negative, coefficient):
    u, v, b = values
    margin = np.dot(u[user], v[positive] - v[negative]) + b[positive] - b[negative]
    penalty = 0.5 * ((u[user] ** 2).sum() + (v[positive] ** 2).sum()
        + (v[negative] ** 2).sum() + b[positive] ** 2 + b[negative] ** 2)
    return np.logaddexp(0, -margin) + coefficient * penalty


def finite_grad(values, objective):
    output = [np.zeros_like(value) for value in values]
    epsilon = 1e-6
    for array_index, value in enumerate(values):
        for index in np.ndindex(value.shape):
            plus, minus = deepcopy(values), deepcopy(values)
            plus[array_index][index] += epsilon
            minus[array_index][index] -= epsilon
            output[array_index][index] = (objective(plus) - objective(minus)) / (2 * epsilon)
    return output


def numerical_step(values, objective, rate):
    return [value - rate * gradient for value, gradient in zip(values, finite_grad(values, objective))]


class IRGANControls(unittest.TestCase):
    def test_metadata_and_exact_explicit_parameters(self):
        code = """
import sys
from importlib.abc import MetaPathFinder
class NoTorch(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('EAGER_TORCH')
sys.meta_path.insert(0, NoTorch())
import r01_irgan
assert r01_irgan.METHODS == {'IRGAN'}
assert r01_irgan.RECOVERY_STATUS == 'DETERMINISTIC_FULL_FIT_RESTART'
assert 'torch' not in sys.modules
"""
        paths = [str(ROOT / "MAG_REAL/scripts"), *options.dependency_path]
        subprocess.run([sys.executable, "-I", "-B", "-c", "import sys; sys.path[:0]=" + repr(paths) + ";" + code], check=True)
        p = control_parameters()
        adapter.validate_parameters("IRGAN", p)
        self.assertEqual(adapter.SOURCE_FILES, ("r01_irgan.py",))
        self.assertEqual(adapter.DEPENDENCIES, ("numpy", "scipy", "torch"))
        for key in p:
            missing = dict(p)
            del missing[key]
            with self.assertRaisesRegex(RuntimeError, "EXPLICIT_IRGAN_PARAMETERS"):
                adapter.validate_parameters("IRGAN", missing)
        for key, value in (("optimizer", "adam"), ("returned_model", "discriminator"),
            ("pretrain_selection", "test_best"), ("g_positive_mixture", 1),
            ("g_rank", True), ("d_temperature", 0), ("g_l2", -1),
            ("g_learning_rate", float("nan")), ("dtype", "float16"), ("device", "cuda")):
            with self.assertRaisesRegex(RuntimeError, "IRGAN_PARAMETERS"):
                adapter.validate_parameters("IRGAN", dict(p, **{key: value}))

    def test_mf_discriminator_and_dns_loss_finite_gradients(self):
        model = adapter._make_mf(torch, (2, 4), 2, 0.1, torch.float64)
        fixed(model)
        values = arrays(model)
        users, items = np.array([0, 0, 1, 1]), np.array([1, 2, 0, 2])
        labels = np.array([1., 0., 1., 0.])
        for user in range(2):
            np.testing.assert_allclose(model.all_logits(user).detach(), score(values, user), atol=1e-15, rtol=0)
        loss = adapter._d_loss(torch, model, torch.from_numpy(users), torch.from_numpy(items),
                               torch.from_numpy(labels), 0.13)
        objective = lambda a: d_oracle(a, users, items, labels, 0.13)
        self.assertAlmostEqual(loss.item(), objective(values), places=13)
        loss.backward()
        for parameter, expected in zip(model.parameters(), finite_grad(values, objective)):
            np.testing.assert_allclose(parameter.grad.numpy(), expected, atol=2e-9, rtol=2e-8)
        model.zero_grad(set_to_none=True)
        loss = adapter._pretrain_loss(torch, model, 1, 0, 3, 0.07)
        objective = lambda a: pretrain_oracle(a, 1, 0, 3, 0.07)
        self.assertAlmostEqual(loss.item(), objective(values), places=13)
        loss.backward()
        for parameter, expected in zip(model.parameters(), finite_grad(values, objective)):
            np.testing.assert_allclose(parameter.grad.numpy(), expected, atol=2e-9, rtol=2e-8)

    def test_policy_reward_importance_and_detached_finite_gradient(self):
        generator = adapter._make_mf(torch, (2, 4), 2, 0.1, torch.float64)
        discriminator = adapter._make_mf(torch, (2, 4), 3, 0.1, torch.float64)
        fixed(generator)
        fixed(discriminator)
        values, d_values = arrays(generator), arrays(discriminator)
        logits = score(values, 0)
        logp_np = logits - logsumexp(logits)
        p_np = np.exp(logp_np)
        q_np = 0.65 * p_np
        q_np[[0, 2]] += 0.35 / 2
        positives, samples = torch.tensor([0, 2]), torch.tensor([0, 2, 2, 3])
        logp, prob, proposal = adapter._policy(torch, generator.all_logits(0), positives, 0.35)
        np.testing.assert_allclose(logp.detach(), logp_np, atol=1e-15, rtol=0)
        np.testing.assert_allclose(prob, p_np, atol=1e-15, rtol=0)
        np.testing.assert_allclose(proposal, q_np, atol=1e-15, rtol=0)
        self.assertFalse(prob.requires_grad or proposal.requires_grad)
        reward = 2 * expit(score(d_values, 0)) - 1
        correction = reward[samples.numpy()] * p_np[samples.numpy()] / q_np[samples.numpy()]
        def objective(a):
            l = score(a, 0)
            return -np.mean((l - logsumexp(l))[samples.numpy()] * correction) + 0.09 * sampled_l2(a, 0, samples.numpy())
        loss = adapter._g_loss(torch, generator, discriminator, 0, samples, logp, prob, proposal, 0.09)
        self.assertAlmostEqual(loss.item(), objective(values), places=14)
        loss.backward()
        for parameter, expected in zip(generator.parameters(), finite_grad(values, objective)):
            np.testing.assert_allclose(parameter.grad.numpy(), expected, atol=2e-9, rtol=2e-8)
        self.assertTrue(all(parameter.grad is None for parameter in discriminator.parameters()))
        # Enumerate proposal outcomes. Corrected policy gradient must equal
        # the derivative of sum_i p_i reward_i, not that of p_i squared/q_i.
        enumerated = np.zeros(4)
        for i in range(4):
            enumerated += q_np[i] * (p_np[i] / q_np[i]) * reward[i] * (np.eye(4)[i] - p_np)
        closed = p_np * (reward - np.dot(p_np, reward))
        np.testing.assert_allclose(enumerated, closed, atol=1e-15, rtol=0)
        numerical = np.zeros(4)
        for i in range(4):
            plus, minus = logits.copy(), logits.copy()
            plus[i] += 1e-6
            minus[i] -= 1e-6
            numerical[i] = (np.dot(np.exp(plus-logsumexp(plus)), reward)
                            - np.dot(np.exp(minus-logsumexp(minus)), reward)) / 2e-6
        np.testing.assert_allclose(enumerated, numerical, atol=2e-10, rtol=2e-8)
        # Stable log-softmax retains a finite log probability for an action
        # whose direct exp/softmax probability underflows to zero.
        lp, pp, qq = adapter._policy(torch, torch.tensor([1000., -1000.], dtype=torch.float64),
                                    torch.tensor([1]), 0.25)
        self.assertTrue(torch.isfinite(lp).all())
        self.assertEqual(lp[1].item(), -2000)
        self.assertEqual(pp[1].item(), 0)
        self.assertGreater(qq[1].item(), 0)

    def test_sampling_full_catalogue_dns_ties_and_pair_order(self):
        x = sparse.csr_matrix([[1., 0, 1, 0, 0]])
        model = adapter._make_mf(torch, x.shape, 1, 0.1, torch.float64)
        assign(model, [np.zeros((1, 1)), np.zeros((5, 1)), np.zeros(5)])
        class FixedRanks:
            def integers(self, high, size, dtype):
                self.high = high
                return np.array([2, 0, 1], dtype=dtype)
        rng = FixedRanks()
        selected = adapter._dns_samples(torch, model, x, rng, 3, GO)
        self.assertEqual(rng.high, 3)
        np.testing.assert_array_equal(selected, [4, 4])  # first draw wins a tie
        observed = []
        def draw(probability, count, replacement):
            observed.append(probability.numpy().copy())
            self.assertTrue(replacement)
            return torch.full((count,), 4, dtype=torch.int64)
        with patch.object(torch, "multinomial", side_effect=draw):
            selected = adapter._d_samples(torch, model, x, 0.3, GO)
        self.assertEqual(len(observed[0]), 5)
        np.testing.assert_allclose(observed[0], np.full(5, 0.2), atol=1e-15, rtol=0)
        # The D sampler must not mask known positives or cold columns.
        self.assertGreater(observed[0][0], 0)
        self.assertGreater(observed[0][4], 0)
        with torch.no_grad():
            model.bias[0] = 1000
        np.testing.assert_array_equal(adapter._d_samples(torch, model, x, 0.3, GO), [0, 0])
        users, items, labels = adapter._pairs(torch, x, selected, 0, 2)
        np.testing.assert_array_equal(users, [0, 0, 0, 0])
        np.testing.assert_array_equal(items, [0, 4, 2, 4])
        np.testing.assert_array_equal(labels, [1, 0, 1, 0])

    def test_complete_micro_round_against_independent_numerical_sgd(self):
        p = control_parameters()
        p.update(g_rank=1, d_rank=1, rounds=1, d_epochs=1, g_epochs=1,
                 d_batch_pairs=1, g_pretrain_candidates=1)
        x = sparse.csr_matrix([[1., 0.]])
        initial_g = [np.array([[0.2]]), np.array([[0.1], [-0.3]]), np.array([0.04, -0.02])]
        initial_d = [np.array([[-0.1]]), np.array([[0.4], [0.2]]), np.array([-0.03, 0.07])]
        expected_g = numerical_step(initial_g,
            lambda a: pretrain_oracle(a, 0, 0, 1, p["g_pretrain_l2"]), p["g_pretrain_learning_rate"])
        expected_d = numerical_step(initial_d,
            lambda a: d_oracle(a, np.array([0, 0]), np.array([0, 1]), np.array([1., 0.]), p["d_l2"]), p["d_learning_rate"])
        logits = score(expected_g, 0)
        probability = np.exp(logits - logsumexp(logits))
        proposal = (1-p["g_positive_mixture"]) * probability
        proposal[0] += p["g_positive_mixture"]
        corrected = (2 * expit(score(expected_d, 0)) - 1) * probability / proposal
        def g_objective(a):
            l = score(a, 0)
            return -np.mean((l-logsumexp(l)) * corrected) + p["g_l2"] * sampled_l2(a, 0, np.array([0, 1]))
        expected_g = numerical_step(expected_g, g_objective, p["g_learning_rate"])
        original_make = adapter._make_mf
        models = []
        def make(*args):
            model = original_make(*args)
            assign(model, initial_g if not models else initial_d)
            models.append(model)
            return model
        draws = [torch.tensor([1]), torch.tensor([0, 1])]
        with patch.object(adapter, "_make_mf", side_effect=make), patch.object(torch, "multinomial", side_effect=lambda *a, **k: draws.pop(0)):
            result = adapter.fit("IRGAN", x, seed=18, stop=GO, **p)
        self.assertFalse(draws)
        for actual, expected in zip(arrays(models[0]), expected_g):
            np.testing.assert_allclose(actual, expected, atol=3e-10, rtol=3e-9)
        for actual, expected in zip(arrays(models[1]), expected_d):
            np.testing.assert_allclose(actual, expected, atol=3e-10, rtol=3e-9)
        np.testing.assert_allclose(result(0), score(expected_g, 0), atol=3e-10, rtol=3e-9)

    def test_alternation_updates_only_its_model_and_returns_generator(self):
        p, x = control_parameters(), binary()
        models, sequence = [], []
        original_make, original_step = adapter._make_mf, adapter._step
        def make(*args):
            model = original_make(*args)
            models.append(model)
            return model
        def step(torch_arg, model, loss, rate, stop):
            which = 0 if model is models[0] else 1
            other = arrays(models[1-which])
            original_step(torch_arg, model, loss, rate, stop)
            for before, after in zip(other, arrays(models[1-which])):
                np.testing.assert_array_equal(before, after)
            sequence.append(which)
        with patch.object(adapter, "_make_mf", side_effect=make), patch.object(adapter, "_step", side_effect=step), patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("DENSE_INPUT")):
            result = adapter.fit("IRGAN", x, seed=19, stop=GO, **p)
        d_per_round = p["d_epochs"] * math.ceil(x.nnz / p["d_batch_pairs"])
        g_per_round = p["g_epochs"] * x.shape[0]
        self.assertEqual(sequence, [0] * x.nnz * p["g_pretrain_epochs"]
                         + ([1] * d_per_round + [0] * g_per_round) * p["rounds"])
        self.assertIs(result.model, models[0])
        self.assertTrue(all(a.data_ptr() != b.data_ptr() for a, b in zip(models[0].parameters(), models[1].parameters())))
        for user in range(x.shape[0]):
            np.testing.assert_allclose(result(user), score(arrays(models[0]), user), atol=1e-15, rtol=0)
            self.assertEqual(result(user).shape, (x.shape[1],))
        self.assertEqual(result.info["d_updates"], d_per_round * p["rounds"])
        self.assertEqual(result.info["g_updates"], g_per_round * p["rounds"])
        self.assertEqual(result.info["d_sample_refreshes"], p["rounds"] * math.ceil(p["d_epochs"]/p["d_sample_refresh"]))
        self.assertEqual(result.info["positive_edges"], x.nnz)
        self.assertFalse(result.info["checkpoint"])

    def test_seed_restart_float32_cold_column_and_runtime_restore(self):
        p, x = control_parameters(), binary()
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        before_rng = torch.random.get_rng_state().clone()
        before_numpy = np.random.get_state()
        before_deterministic = torch.are_deterministic_algorithms_enabled()
        try:
            first = adapter.fit("IRGAN", x, seed=25, stop=GO, **p)
            second = adapter.fit("IRGAN", x, seed=25, stop=GO, **p)
            third = adapter.fit("IRGAN", x, seed=26, stop=GO, **p)
            for user in range(x.shape[0]):
                np.testing.assert_array_equal(first(user), second(user))
                self.assertTrue(np.isfinite(first(user)[-1]))
            self.assertFalse(np.array_equal(first(0), third(0)))
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertEqual(torch.are_deterministic_algorithms_enabled(), before_deterministic)
            self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
            for a, b in zip(before_numpy, np.random.get_state()):
                np.testing.assert_array_equal(a, b)
            p["dtype"] = "float32"
            single = adapter.fit("IRGAN", x.astype(np.float32), seed=25, stop=GO, **p)
            self.assertEqual(single(0).dtype, np.dtype("float32"))
            self.assertTrue(np.isfinite(single(0)).all())
        finally:
            torch.set_num_threads(old_threads)

    def test_memory_invalid_data_and_early_stop_before_model_creation(self):
        p, x = control_parameters(), binary()
        required = adapter.memory_estimate(x.shape, x.nnz, p)
        with patch.object(adapter, "_make_mf", side_effect=AssertionError("EARLY_ALLOCATION")):
            with self.assertRaisesRegex(RuntimeError, "IRGAN_MEMORY_BUDGET"):
                adapter.fit("IRGAN", x, seed=9, stop=GO, **dict(p, max_bytes=required-1))
            with self.assertRaises(InterruptedError):
                adapter.fit("IRGAN", x, seed=9, stop=lambda: True, **p)
        result = adapter.fit("IRGAN", x, seed=9, stop=GO, **dict(p, max_bytes=required))
        self.assertEqual(result.info["memory_estimate_bytes"], required)
        bad = [sparse.csr_matrix([[1+2j, 0]]), sparse.csr_matrix([[np.nan, 0]]),
               sparse.csr_matrix([[2., 0]]), sparse.csr_matrix([[0., 0]]),
               sparse.csr_matrix([[1., 1.]])]
        for matrix in bad:
            with self.assertRaises(RuntimeError):
                adapter.fit("IRGAN", matrix, seed=9, stop=GO, **p)
        for user in (-1, x.shape[0], True):
            with self.assertRaisesRegex(RuntimeError, "IRGAN_USER"):
                result(user)

    def test_interruption_restores_rng_and_full_fit_restart(self):
        p, x = control_parameters(), binary()
        before = torch.random.get_rng_state().clone()
        old_threads = torch.get_num_threads()
        calls = 0
        def stop():
            nonlocal calls
            calls += 1
            return calls >= 30
        with self.assertRaises(InterruptedError):
            adapter.fit("IRGAN", x, seed=32, stop=stop, **p)
        self.assertEqual(calls, 30)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(), old_threads)
        restart = adapter.fit("IRGAN", x, seed=32, stop=GO, **p)
        clean = adapter.fit("IRGAN", x, seed=32, stop=GO, **p)
        np.testing.assert_array_equal(restart(0), clean(0))
        state = {"stop": False}
        final = adapter.fit("IRGAN", x, seed=32, stop=lambda: state["stop"], **p)
        state["stop"] = True
        with self.assertRaises(InterruptedError):
            final(0)
        state["stop"] = False
        with torch.no_grad():
            final.model.bias[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "IRGAN_NONFINITE_SCORE"):
            final(0)

    def test_corrupt_csr_indices_refused_before_model_creation(self):
        p = control_parameters()
        for column in (-1, 3):
            broken = sparse.csr_matrix((np.array([1.]), np.array([column]),
                                        np.array([0, 1])), shape=(1, 3))
            with self.subTest(column=column), patch.object(adapter, "_make_mf",
                    side_effect=AssertionError("MALFORMED_INPUT_REACHED_TORCH")):
                with self.assertRaisesRegex(RuntimeError, "IRGAN_MATRIX"):
                    adapter.fit("IRGAN", broken, seed=4, stop=GO, **p)


if __name__ == "__main__":
    print("ENV", "torch=" + torch.__version__, "numpy=" + np.__version__,
          "scipy=" + __import__("scipy").__version__, flush=True)
    unittest.main(argv=[sys.argv[0], *remainder], verbosity=2)
