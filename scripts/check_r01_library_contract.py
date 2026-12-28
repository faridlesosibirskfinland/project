"""Tiny R01 RecBole controls. No scientific defaults, full-data run or admission."""
import argparse
from contextlib import closing
import copy
import hashlib
import json
import os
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
sys.path[:0] = [str(ROOT / "MAG_REAL/scripts"), str(ROOT / "scripts")]

import numpy as np
from scipy import sparse
import torch
import r01_library_contract as contract
from library_engine import Worker, Interaction
from library_catalog import scorer

GO = lambda: False


def control_parameters(method):
    """Explicit small control recipe, never a registered study configuration."""
    value = dict(learner="adam", learning_rate=0.003, weight_decay=0.0,
                 clip_grad_norm=None, enable_amp=False, enable_scaler=False, shuffle=True,
                 train_neg_sample_args=None)
    if method in {"NeuMF", "NGCF"}:
        value["train_neg_sample_args"] = dict(distribution="uniform", sample_num=1,
            alpha=1.0, dynamic=False, candidate_num=0)
    if method == "NeuMF":
        value.update(mf_embedding_size=3, mlp_embedding_size=3, mlp_hidden_size=[8, 4],
            dropout_prob=0.1, mf_train=True, mlp_train=True, use_pretrain=False,
            mf_pretrain_path=None, mlp_pretrain_path=None)
    elif method == "RecVAE":
        value.update(hidden_dimension=8, latent_dimension=3, dropout_prob=0.2,
            beta=0.2, gamma=0.005, mixture_weights=[0.15, 0.75, 0.1], n_enc_epochs=1, n_dec_epochs=1)
    elif method == "DiffRec":
        value.update(noise_schedule="linear", noise_scale=0.001, noise_min=0.001,
            noise_max=0.02, sampling_noise=True, sampling_steps=2, reweight=True,
            mean_type="x0", steps=3, history_num_per_term=2, beta_fixed=True,
            dims_dnn=[8], embedding_size=4, norm=False, mlp_act_func="tanh",
            **{"time-aware": False, "w_max": 1.0, "w_min": 0.1})
    elif method == "NGCF":
        value.update(embedding_size=4, hidden_size_list=[4, 3], node_dropout=0.1,
                     message_dropout=0.1, reg_weight=0.0001)
    else:
        raise ValueError(method)
    return value


def matrix():
    # Last column is a known historical item with zero positive training edges.
    return sparse.csr_matrix(np.array([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0],
                                      [0, 0, 1, 1, 0], [1, 0, 0, 1, 0]], dtype=float))


def write_train(root, x):
    area = root / "train"
    area.mkdir(parents=True)
    with (area / "train.inter").open("x", encoding="ascii", newline="\n") as stream:
        stream.write("user_id:token\titem_id:token\n")
        for user, item in zip(*x.nonzero(), strict=True):
            stream.write(f"u{user}\ti{item}\n")
    for kind, field, prefix, count in (("user", "user_id", "u", x.shape[0]),
                                      ("item", "item_id", "i", x.shape[1])):
        (area / ("train." + kind)).write_text(field + ":token\n" +
            "".join(prefix + str(i) + "\n" for i in range(count)), encoding="ascii")


class LibraryContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r01_library_controls_", dir=ROOT / "logs")
        self.root = Path(self.tmp.name)
        self.old_cwd = Path.cwd()
        os.chdir(self.root)  # Keep the native trainer's diagnostic TensorBoard output isolated.

    def tearDown(self):
        os.chdir(self.old_cwd)
        self.tmp.cleanup()

    def test_strict_schemas_and_registered_request_binding(self):
        for method in sorted(contract.METHODS):
            params = control_parameters(method)
            contract.validate_parameters(method, params)
            for name in params:
                with self.subTest(method=method, missing=name), self.assertRaises(RuntimeError):
                    short = copy.deepcopy(params)
                    del short[name]
                    contract.validate_parameters(method, short)
            with self.assertRaises(RuntimeError):
                contract.validate_parameters(method, dict(params, unrelated=1))
            bound = contract.request_binding(method, seed=3, epochs=1, batch=4, params=params, gpu=False)
            self.assertIn("trainer/trainer.py", dict(bound["release"]["sources"]))
            self.assertIn("heldout.py", bound["project_sources"])
            changed = contract.request_binding(method, seed=3, epochs=2, batch=4, params=params, gpu=False)
            self.assertNotEqual(bound, changed)
        with self.assertRaisesRegex(RuntimeError, "R01_LIBRARY_PARAMETERS"):
            contract.validate_parameters("DiffRec", dict(control_parameters("DiffRec"), mlp_act_func="leaky_relu"))
        with self.assertRaisesRegex(RuntimeError, "R01_LIBRARY_OPTIMIZER"):
            contract.validate_parameters("NGCF", dict(control_parameters("NGCF"), learner="sparse_adam"))
        with self.assertRaisesRegex(RuntimeError, "LISTWISE_SHUFFLE"):
            contract.validate_parameters("RecVAE", dict(control_parameters("RecVAE"), shuffle=False))

    def test_native_invalid_diffrec_settings_refused_without_substitution(self):
        valid = control_parameters("DiffRec")
        for update in (dict(steps=1, sampling_steps=0), dict(embedding_size=1),
                       dict(noise_scale=0.0, sampling_steps=1)):
            bad = dict(valid, **update)
            original = copy.deepcopy(bad)
            with self.subTest(update=update), self.assertRaisesRegex(RuntimeError, "R01_DIFFREC_NATIVE_CONFIGURATION"):
                contract.validate_parameters("DiffRec", bad)
            self.assertEqual(bad, original)
        zero_noise = dict(valid, noise_scale=0.0, sampling_steps=0, steps=1)
        contract.validate_parameters("DiffRec", zero_noise)

    def test_full_catalog_actual_native_scores_and_effective_configuration(self):
        x = matrix()
        previous_aliases = {key: (key in np.__dict__, np.__dict__.get(key))
                            for key in ("float", "int", "complex", "unicode", "long")}
        for method in sorted(contract.METHODS):
            with self.subTest(method=method):
                root = self.root / method
                write_train(root, x)
                original = {p.name: p.read_bytes() for p in (root / "train").iterdir()}
                with patch.object(sys, "argv", ["control", "--learning_rate=999", "--epochs=999", "--data_path=/outside"]):
                    worker = Worker(root, method, 3, 4, control_parameters(method), False,
                                    r01_catalog=x.shape, epochs=1)
                try:
                    self.assertEqual(worker.data.item_num, x.shape[1] + 1)
                    self.assertEqual(len(worker.data.inter_feat), x.nnz)
                    self.assertEqual(worker.c["epochs"], 1)
                    self.assertEqual(worker.c["learning_rate"], 0.003)
                    self.assertEqual(worker.effective_configuration["values"]["epochs"], 1)
                    self.assertEqual(worker.effective_training["requested_batch"], 4)
                    self.assertEqual(worker.effective_training["loader_step"], worker.loader.step)
                    before = [p.detach().clone() for p in worker.model.parameters()]
                    worker.epoch(GO)
                    self.assertTrue(any(not torch.equal(p, q) for p, q in zip(before, worker.model.parameters(), strict=True)))
                    uid = int(worker.data.token2id("user_id", "u1"))
                    cold = int(worker.data.token2id("item_id", "i4"))
                    query = Interaction({"user_id": torch.tensor([uid])})
                    rng = torch.get_rng_state()
                    actual = worker.scores(query)
                    self.assertEqual(actual.shape, (1, x.shape[1]))
                    self.assertTrue(np.isfinite(actual).all())
                    torch.set_rng_state(rng)
                    with torch.no_grad():
                        if method == "NeuMF":
                            expected = worker.model.predict(Interaction({"user_id": torch.tensor([uid]),
                                                                           "item_id": torch.tensor([cold])})).item()
                        else:
                            expected = worker.model.full_sort_predict(query).reshape(1, worker.data.item_num)[0, cold].item()
                    self.assertEqual(actual[0, cold - 1], expected)
                    self.assertNotEqual(actual[0, cold - 1], 0.0)
                    self.assertEqual({p.name: p.read_bytes() for p in (root / "train").iterdir()}, original)
                    if method == "NGCF":
                        dense = np.zeros((worker.data.user_num + worker.data.item_num,) * 2)
                        for user, item in zip(*x.nonzero(), strict=True):
                            u = int(worker.data.token2id("user_id", "u" + str(user)))
                            i = int(worker.data.token2id("item_id", "i" + str(item))) + worker.data.user_num
                            dense[u, i] = dense[i, u] = 1
                        scale = (dense.sum(axis=1) + 1e-7) ** -0.5
                        oracle = dense * scale[:, None] * scale[None, :]
                        np.testing.assert_allclose(worker.model.norm_adj_matrix.to_dense().cpu().numpy(), oracle,
                                                   atol=2e-8, rtol=2e-7)
                finally:
                    worker.close()
        self.assertEqual(previous_aliases, {key: (key in np.__dict__, np.__dict__.get(key)) for key in previous_aliases})

    def test_epoch_checkpoint_replays_model_optimizers_and_loader(self):
        x = matrix()
        for method in sorted(contract.METHODS):
            with self.subTest(method=method):
                root = self.root / method
                write_train(root, x)
                params = control_parameters(method)
                worker = Worker(root, method, 7, 4, params, False, r01_catalog=x.shape, epochs=2)
                checkpoint = root / "epoch.pt"
                try:
                    worker.epoch(GO)
                    worker.save(checkpoint)
                    expected_loss = worker.epoch(GO)
                    expected = {key: value.detach().clone() for key, value in worker.model.state_dict().items()}
                finally:
                    worker.close()
                worker = Worker(root, method, 7, 4, params, False, r01_catalog=x.shape, epochs=2)
                try:
                    worker.restore(checkpoint)
                    actual_loss = worker.epoch(GO)
                    np.testing.assert_array_equal(actual_loss, expected_loss)
                    for key, value in expected.items():
                        self.assertTrue(torch.equal(worker.model.state_dict()[key], value), key)
                    self.assertEqual(worker.epochs, 2)
                finally:
                    worker.close()

    def test_diffrec_native_stochastic_scoring_resume_and_repeat(self):
        x = matrix()
        params = dict(seed=11, epochs=1, batch=4, params=control_parameters("DiffRec"), gpu=False)
        with scorer(self.root / "predictions.sqlite", "scoring-control", "DiffRec", x, GO, **params) as score:
            expected = [score(row).copy() for row in range(x.shape[0])]
            np.testing.assert_array_equal(score(1), expected[1])
            self.assertTrue(score.effective_configuration["values"]["sampling_noise"])
            self.assertEqual(score.effective_configuration["values"]["sampling_steps"], 2)
        with scorer(self.root / "predictions.sqlite", "scoring-control", "DiffRec", x, GO, **params) as score:
            # Rows zero and one represent previously durable prediction rows.
            np.testing.assert_array_equal(score(2), expected[2])
            np.testing.assert_array_equal(score(3), expected[3])

    def test_empty_popularity_support_rejected_before_sampling(self):
        x = sparse.csr_matrix(np.array([[1, 1, 0], [1, 0, 0]], dtype=float))
        root = self.root / "popularity"
        write_train(root, x)
        params = control_parameters("NGCF")
        params["train_neg_sample_args"]["distribution"] = "popularity"
        had_alias = "float" in np.__dict__
        old_alias = np.__dict__.get("float")
        with patch("library_engine.create_samplers", side_effect=AssertionError("entered unsafe rejection sampler")):
            with self.assertRaisesRegex(RuntimeError, "R01_NEGATIVE_SUPPORT"):
                Worker(root, "NGCF", 3, 4, params, False, r01_catalog=x.shape, epochs=1)
        self.assertEqual("float" in np.__dict__, had_alias)
        self.assertIs(np.__dict__.get("float"), old_alias)

    def test_dynamic_negative_sampling_binds_model_and_replays_checkpoint(self):
        x = matrix()
        for method in ("NeuMF", "NGCF"):
            with self.subTest(method=method):
                root = self.root / method
                write_train(root, x)
                params = control_parameters(method)
                params["train_neg_sample_args"].update(dynamic=True, candidate_num=3)
                worker = Worker(root, method, 13, 4, params, False, r01_catalog=x.shape, epochs=2)
                checkpoint = root / "dynamic.pt"
                try:
                    self.assertIs(worker.loader.model, worker.model)
                    worker.epoch(GO)
                    worker.save(checkpoint)
                    expected_loss = worker.epoch(GO)
                    expected = {key: value.detach().clone() for key, value in worker.model.state_dict().items()}
                finally:
                    worker.close()
                worker = Worker(root, method, 13, 4, params, False, r01_catalog=x.shape, epochs=2)
                try:
                    worker.restore(checkpoint)
                    np.testing.assert_array_equal(worker.epoch(GO), expected_loss)
                    for key, value in expected.items():
                        self.assertTrue(torch.equal(worker.model.state_dict()[key], value), key)
                finally:
                    worker.close()


if __name__ == "__main__":
    (ROOT / "logs").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    print("PURPOSE: four R01 RecBole routes, cold catalog, explicit config and exact recovery; tiny controls only", flush=True)
    unittest.main(argv=[sys.argv[0], *remainder])
