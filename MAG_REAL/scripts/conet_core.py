"""Independent NumPy implementation of the basic CoNet computation.

Implementation target and sources (checked 2026-12-28)
----------------------------------------------------
Hu, Zhang, Yang, CIKM 2018, DOI 10.1145/3269206.3271684, sections
2.2, 4.1, 4.2 and 4.4; https://njuhugn.github.io/pdf/conet-cikm18.pdf
and https://arxiv.org/abs/1804.06769v3 .  The author's implementation:
https://github.com/njuhugn/CoNet/blob/f6ded0fc21b35ec4681971b44be078bdc2d7dfc9/CoNet_mtl_cross_1223hid/model.py
https://github.com/njuhugn/CoNet/blob/f6ded0fc21b35ec4681971b44be078bdc2d7dfc9/README.md

The paper shares the user matrix and each bidirectional transfer matrix H.
Each domain has its own item matrix, dense layers and ReLU activations.
The author's code applies cross connections at transitions 1..cross_layers,
including the transition from concatenated embeddings.  It uses two output
logits with biases (positive class 0), rather than the paper's one-logit
notation.  We preserve that parameterization: replacing it with one sigmoid
would preserve probabilities but change parameter/optimizer updates.
Single-domain inference disables cross connections, as in the author's
valid_model_app/news; joint training uses both streams.  The two rows joined
by a cross connection need not have the same user, but their IDs must refer
to the SAME user namespace.  No pairing rule is selected here.

This module computes the SUM of the binary cross-entropies; task weights
apply only to the joint pass, as in the author's code.  Single-domain passes
use unit loss weights.  It
supports the author's SGD or TensorFlow-1-style Adam update, with independent
optimizer slots for joint/A-only/B-only passes.  Masked padding is an explicit
extension: an absent row has no embedding, activation, loss or gradient.
Per-parameter clipping, if requested, operates on the aggregated dense
gradient.  This is NOT TensorFlow IndexedSlices clipping before duplicate
aggregation.  float64/PCG64 are used; bitwise TensorFlow reproduction is not
claimed.  All sizes, initialization and optimizer settings are explicit.

Rights: the inspected author repository root, README and model header did
not expose a code license.  The PDF has an ACM notice limiting redistribution;
arXiv lists its nonexclusive distribution license.  No author code, PDF,
dataset, weights or long quotations are bundled.  This file is newly written
from the mathematical mechanism; these source/rights notes are retained here.
License references: https://arxiv.org/licenses/nonexclusive-distrib/1.0/
and https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository

Scope: numerical component only, not a qualified method, data adapter,
negative sampler, published training schedule, scientific budget or release.
The old Q10 implementation and scientific admission gate are unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


_FORMAT = "MAG_CONET_COMPONENT_1"
_MODES = ("joint", "a", "b")


def _require(condition, code):
    if not condition:
        raise ValueError(code)


@dataclass(frozen=True)
class Config:
    """Explicit settings; none are scientific recommendations or defaults.

    ``hidden`` contains the output widths of successive dense transitions;
    their input width is user_dim + item_dim.  ``cross_layers`` is the number
    of first transitions with shared H.  ``task_weights`` is (A, B).
    ``clip_norm=None`` disables gradient clipping.  Adam uses
    lr*sqrt(1-beta2**t)/(1-beta1**t)*m/(sqrt(v)+epsilon), like TF1 Adam.
    """

    users: int
    items_a: int
    items_b: int
    user_dim: int
    item_dim: int
    hidden: tuple[int, ...]
    cross_layers: int
    init_std: float
    seed: int
    optimizer: str
    learning_rate: float
    beta1: float
    beta2: float
    epsilon: float
    clip_norm: float | None
    task_weights: tuple[float, float]

    def __post_init__(self):
        for key in ("users", "items_a", "items_b", "user_dim", "item_dim"):
            value = getattr(self, key)
            _require(type(value) is int and value > 0, "CONFIG_" + key.upper())
        _require(type(self.hidden) is tuple and len(self.hidden) > 0, "CONFIG_HIDDEN")
        _require(all(type(x) is int and x > 0 for x in self.hidden), "CONFIG_HIDDEN")
        _require(type(self.cross_layers) is int and 0 < self.cross_layers <= len(self.hidden),
                 "CONFIG_CROSS_LAYERS")
        _require(type(self.seed) is int and self.seed >= 0, "CONFIG_SEED")
        _require(self.optimizer in ("sgd", "adam"), "CONFIG_OPTIMIZER")
        for key in ("init_std", "learning_rate", "epsilon"):
            value = getattr(self, key)
            _require(type(value) in (float, int) and math.isfinite(value) and value > 0,
                     "CONFIG_" + key.upper())
        for key in ("beta1", "beta2"):
            value = getattr(self, key)
            _require(type(value) in (float, int) and math.isfinite(value) and 0 <= value < 1,
                     "CONFIG_" + key.upper())
        _require(self.clip_norm is None or
                 (type(self.clip_norm) in (float, int) and
                  math.isfinite(self.clip_norm) and self.clip_norm > 0), "CONFIG_CLIP")
        _require(type(self.task_weights) is tuple and len(self.task_weights) == 2,
                 "CONFIG_TASK_WEIGHTS")
        _require(all(type(x) in (float, int) and math.isfinite(x) and x >= 0
                     for x in self.task_weights) and sum(self.task_weights) > 0,
                 "CONFIG_TASK_WEIGHTS")


@dataclass(frozen=True)
class Batch:
    """Equal-length domain rows, with Boolean masks and binary training labels.

    User IDs in A and B use one externally established namespace.  Item IDs
    are domain-local.  Masked IDs/labels are ignored, never used as negatives.
    The caller owns train-only negative sampling and cross-domain pairing.
    """

    users_a: np.ndarray
    items_a: np.ndarray
    labels_a: np.ndarray
    mask_a: np.ndarray
    users_b: np.ndarray
    items_b: np.ndarray
    labels_b: np.ndarray
    mask_b: np.ndarray

    def take(self, rows):
        return Batch(**{key: np.asarray(value)[rows] for key, value in vars(self).items()})


def _canonical(batch, config):
    _require(isinstance(batch, Batch), "BATCH_TYPE")
    result = {}
    length = None
    for domain in ("a", "b"):
        mask = np.asarray(getattr(batch, "mask_" + domain))
        _require(mask.ndim == 1 and mask.dtype == np.bool_, "BATCH_MASK")
        if length is None:
            length = len(mask)
        _require(len(mask) == length and length > 0, "BATCH_LENGTH")
        result["mask_" + domain] = mask.copy()
        for field, bound in (("users", config.users),
                             ("items", getattr(config, "items_" + domain))):
            value = np.asarray(getattr(batch, field + "_" + domain))
            _require(value.shape == (length,) and value.dtype.kind in "iu", "BATCH_IDS")
            _require(np.all((value[mask] >= 0) & (value[mask] < bound)), "BATCH_ID_RANGE")
            result[field + "_" + domain] = np.where(mask, value, 0).astype(np.int64)
        labels = np.asarray(getattr(batch, "labels_" + domain), dtype=np.float64)
        _require(labels.shape == (length,), "BATCH_LABEL_SHAPE")
        _require(np.all(np.isfinite(labels[mask])) and
                 np.all((labels[mask] == 0) | (labels[mask] == 1)), "BATCH_LABELS")
        result["labels_" + domain] = np.where(mask, labels, 0)
    _require(result["mask_a"].any() or result["mask_b"].any(), "BATCH_EMPTY")
    return Batch(**result)


def _check_mode(batch, mode):
    _require(mode in _MODES, "MODE")
    has_a, has_b = batch.mask_a.any(), batch.mask_b.any()
    if mode == "joint":
        _require(has_a and has_b, "JOINT_REQUIRES_BOTH_DOMAINS")
    elif mode == "a":
        _require(has_a and not has_b, "A_ONLY_REQUIRES_A_MASK")
    else:
        _require(has_b and not has_a, "B_ONLY_REQUIRES_B_MASK")


class CoNet:
    """Basic CoNet forward, analytic backpropagation and transactional updates."""

    def __init__(self, config: Config):
        _require(isinstance(config, Config), "CONFIG_TYPE")
        self.config = config
        self.rng = np.random.Generator(np.random.PCG64(config.seed))
        self.params = {}
        shapes = {"P": (config.users, config.user_dim)}
        widths = (config.user_dim + config.item_dim,) + config.hidden
        for domain in ("a", "b"):
            shapes["Q_" + domain] = (getattr(config, "items_" + domain), config.item_dim)
            for layer, (left, right) in enumerate(zip(widths, widths[1:])):
                shapes[f"W_{domain}_{layer}"] = (left, right)
                shapes[f"b_{domain}_{layer}"] = (right,)
            shapes["O_" + domain] = (widths[-1], 2)
            shapes["o_" + domain] = (2,)
        for layer in range(config.cross_layers):
            shapes[f"H_{layer}"] = (widths[layer], widths[layer + 1])
        for name, shape in shapes.items():
            self.params[name] = self.rng.normal(0.0, config.init_std, shape)
        self.optimizers = {mode: {"steps": 0, "m": {}, "v": {}} for mode in _MODES}
        self.steps = 0

    def _active_keys(self, mode):
        domains = ("a", "b") if mode == "joint" else (mode,)
        return [name for name in self.params if name == "P" or
                (mode == "joint" and name.startswith("H_")) or
                any(name == "Q_" + d or name == "O_" + d or name == "o_" + d or
                    name.startswith("W_" + d + "_") or name.startswith("b_" + d + "_")
                    for d in domains)]

    def _forward(self, batch, mode):
        p = self.params
        masks = {d: getattr(batch, "mask_" + d)[:, None] for d in ("a", "b")}
        current = {}
        for d in ("a", "b"):
            current[d] = np.concatenate((p["P"][getattr(batch, "users_" + d)],
                                         p["Q_" + d][getattr(batch, "items_" + d)]), axis=1)
            current[d] *= masks[d]
        activations = [current]
        preactivations = []
        for layer in range(len(self.config.hidden)):
            before, after = {}, {}
            for d, other in (("a", "b"), ("b", "a")):
                value = current[d] @ p[f"W_{d}_{layer}"] + p[f"b_{d}_{layer}"]
                if mode == "joint" and layer < self.config.cross_layers:
                    value += current[other] @ p[f"H_{layer}"]
                before[d] = value
                after[d] = np.maximum(value, 0.0) * masks[d]
            preactivations.append(before)
            activations.append(after)
            current = after
        logits, probs = {}, {}
        for d in ("a", "b"):
            logits[d] = current[d] @ p["O_" + d] + p["o_" + d]
            _require(np.isfinite(logits[d]).all(), "NONFINITE_FORWARD")
            shifted = logits[d] - logits[d].max(axis=1, keepdims=True)
            values = np.exp(shifted)
            probs[d] = values / values.sum(axis=1, keepdims=True)
        return logits, probs, activations, preactivations

    def probabilities(self, batch: Batch, *, mode: str):
        """Two classes [positive, negative]; inactive rows return NaN."""
        batch = _canonical(batch, self.config)
        _check_mode(batch, mode)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            _, probs, _, _ = self._forward(batch, mode)
        return {d: np.where(getattr(batch, "mask_" + d)[:, None], probs[d], np.nan)
                for d in ("a", "b")}

    def predict(self, domain: str, users, items):
        """Author-style single-domain inference, without labels or other items."""
        _require(domain in ("a", "b"), "DOMAIN")
        users, items = np.asarray(users), np.asarray(items)
        _require(users.ndim == 1, "BATCH_IDS")
        n = len(users)
        values = {}
        for d in ("a", "b"):
            values["users_" + d] = users if d == domain else np.zeros(n, dtype=np.int64)
            values["items_" + d] = items if d == domain else np.zeros(n, dtype=np.int64)
            values["labels_" + d] = np.zeros(n)
            values["mask_" + d] = np.full(n, d == domain, dtype=bool)
        return self.probabilities(Batch(**values), mode=domain)[domain][:, 0]

    def loss_and_gradients(self, batch: Batch, *, mode: str):
        batch = _canonical(batch, self.config)
        _check_mode(batch, mode)
        p, cfg = self.params, self.config
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            logits, probs, activations, preactivations = self._forward(batch, mode)
            gradients = {key: np.zeros_like(value) for key, value in p.items()}
            upstream, loss = {}, 0.0
            weights = cfg.task_weights if mode == "joint" else (1.0, 1.0)
            for d, weight in zip(("a", "b"), weights):
                mask = getattr(batch, "mask_" + d)
                targets = (1 - getattr(batch, "labels_" + d)).astype(np.int64)
                rows = np.arange(len(mask))
                shifted = logits[d] - logits[d].max(axis=1, keepdims=True)
                log_norm = np.log(np.exp(shifted).sum(axis=1))
                loss += float(weight * (log_norm[mask] - shifted[rows[mask], targets[mask]]).sum())
                derivative = probs[d].copy()
                derivative[rows, targets] -= 1.0
                derivative *= (mask * weight)[:, None]
                gradients["O_" + d] = activations[-1][d].T @ derivative
                gradients["o_" + d] = derivative.sum(axis=0)
                upstream[d] = derivative @ p["O_" + d].T
            for layer in reversed(range(len(cfg.hidden))):
                dz = {d: upstream[d] * (preactivations[layer][d] > 0) *
                      getattr(batch, "mask_" + d)[:, None] for d in ("a", "b")}
                preceding = {}
                for d, other in (("a", "b"), ("b", "a")):
                    gradients[f"W_{d}_{layer}"] = activations[layer][d].T @ dz[d]
                    gradients[f"b_{d}_{layer}"] = dz[d].sum(axis=0)
                    preceding[d] = dz[d] @ p[f"W_{d}_{layer}"].T
                    if mode == "joint" and layer < cfg.cross_layers:
                        gradients[f"H_{layer}"] += activations[layer][other].T @ dz[d]
                        preceding[d] += dz[other] @ p[f"H_{layer}"].T
                upstream = preceding
            for d in ("a", "b"):
                mask = getattr(batch, "mask_" + d)
                np.add.at(gradients["P"], getattr(batch, "users_" + d)[mask],
                          upstream[d][mask, :cfg.user_dim])
                np.add.at(gradients["Q_" + d], getattr(batch, "items_" + d)[mask],
                          upstream[d][mask, cfg.user_dim:])
        _require(math.isfinite(loss) and all(np.isfinite(x).all() for x in gradients.values()),
                 "NONFINITE_GRADIENT")
        return loss, gradients

    def train_step(self, batch: Batch, *, mode: str):
        """Apply one explicit minibatch.  A failed calculation changes no state."""
        loss, gradients = self.loss_and_gradients(batch, mode=mode)
        cfg, old = self.config, self.optimizers[mode]
        tick = old["steps"] + 1
        new_params, new_m, new_v = {}, {}, {}
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for name in self._active_keys(mode):
                gradient = gradients[name]
                if cfg.clip_norm is not None:
                    scale = float(np.abs(gradient).max())
                    if scale:
                        scaled_norm = float(np.linalg.norm(gradient / scale))
                        factor = min(1.0, (cfg.clip_norm / scale) / scaled_norm)
                        gradient = gradient * factor
                if cfg.optimizer == "adam":
                    prior_m = old["m"].get(name, np.zeros_like(gradient))
                    prior_v = old["v"].get(name, np.zeros_like(gradient))
                    new_m[name] = cfg.beta1 * prior_m + (1 - cfg.beta1) * gradient
                    new_v[name] = cfg.beta2 * prior_v + (1 - cfg.beta2) * gradient ** 2
                    rate = cfg.learning_rate * math.sqrt(1 - cfg.beta2 ** tick) / (1 - cfg.beta1 ** tick)
                    update = rate * new_m[name] / (np.sqrt(new_v[name]) + cfg.epsilon)
                else:
                    update = cfg.learning_rate * gradient
                new_params[name] = self.params[name] - update
            _require(all(np.isfinite(x).all() for x in
                         [*new_params.values(), *new_m.values(), *new_v.values()]), "NONFINITE_UPDATE")
        self.params.update(new_params)
        self.optimizers[mode] = {"steps": tick, "m": new_m, "v": new_v}
        self.steps += 1
        return loss

    def save(self, path):
        _save(path, self, None, {})

    @classmethod
    def load(cls, path):
        model, run, _ = _load(path)
        _require(run is None, "CHECKPOINT_HAS_TRAINER_USE_TRAINER_LOAD")
        return model


def _fingerprint(batch):
    digest = hashlib.sha256()
    for key, value in vars(batch).items():
        array = np.ascontiguousarray(value)
        digest.update(key.encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


class Trainer:
    """One supplied epoch, with a saved permutation and exact batch cursor.

    No epoch count, negative ratio or scientific schedule is chosen.  Start a
    new Trainer explicitly for a subsequent epoch.  A joint epoch requires at
    least one active row in EACH domain in EACH resulting minibatch; unequal
    domain schedules must be prepared explicitly by the caller, as in the
    author's separate single-domain and joint passes.
    """

    def __init__(self, model: CoNet, batch: Batch, *, batch_size: int, mode: str,
                 shuffle: bool, epoch: int):
        self.model = model
        self.batch = _canonical(batch, model.config)
        _check_mode(self.batch, mode)
        _require(type(batch_size) is int and batch_size > 0, "BATCH_SIZE")
        _require(type(shuffle) is bool, "SHUFFLE")
        _require(type(epoch) is int and epoch >= 0, "EPOCH")
        self.batch_size, self.mode, self.shuffle, self.epoch = batch_size, mode, shuffle, epoch
        self.digest = _fingerprint(self.batch)
        self.cursor = 0
        # Validate all batch masks before consuming the model RNG.
        previous_rng = json.loads(json.dumps(model.rng.bit_generator.state))
        self.order = model.rng.permutation(len(self.batch.mask_a)) if shuffle else np.arange(len(self.batch.mask_a))
        try:
            for start in range(0, len(self.order), batch_size):
                _check_mode(self.batch.take(self.order[start:start + batch_size]), mode)
        except Exception:
            model.rng.bit_generator.state = previous_rng
            raise
        for value in vars(self.batch).values():
            value.setflags(write=False)

    @property
    def complete(self):
        return self.cursor == len(self.order)

    def step(self):
        if self.complete:
            return None
        end = min(self.cursor + self.batch_size, len(self.order))
        loss = self.model.train_step(self.batch.take(self.order[self.cursor:end]), mode=self.mode)
        self.cursor = end
        return loss

    def save(self, path):
        state = {"batch_size": self.batch_size, "mode": self.mode, "shuffle": self.shuffle,
                 "epoch": self.epoch, "cursor": self.cursor, "data_sha256": self.digest}
        _save(path, self.model, state, {"order": self.order})

    @classmethod
    def load(cls, path, batch: Batch):
        model, state, arrays = _load(path)
        _require(isinstance(state, dict) and set(state) ==
                 {"batch_size", "mode", "shuffle", "epoch", "cursor", "data_sha256"},
                 "CHECKPOINT_TRAINER")
        batch = _canonical(batch, model.config)
        _check_mode(batch, state["mode"])
        _require(_fingerprint(batch) == state["data_sha256"], "CHECKPOINT_DATA_CHANGED")
        size = len(batch.mask_a)
        order = arrays.get("order")
        _require(order is not None and order.shape == (size,) and order.dtype.kind in "iu" and
                 np.array_equal(np.sort(order), np.arange(size)), "CHECKPOINT_ORDER")
        _require(type(state["batch_size"]) is int and state["batch_size"] > 0 and
                 type(state["shuffle"]) is bool and type(state["epoch"]) is int and state["epoch"] >= 0,
                 "CHECKPOINT_TRAINER_CONFIG")
        cursor = state["cursor"]
        _require(type(cursor) is int and 0 <= cursor <= size and
                 (cursor == size or cursor % state["batch_size"] == 0), "CHECKPOINT_CURSOR")
        for start in range(0, size, state["batch_size"]):
            _check_mode(batch.take(order[start:start + state["batch_size"]]), state["mode"])
        result = object.__new__(cls)
        result.model, result.batch = model, batch
        result.batch_size, result.mode = state["batch_size"], state["mode"]
        result.shuffle, result.epoch, result.cursor = state["shuffle"], state["epoch"], cursor
        result.order, result.digest = order.copy(), state["data_sha256"]
        for value in vars(result.batch).values():
            value.setflags(write=False)
        return result


def _code_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _save(path, model, run, extras):
    arrays = {"p__" + key: value for key, value in model.params.items()}
    states = {}
    for mode, optimizer in model.optimizers.items():
        states[mode] = {"steps": optimizer["steps"], "keys": sorted(optimizer["m"])}
        for slot in ("m", "v"):
            for key, value in optimizer[slot].items():
                arrays[f"{mode}__{slot}__{key}"] = value
    arrays.update(extras)
    metadata = {"format": _FORMAT, "code_sha256": _code_hash(), "numpy": np.__version__,
                "config": asdict(model.config), "steps": model.steps, "optimizers": states,
                "rng": model.rng.bit_generator.state, "run": run}
    arrays["metadata"] = np.frombuffer(json.dumps(metadata, sort_keys=True, allow_nan=False).encode("utf-8"),
                                      dtype=np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=path.name + ".", suffix=".tmp", dir=path.parent,
                                         delete=False) as handle:
            temporary = Path(handle.name)
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["metadata"]
        _require(raw.ndim == 1 and raw.dtype == np.uint8 and raw.size <= 1000000, "CHECKPOINT_METADATA")
        metadata = json.loads(raw.tobytes().decode("utf-8"))
        _require(metadata.get("format") == _FORMAT and metadata.get("code_sha256") == _code_hash(),
                 "CHECKPOINT_IMPLEMENTATION_CHANGED")
        _require(metadata.get("numpy") == np.__version__, "CHECKPOINT_NUMPY_CHANGED")
        values = dict(metadata["config"])
        values["hidden"] = tuple(values["hidden"])
        values["task_weights"] = tuple(values["task_weights"])
        model = CoNet(Config(**values))
        expected = {"metadata"}
        for key, initial in model.params.items():
            array_key = "p__" + key
            value = archive[array_key]
            _require(value.dtype == np.float64 and value.shape == initial.shape and
                     np.isfinite(value).all(), "CHECKPOINT_PARAMETER")
            model.params[key] = value.copy()
            expected.add(array_key)
        _require(set(metadata["optimizers"]) == set(_MODES), "CHECKPOINT_OPTIMIZERS")
        for mode in _MODES:
            state = metadata["optimizers"][mode]
            tick, keys = state["steps"], state["keys"]
            _require(type(tick) is int and tick >= 0, "CHECKPOINT_OPTIMIZER_STEP")
            required = sorted(model._active_keys(mode)) if tick and model.config.optimizer == "adam" else []
            _require(keys == required, "CHECKPOINT_OPTIMIZER_KEYS")
            optimizer = {"steps": tick, "m": {}, "v": {}}
            for slot in ("m", "v"):
                for key in keys:
                    array_key = f"{mode}__{slot}__{key}"
                    value = archive[array_key]
                    _require(value.dtype == np.float64 and value.shape == model.params[key].shape and
                             np.isfinite(value).all() and (slot != "v" or (value >= 0).all()),
                             "CHECKPOINT_OPTIMIZER_ARRAY")
                    optimizer[slot][key] = value.copy()
                    expected.add(array_key)
            model.optimizers[mode] = optimizer
        steps = metadata["steps"]
        _require(type(steps) is int and steps >= 0 and steps ==
                 sum(x["steps"] for x in model.optimizers.values()), "CHECKPOINT_TOTAL_STEPS")
        model.steps = steps
        rng = metadata["rng"]
        _require(isinstance(rng, dict) and rng.get("bit_generator") == "PCG64", "CHECKPOINT_RNG")
        model.rng.bit_generator.state = rng
        extras = {}
        if metadata["run"] is not None:
            extras["order"] = archive["order"].copy()
            expected.add("order")
        _require(set(archive.files) == expected, "CHECKPOINT_ARRAY_KEYS")
    return model, metadata["run"], extras
