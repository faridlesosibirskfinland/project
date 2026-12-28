#!/usr/bin/env python3
"""One-command numerical checks for conet_core; no research datasets or release.

Run from the repository root: python scripts/check_conet_core.py
Only small constructed arrays are used.  Results are COMPONENT_ONLY.
The scalar forward oracle below does not call the component's forward/loss.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL" / "scripts"))
from conet_core import Batch, CoNet, Config, Trainer  # noqa: E402


def config(optimizer="adam", weights=(1.0, 1.0), clip=None):
    # Numerical fixtures only; these settings are NOT experimental defaults.
    return Config(users=3, items_a=3, items_b=4, user_dim=2, item_dim=1,
                  hidden=(3, 2, 2), cross_layers=2, init_std=0.15, seed=131,
                  optimizer=optimizer, learning_rate=0.01, beta1=0.73, beta2=0.89,
                  epsilon=0.03, clip_norm=clip, task_weights=weights)


def batch(masked=True):
    a = np.array([True, True, True, not masked, True, True])
    b = np.array([True, True, not masked, True, True, True])
    return Batch(users_a=np.array([0, 1, 0, 2, 1, 0]),
                 items_a=np.array([0, 1, 2, 1, 2, 0]),
                 labels_a=np.array([1., 0., 1., 0., 0., 1.]), mask_a=a,
                 users_b=np.array([2, 0, 2, 1, 0, 1]),
                 items_b=np.array([0, 3, 1, 2, 3, 1]),
                 labels_b=np.array([0., 1., 0., 1., 0., 1.]), mask_b=b)


def fixture(cfg=None):
    model = CoNet(cfg or config())
    rng = np.random.default_rng(433)
    for key, value in model.params.items():
        value[:] = rng.uniform(-0.2, 0.2, value.shape)
        if key.startswith("b_"):
            value[:] = np.array([0.7 if j % 2 == 0 else -0.7 for j in range(len(value))])
    return model


def scalar_oracle(model, data, mode):
    """Independent Python-loop evaluation of the documented equations."""
    p, cfg = model.params, model.config
    result = {d: np.full((len(data.mask_a), 2), np.nan) for d in ("a", "b")}
    loss = 0.0
    closest_relu = math.inf
    for row in range(len(data.mask_a)):
        present = {d: bool(getattr(data, "mask_" + d)[row]) for d in ("a", "b")}
        activations = {}
        for d in ("a", "b"):
            if present[d]:
                user, item = int(getattr(data, "users_" + d)[row]), int(getattr(data, "items_" + d)[row])
                activations[d] = list(p["P"][user]) + list(p["Q_" + d][item])
            else:
                activations[d] = [0.] * (cfg.user_dim + cfg.item_dim)
        for layer, width in enumerate(cfg.hidden):
            both_new = {}
            for d, other in (("a", "b"), ("b", "a")):
                values = []
                for j in range(width):
                    value = float(p[f"b_{d}_{layer}"][j])
                    value += math.fsum(float(x) * float(p[f"W_{d}_{layer}"][k, j])
                                       for k, x in enumerate(activations[d]))
                    if mode == "joint" and layer < cfg.cross_layers:
                        value += math.fsum(float(x) * float(p[f"H_{layer}"][k, j])
                                           for k, x in enumerate(activations[other]))
                    if present[d]:
                        closest_relu = min(closest_relu, abs(value))
                    values.append(max(0., value) if present[d] else 0.)
                both_new[d] = values
            activations = both_new
        weights = cfg.task_weights if mode == "joint" else (1., 1.)
        for d, weight in zip(("a", "b"), weights):
            if not present[d]:
                continue
            z = [float(p["o_" + d][j]) +
                 math.fsum(float(x) * float(p["O_" + d][k, j])
                           for k, x in enumerate(activations[d])) for j in (0, 1)]
            top = max(z)
            divisor = math.fsum(math.exp(x - top) for x in z)
            result[d][row] = [math.exp(x - top) / divisor for x in z]
            target = 0 if getattr(data, "labels_" + d)[row] == 1 else 1
            loss += weight * (math.log(divisor) - (z[target] - top))
    return result, loss, closest_relu


def close(actual, expected, tolerance=3e-13):
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def expect_error(function, code):
    try:
        function()
    except ValueError as exc:
        require(code in str(exc), f"wrong error: {exc}; wanted {code}")
    else:
        raise AssertionError("missing rejection: " + code)


def state_digest(model):
    digest = hashlib.sha256()
    for key in sorted(model.params):
        digest.update(key.encode())
        digest.update(model.params[key].tobytes())
    for mode in sorted(model.optimizers):
        optimizer = model.optimizers[mode]
        digest.update(str(optimizer["steps"]).encode())
        for slot in ("m", "v"):
            for key in sorted(optimizer[slot]):
                digest.update((mode + slot + key).encode())
                digest.update(optimizer[slot][key].tobytes())
    digest.update(str(model.steps).encode())
    digest.update(json.dumps(model.rng.bit_generator.state, sort_keys=True).encode())
    return digest.hexdigest()


def forward_and_gradients():
    model, data = fixture(), batch()
    expected, expected_loss, relu_distance = scalar_oracle(model, data, "joint")
    require(relu_distance > 0.1, "finite differences must stay away from ReLU corners")
    actual = model.probabilities(data, mode="joint")
    for d in ("a", "b"):
        close(actual[d], expected[d])
    loss, analytic = model.loss_and_gradients(data, mode="joint")
    close(loss, expected_loss)
    worst, count = 0.0, 0
    step = 1e-6
    for key, value in model.params.items():
        for index in np.ndindex(value.shape):
            original = value[index]
            value[index] = original + step
            plus = scalar_oracle(model, data, "joint")[1]
            value[index] = original - step
            minus = scalar_oracle(model, data, "joint")[1]
            value[index] = original
            numerical = (plus - minus) / (2 * step)
            error = abs(float(analytic[key][index]) - numerical)
            worst = max(worst, error)
            require(error < 2e-8, f"gradient {key}{index}: {analytic[key][index]} versus {numerical}")
            count += 1
    for key in ("P", "Q_a", "Q_b", "H_0", "H_1", "W_a_0", "W_b_0", "O_a", "O_b"):
        require(np.linalg.norm(analytic[key]) > 1e-9, "unexercised gradient: " + key)
    # The joint loss must add both domain contributions, including shared P/H.
    separate = []
    for weights in ((1., 0.), (0., 1.)):
        single_loss = fixture(config(weights=weights))
        separate.append(single_loss.loss_and_gradients(data, mode="joint")[1])
    for key in analytic:
        close(analytic[key], separate[0][key] + separate[1][key])
    return {"scalar_forward_max_tolerance": 3e-13, "finite_difference_parameters": count,
            "finite_difference_max_abs": worst, "minimum_relu_distance": relu_distance}


def masks_and_inference():
    model, data = fixture(), batch()
    poisoned = {key: value.copy() for key, value in vars(data).items()}
    for d in ("a", "b"):
        missing = ~getattr(data, "mask_" + d)
        poisoned["users_" + d][missing] = 9999
        poisoned["items_" + d][missing] = -9999
        poisoned["labels_" + d][missing] = np.nan
    before = model.loss_and_gradients(data, mode="joint")
    after = model.loss_and_gradients(Batch(**poisoned), mode="joint")
    close(before[0], after[0], 0)
    for key in before[1]:
        close(before[1][key], after[1][key], 0)
    predictions = model.probabilities(data, mode="joint")
    swapped = replace(data, labels_a=1-data.labels_a, labels_b=1-data.labels_b)
    changed = model.probabilities(swapped, mode="joint")
    for d in ("a", "b"):
        close(predictions[d], changed[d], 0)
    for d, other in (("a", "b"), ("b", "a")):
        one = replace(batch(False), **{"mask_" + other: np.zeros(6, dtype=bool)})
        expected, loss, _ = scalar_oracle(model, one, d)
        close(model.predict(d, getattr(one, "users_" + d), getattr(one, "items_" + d)), expected[d][:, 0])
        found_loss, gradients = model.loss_and_gradients(one, mode=d)
        close(found_loss, loss)
        for key in model.params:
            if key not in model._active_keys(d):
                close(gradients[key], np.zeros_like(gradients[key]), 0)
    # Disabling H must change BOTH streams on the same pair of domain batches.
    uncoupled = fixture()
    for key in ("H_0", "H_1"):
        uncoupled.params[key][:] = 0
    independent = uncoupled.probabilities(data, mode="joint")
    for d in ("a", "b"):
        require(np.nanmax(np.abs(independent[d] - predictions[d])) > 1e-6, "cross direction absent: " + d)
    invalid = replace(data, users_a=np.array([3, 1, 0, 2, 1, 0]))
    expect_error(lambda: model.loss_and_gradients(invalid, mode="joint"), "BATCH_ID_RANGE")
    expect_error(lambda: model.train_step(data, mode="a"), "A_ONLY_REQUIRES_A_MASK")
    return {"padding_ignored": True, "shared_user_namespace": True,
            "single_domain_inference": True, "both_cross_directions_exercised": True}


def optimization():
    data = batch(False)
    sgd = fixture(config("sgd"))
    old = {key: value.copy() for key, value in sgd.params.items()}
    _, grad = sgd.loss_and_gradients(data, mode="joint")
    sgd.train_step(data, mode="joint")
    for key in old:
        close(sgd.params[key], old[key] - sgd.config.learning_rate * grad[key], 0)
    adam = fixture()
    expected = {key: value.copy() for key, value in adam.params.items()}
    moment = {key: np.zeros_like(value) for key, value in expected.items()}
    variance = {key: np.zeros_like(value) for key, value in expected.items()}
    for tick in (1, 2):
        _, gradients = adam.loss_and_gradients(data, mode="joint")
        cfg = adam.config
        for key in expected:
            moment[key] = cfg.beta1 * moment[key] + (1-cfg.beta1) * gradients[key]
            variance[key] = cfg.beta2 * variance[key] + (1-cfg.beta2) * gradients[key]**2
            alpha = cfg.learning_rate * math.sqrt(1-cfg.beta2**tick) / (1-cfg.beta1**tick)
            expected[key] -= alpha * moment[key] / (np.sqrt(variance[key]) + cfg.epsilon)
        adam.train_step(data, mode="joint")
        for key in expected:
            close(adam.params[key], expected[key], 0)
    for key in ("P", "Q_a", "Q_b", "H_0", "H_1", "W_a_0", "W_b_0", "O_a", "O_b"):
        require(np.any(adam.params[key] != old[key]), "parameter did not update: " + key)
    # Single-domain optimizer has its own slots; absent-domain parameters stay fixed.
    one = replace(data, mask_b=np.zeros(6, dtype=bool))
    saved = {key: value.copy() for key, value in adam.params.items()}
    adam.train_step(one, mode="a")
    require(adam.optimizers["a"]["steps"] == 1 and adam.optimizers["joint"]["steps"] == 2,
            "optimizer histories merged")
    for key in saved:
        if key not in adam._active_keys("a"):
            close(adam.params[key], saved[key], 0)
    clipped = fixture(config("sgd", clip=0.01))
    saved = {key: value.copy() for key, value in clipped.params.items()}
    clipped.train_step(data, mode="joint")
    largest = max(np.linalg.norm(clipped.params[key] - saved[key]) for key in saved)
    require(largest <= clipped.config.learning_rate * 0.01 + 1e-15, "clipping bound")
    return {"sgd_equation": True, "tf1_adam_two_steps": True,
            "separate_optimizer_slots": True, "dense_gradient_clip_bound": float(largest)}


def objective_edges():
    data = batch(False)
    weighted = fixture(config(weights=(0., 2.3)))
    ordinary = fixture()
    for d, other in (("a", "b"), ("b", "a")):
        one = replace(data, **{"mask_" + other: np.zeros(6, dtype=bool)})
        loss, gradients = weighted.loss_and_gradients(one, mode=d)
        expected_loss, expected_gradients = ordinary.loss_and_gradients(one, mode=d)
        close(loss, scalar_oracle(weighted, one, d)[1])
        close(loss, expected_loss, 0)
        for key in gradients:
            close(gradients[key], expected_gradients[key], 0)
        # A zero joint weight must not suppress a standalone source-code update.
        first = fixture(config("sgd", weights=(0., 2.3)))
        second = fixture(config("sgd"))
        first.train_step(one, mode=d)
        second.train_step(one, mode=d)
        for key in first.params:
            close(first.params[key], second.params[key], 0)
    joint_loss, joint_gradients = weighted.loss_and_gradients(data, mode="joint")
    one_loss_model = fixture(config(weights=(0., 1.)))
    one_loss, one_gradient = one_loss_model.loss_and_gradients(data, mode="joint")
    close(joint_loss, 2.3 * one_loss)
    for key in joint_gradients:
        close(joint_gradients[key], 2.3 * one_gradient[key])
    # Independent known answer: twelve fair Bernoulli observations.  A large
    # common logit offset must preserve log(2), not cancel it to zero.
    expected = 12 * math.log(2)
    for offset in (0., 1e16, -1e16):
        shifted = fixture()
        for d in ("a", "b"):
            shifted.params["O_" + d][:] = 0.
            shifted.params["o_" + d][:] = offset
        loss, gradients = shifted.loss_and_gradients(data, mode="joint")
        close(loss, expected)
        require(all(np.isfinite(value).all() for value in gradients.values()), "offset gradient")
        for d in ("a", "b"):
            close(shifted.probabilities(data, mode="joint")[d], np.full((6, 2), 0.5), 0)
    return {"joint_weights_only": True, "zero_joint_weight_preserves_single_update": True,
            "large_common_logit_offsets": [0., 1e16, -1e16], "known_loss": expected}


def finish(trainer):
    losses = []
    while not trainer.complete:
        losses.append(trainer.step())
    return {"losses": losses, "state_sha256": state_digest(trainer.model),
            "cursor": trainer.cursor,
            "next_rng": trainer.model.rng.integers(0, 2**31, size=6).tolist()}


def persistence():
    with tempfile.TemporaryDirectory(prefix="conet_component_", dir=ROOT / "logs") as folder:
        folder = Path(folder)
        data, model = batch(False), fixture()
        # Exercise all THREE optimizer histories before saving a joint cursor.
        model.train_step(replace(data, mask_b=np.zeros(6, dtype=bool)), mode="a")
        model.train_step(replace(data, mask_a=np.zeros(6, dtype=bool)), mode="b")
        trainer = Trainer(model, data, batch_size=2, mode="joint", shuffle=True, epoch=0)
        trainer.step()
        checkpoint = folder / "state.npz"
        trainer.save(checkpoint)
        reference = finish(trainer)
        restored = Trainer.load(checkpoint, data)
        resumed = finish(restored)
        require(reference == resumed, "resume diverged within current process")
        output = folder / "child.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--resume-child",
                        str(checkpoint), str(output)], check=True, cwd=ROOT)
        require(reference == json.loads(output.read_text()), "fresh-process resume diverged")
        changed = replace(data, labels_a=1-data.labels_a)
        expect_error(lambda: Trainer.load(checkpoint, changed), "CHECKPOINT_DATA_CHANGED")
        expect_error(lambda: CoNet.load(checkpoint), "CHECKPOINT_HAS_TRAINER")
        standalone = folder / "model.npz"
        model.save(standalone)
        require(state_digest(CoNet.load(standalone)) == state_digest(model), "standalone checkpoint diverged")
        # A rejected batch must not partially update parameters/optimizer/RNG/cursor.
        snapshot = state_digest(model)
        invalid = replace(data, labels_a=np.array([2., 0., 0., 0., 0., 0.]))
        expect_error(lambda: model.train_step(invalid, mode="joint"), "BATCH_LABELS")
        require(snapshot == state_digest(model), "failed update changed state")
        # No model RNG is consumed by a rejected minibatch schedule.
        invalid_schedule = replace(data, mask_b=np.array([False, False, True, True, True, True]))
        expect_error(lambda: Trainer(model, invalid_schedule, batch_size=2, mode="joint", shuffle=False,
                                     epoch=1), "JOINT_REQUIRES_BOTH")
        require(snapshot == state_digest(model), "rejected schedule changed RNG")
        return {"same_process_exact": True, "fresh_process_exact": True,
                "checkpoint_includes": ["parameters", "three_optimizer_histories", "PCG64", "permutation",
                                        "cursor", "training_data_hash", "implementation_hash"],
                "invalid_input_is_atomic": True}


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def main():
    (ROOT / "logs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    path = ROOT / "logs" / ("conet_core_" + stamp + ".log")
    report_path = path.with_suffix(".json")
    report = {"purpose": "Independent numerical validation of new CoNet component",
              "scope": "COMPONENT_ONLY", "scientific_admission": "UNCHANGED_PENDING",
              "start_utc": datetime.now(timezone.utc).isoformat(), "checks": {}}
    code = 1
    with path.open("x", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print("PURPOSE:", report["purpose"])
            print("START_UTC:", report["start_utc"])
            print("LOG:", path.relative_to(ROOT))
            try:
                for name, check in (("forward_and_gradients", forward_and_gradients),
                                    ("masks_and_inference", masks_and_inference),
                                    ("optimization", optimization), ("objective_edges", objective_edges),
                                    ("persistence", persistence)):
                    report["checks"][name] = check()
                    print(name + ": PASS " + json.dumps(report["checks"][name], sort_keys=True))
                report["status"], code = "PASS", 0
            except Exception as exc:
                report["status"], report["error"] = "FAIL", type(exc).__name__ + ": " + str(exc)
                traceback.print_exc()
            finally:
                report["finish_utc"] = datetime.now(timezone.utc).isoformat()
                report["exit_code"] = code
                report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print("FINISH_UTC:", report["finish_utc"])
                print("STATUS:", report["status"], "EXIT:", code)
                print("EVIDENCE: COMPONENT_ONLY; scientific admission unchanged")
                print("SEND_LOG:", path.relative_to(ROOT))
                print("REPORT:", report_path.relative_to(ROOT))
    return code


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--resume-child":
        result = finish(Trainer.load(sys.argv[2], batch(False)))
        Path(sys.argv[3]).write_text(json.dumps(result), encoding="utf-8")
    else:
        raise SystemExit(main())
