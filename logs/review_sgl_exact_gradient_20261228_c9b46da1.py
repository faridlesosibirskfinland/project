"""Independent scalar InfoNCE gradient and aliased-view counterexamples."""
import sys
from pathlib import Path
sys.path[:0] = ["/workspace/scratch/506e1841ab37/f04_neural_torch28_cpu",
               "/workspace/scratch/506e1841ab37/ease_probe_scipy115",
               str(Path(__file__).resolve().parents[1] / "MAG_REAL/scripts")]
import numpy as np
import torch
import r01_sgl as adapter

print("PURPOSE: independent scalar full-denominator InfoNCE gradients, duplicates, aliasing and bounded saved tensors")
GO = lambda: False
rng = np.random.default_rng(433)
q = rng.normal(size=(5, 3))
k = rng.normal(size=(7, 3))
ids = np.array([3, 1, 3, 0, 1], dtype=np.int64)
tau = 0.73
loss = 0.0
qgrad, kgrad = np.zeros_like(q), np.zeros_like(k)
for index, query in enumerate(q):
    logits = np.array([sum(float(a) * float(b) for a, b in zip(query, key)) / tau for key in k])
    largest = float(logits.max())
    probs = np.exp(logits - largest)
    denominator = float(probs.sum())
    probs /= denominator
    loss += largest + np.log(denominator) - logits[ids[index]]
    for candidate in range(len(k)):
        delta = (probs[candidate] - int(candidate == ids[index])) / tau
        qgrad[index] += delta * k[candidate]
        kgrad[candidate] += delta * query
maximum_error = 0.0
for anchor_chunk, candidate_chunk in ((1, 1), (2, 3), (4, 2), (20, 20)):
    p = dict(ssl_temperature=tau, contrastive_anchor_chunk=anchor_chunk,
             contrastive_candidate_chunk=candidate_chunk)
    query = torch.tensor(q, dtype=torch.float64, requires_grad=True)
    keys = torch.tensor(k, dtype=torch.float64, requires_grad=True)
    saved = []
    def pack(value):
        saved.append(tuple(value.shape)); return value
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        actual = adapter._info_nce(torch, query, keys, torch.from_numpy(ids), p, GO)
    assert saved == [(5, 3), (7, 3), (5,), (5,)], saved
    (actual * -1.7).backward()
    np.testing.assert_allclose(actual.item(), loss, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(query.grad.numpy(), -1.7 * qgrad, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(keys.grad.numpy(), -1.7 * kgrad, rtol=3e-13, atol=3e-13)
    maximum_error = max(maximum_error, float(np.max(np.abs(keys.grad.numpy() + 1.7 * kgrad))))
print("PASS: scalar loss and both gradients, repeated IDs, negative upstream multiplier, four chunk layouts")
print("MAX_ABS_GRADIENT_ERROR:", maximum_error)
print("PASS: exactly four saved tensors; no retained logits matrix")

# Both views deliberately depend on one leaf, so query and candidate gradients
# must combine through indexing/normalization rather than overwrite each other.
p = dict(ssl_temperature=.41, contrastive_anchor_chunk=2, contrastive_candidate_chunk=3)
base = torch.tensor(k, dtype=torch.float64, requires_grad=True)
normalized = torch.nn.functional.normalize(base, dim=1, eps=1e-9)
query = normalized[torch.from_numpy(ids)]
actual = adapter._info_nce(torch, query, normalized, torch.from_numpy(ids), p, GO)
actual.backward()
observed = base.grad.numpy().copy()
def scalar_alias(values):
    norm = values / np.linalg.norm(values, axis=1, keepdims=True)
    total = 0.0
    for item in ids:
        logits = norm @ norm[item] / p["ssl_temperature"]
        peak = logits.max()
        total += peak + np.log(np.exp(logits - peak).sum()) - logits[item]
    return total
for coordinate in ((0, 0), (1, 2), (3, 1), (6, 2)):
    step = 1e-6
    plus, minus = k.copy(), k.copy()
    plus[coordinate] += step; minus[coordinate] -= step
    numeric = (scalar_alias(plus) - scalar_alias(minus)) / (2 * step)
    np.testing.assert_allclose(observed[coordinate], numeric, rtol=1e-6, atol=2e-8)
print("PASS: shared-leaf repeated anchors and full candidates combine correct gradients")
assert np.linalg.norm(observed[6]) > 0  # Candidate never used as an anchor still contributes.
print("PASS: unanchored full-denominator candidate receives nonzero gradient")

q_stop = torch.tensor(q, requires_grad=True)
k_stop = torch.tensor(k, requires_grad=True)
cancel = [False]
pending = adapter._info_nce(torch, q_stop, k_stop, torch.from_numpy(ids), p, lambda: cancel[0])
cancel[0] = True
try:
    pending.backward()
except InterruptedError:
    print("PASS: custom backward cooperatively cancels")
else:
    raise AssertionError("BACKWARD_STOP_IGNORED")
print("STATUS: PASS_COMPONENT_PROBE; no study training, admission or speed measurement")
