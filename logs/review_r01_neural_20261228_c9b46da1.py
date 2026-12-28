"""Independent injected-weight oracles; no experiment, benchmark or admission."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent / "f04_neural_torch28_cpu"), str(ROOT / "MAG_REAL/scripts")]
import numpy as np
from scipy import sparse
import torch
import r01_neural_adapters as adapter
import r01_adapters as registry

COMMON = dict(epochs=1, batch_size=2, learning_rate=.01, optimizer="adam",
              adam_beta1=.9, adam_beta2=.999, adam_epsilon=1e-8, l2=.03,
              dtype="float64", device="cpu", threads=1, max_bytes=100 * 2**20,
              catalog_policy="all_input_columns")
AUTO = dict(input_dropout=0, weight_init="xavier_uniform", bias_std=0)
X = np.array([[1., 1., 0., 0.], [0., 1., 1., 0.], [1., 0., 0., 0.]])
CSR = sparse.csr_matrix(X)
VALUES = torch.tensor(X, dtype=torch.float64)
PASSED = []


def finite_close(actual, expected):
    actual = actual.detach().numpy() if isinstance(actual, torch.Tensor) else np.asarray(actual)
    expected = expected.detach().numpy() if isinstance(expected, torch.Tensor) else np.asarray(expected)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)


def set_weights(model):
    result = []
    with torch.no_grad():
        for index, layer in enumerate(model.modules()):
            if isinstance(layer, torch.nn.Linear):
                shape = tuple(layer.weight.shape)
                weight = (np.arange(math.prod(shape), dtype=float).reshape(shape) - math.prod(shape) / 3) / (index + 7)
                bias = (np.arange(shape[0], dtype=float) - 1) / (index + 11)
                layer.weight.copy_(torch.tensor(weight))
                layer.bias.copy_(torch.tensor(bias))
                result.append((weight, bias))
    return result


def logsoftmax(x):
    shifted = x - x.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def regularization(weights):
    return COMMON["l2"] * sum((weight * weight).sum() for weight, _ in weights)


dae = dict(COMMON, **AUTO, loss="multinomial_nll", hidden_dims=[3, 2])
adapter.validate_parameters("MultiDAE", dae)
model = adapter._make_model(torch, "MultiDAE", CSR, dae).eval()
weights = set_weights(model)
normalized = X / np.linalg.norm(X, axis=1, keepdims=True)
hidden = normalized
for i, (weight, bias) in enumerate(weights):
    hidden = hidden @ weight.T + bias
    if i < len(weights) - 1:
        hidden = np.tanh(hidden)
finite_close(model(VALUES)[0], hidden)
want = -(logsoftmax(hidden) * X).sum(1).mean() + regularization(weights)
finite_close(adapter._objective(torch, "MultiDAE", model, VALUES, dae, 0), want)
wrong = np.tanh(normalized @ weights[0][0].T + weights[0][1])
wrong = (wrong @ weights[1][0].T + weights[1][1]) @ weights[2][0].T + weights[2][1]
assert not np.allclose(hidden, wrong), "DAE fixture failed to expose missing bottleneck tanh"
PASSED.append("DAE_all_hidden_tanh_and_multinomial_NLL_with_weight_L2")

vae = dict(COMMON, **AUTO, loss="negative_elbo", encoder_dims=[3, 2], decoder_dims=[3],
           kl_warmup_updates=10, kl_max_weight=.5)
adapter.validate_parameters("MultiVAE", vae)
model = adapter._make_model(torch, "MultiVAE", CSR, vae).eval()
weights = set_weights(model)
encoded = np.tanh(normalized @ weights[0][0].T + weights[0][1])
encoded = encoded @ weights[1][0].T + weights[1][1]
mean, logvar = np.split(encoded, 2, axis=1)
decoded = np.tanh(mean @ weights[2][0].T + weights[2][1])
decoded = decoded @ weights[3][0].T + weights[3][1]
kl = .5 * (mean ** 2 + np.exp(logvar) - 1 - logvar).sum(1)
finite_close(model(VALUES)[0], decoded)
finite_close(model(VALUES)[1], kl)
want = -(logsoftmax(decoded) * X).sum(1).mean() + regularization(weights) + .3 * kl.mean()
finite_close(adapter._objective(torch, "MultiVAE", model, VALUES, vae, 3), want)
assert [adapter._kl_weight(vae, update) for update in (0, 3, 9)] == [0, .3, .5]
finite_close(model(VALUES)[0], model(VALUES)[0])
PASSED.append("VAE_diagonal_Gaussian_KL_annealing_and_posterior_mean_inference")

light = dict(COMMON, loss="bpr", rank=2, layers=2, layer_weights=[.2, .3, .5], embedding_std=.1,
             samples_per_epoch=2, sampling="uniform_user_positive", negative_sampling="uniform_unobserved",
             graph_augmentation="none")
adapter.validate_parameters("LightGCN", light)
model = adapter._make_model(torch, "LightGCN", CSR, light)
n, m = X.shape
initial = np.arange((n + m) * 2, dtype=float).reshape(n + m, 2) / 13 - .2
with torch.no_grad():
    model.embedding.copy_(torch.tensor(initial))
graph = np.zeros((n + m, n + m))
for user, item in zip(*np.nonzero(X)):
    graph[user, n + item] = graph[n + item, user] = 1 / math.sqrt(sum(X[user]) * sum(X[:, item]))
finite_close(model.adjacency.to_dense(), graph)
expected = .2 * initial + .3 * (graph @ initial) + .5 * (graph @ graph @ initial)
finite_close(model.propagate(), expected)
u, pos, neg = np.array([0, 1]), n + np.array([0, 2]), n + np.array([3, 3])
batch = tuple(torch.tensor(a) for a in (u, pos, neg))
margin = (expected[u] * (expected[neg] - expected[pos])).sum(1)
likelihood = np.logaddexp(0, margin).mean()
initial_l2 = sum((initial[index] ** 2).sum() for index in (u, pos, neg)) / (2 * len(u))
want = likelihood + light["l2"] * initial_l2
finite_close(adapter._objective(torch, "LightGCN", model, batch, light, 0), want)
wrong_l2 = sum((expected[index] ** 2).sum() for index in (u, pos, neg)) / (2 * len(u))
assert abs(initial_l2 - wrong_l2) > 1e-6
PASSED.append("LightGCN_symmetric_degree_normalization_weighted_layers_BPR_initial_embedding_L2")


class RankRng:
    def __init__(self, rank):
        self.rank, self.calls = rank, 0

    def integers(self, high, size=None, dtype=None):
        if size is not None:
            return np.zeros(size, dtype=np.int64)
        self.calls += 1
        return 0 if self.calls == 1 else self.rank


mapping_cases = 0
for size in range(1, 5):
    for selected in itertools.combinations(range(5), size):
        x = sparse.csr_matrix(([1.] * size, ([0] * size, selected)), shape=(1, 5))
        complement = sorted(set(range(5)) - set(selected))
        for rank, expected_item in enumerate(complement):
            triple = adapter._triples(torch, x, RankRng(rank), 1, lambda: False)
            assert triple[2].item() - 1 == expected_item
            mapping_cases += 1
PASSED.append("negative_sampler_exact_uniform_rank_bijection_" + str(mapping_cases) + "_cases")
for method in adapter.METHODS:
    assert "r01_neural_adapters.py" in registry.source_files(method)
PASSED.append("registry_source_file_contract")

print("PURPOSE: independent neural formulas and registry review on fixed synthetic matrices")
print("TORCH:", torch.__version__)
for check in PASSED:
    print("PASS:", check)
print("SOURCE_SHA256:", hashlib.sha256((ROOT / "MAG_REAL/scripts/r01_neural_adapters.py").read_bytes()).hexdigest())
print("SCIENTIFIC_QUALIFICATION: NOT_GRANTED")
