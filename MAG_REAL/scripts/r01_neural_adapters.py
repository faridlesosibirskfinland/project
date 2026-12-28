"""Explicit full-catalog MultiDAE, MultiVAE and LightGCN training adapters.

No numerical study settings are supplied here. Every field in PARAMETERS is
mandatory. This CPU implementation trains the given complete binary CSR; it
does not select a data prefix or remove zero-positive catalogue columns.

MultiDAE follows the multinomial autoencoder: tanh on every hidden layer,
including the bottleneck, and linear output logits. MultiVAE uses a diagonal
Gaussian encoder, an explicit KL schedule and the posterior mean at inference.
LightGCN uses D^-1/2 A D^-1/2 propagation, explicit layer weights and BPR with
regularization of the initial embeddings. Its explicit sampler draws a uniform
user, a uniform positive item and a uniform unobserved item.

max_bytes checks an estimate of adapter-owned arrays before allocations; it is
not an operating-system RSS limit. Stop is cooperative between batches/steps.
An interrupted fit is discarded and deterministically restarted from its seed.
There is no model/optimizer checkpoint and this module grants no admission.
"""

from contextlib import contextmanager
from copy import deepcopy
import math
import threading

import numpy as np
from scipy import sparse


DEPENDENCIES = ("numpy", "scipy", "torch")
SOURCE_FILES = ("r01_neural_adapters.py",)
RECOVERY_STATUS = "DETERMINISTIC_FULL_FIT_RESTART"
_COMMON = frozenset(("epochs", "batch_size", "learning_rate", "optimizer",
    "adam_beta1", "adam_beta2", "adam_epsilon", "l2", "dtype", "device",
    "threads", "max_bytes", "loss", "catalog_policy"))
_AUTO = frozenset(("input_dropout", "weight_init", "bias_std"))
PARAMETERS = {
    "MultiDAE": _COMMON | _AUTO | {"hidden_dims"},
    "MultiVAE": _COMMON | _AUTO | {"encoder_dims", "decoder_dims", "kl_warmup_updates", "kl_max_weight"},
    "LightGCN": _COMMON | {"rank", "layers", "layer_weights", "embedding_std", "samples_per_epoch",
                            "sampling", "negative_sampling", "graph_augmentation"},
}
METHODS = frozenset(PARAMETERS)
_LOCK = threading.RLock()


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _dimensions(value, *, empty=False):
    return type(value) is list and (empty or bool(value)) and all(type(n) is int and n > 0 for n in value)


def validate_parameters(method, params):
    """Validate complete JSON-compatible settings without importing PyTorch."""
    _need(method in METHODS, "NEURAL_METHOD")
    _need(type(params) is dict and set(params) == PARAMETERS[method], "EXPLICIT_NEURAL_PARAMETERS")
    p = params
    _need(all(type(p[k]) is int and p[k] > 0 for k in
              ("epochs", "batch_size", "threads", "max_bytes")), "NEURAL_PARAMETERS")
    _need(all(_finite(p[k]) and p[k] > 0 for k in ("learning_rate", "adam_epsilon"))
          and all(_finite(p[k]) and 0 <= p[k] < 1 for k in ("adam_beta1", "adam_beta2"))
          and _finite(p["l2"]) and p["l2"] >= 0, "NEURAL_PARAMETERS")
    _need(p["optimizer"] == "adam" and p["device"] == "cpu"
          and p["dtype"] in ("float32", "float64")
          and p["catalog_policy"] == "all_input_columns", "NEURAL_PARAMETERS")
    expected_loss = {"MultiDAE": "multinomial_nll", "MultiVAE": "negative_elbo", "LightGCN": "bpr"}
    _need(p["loss"] == expected_loss[method], "NEURAL_PARAMETERS")
    if method in ("MultiDAE", "MultiVAE"):
        _need(_finite(p["input_dropout"]) and 0 <= p["input_dropout"] < 1
              and p["weight_init"] == "xavier_uniform"
              and _finite(p["bias_std"]) and p["bias_std"] >= 0, "NEURAL_PARAMETERS")
        if method == "MultiDAE":
            _need(_dimensions(p["hidden_dims"]), "NEURAL_PARAMETERS")
        else:
            _need(_dimensions(p["encoder_dims"]) and _dimensions(p["decoder_dims"], empty=True)
                  and type(p["kl_warmup_updates"]) is int and p["kl_warmup_updates"] >= 0
                  and _finite(p["kl_max_weight"]) and 0 < p["kl_max_weight"] <= 1,
                  "NEURAL_PARAMETERS")
    else:
        _need(all(type(p[k]) is int and p[k] > 0 for k in ("rank", "layers", "samples_per_epoch"))
              and _finite(p["embedding_std"]) and p["embedding_std"] > 0,
              "NEURAL_PARAMETERS")
        weights = p["layer_weights"]
        _need(type(weights) is list and len(weights) == p["layers"] + 1
              and all(_finite(value) and value >= 0 for value in weights)
              and math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12),
              "NEURAL_PARAMETERS")
        _need(p["sampling"] == "uniform_user_positive"
              and p["negative_sampling"] == "uniform_unobserved"
              and p["graph_augmentation"] == "none", "NEURAL_PARAMETERS")


def _layer_dimensions(method, m, p):
    if method == "MultiDAE":
        return ([m, *p["hidden_dims"], m],)
    encoder = [m, *p["encoder_dims"]]
    latent = encoder[-1]
    encoder[-1] *= 2
    return encoder, [latent, *p["decoder_dims"], m]


def memory_estimate(method, shape, nnz, params):
    """Conservative accounting for explicit arrays, not a hard RSS promise."""
    n, m = map(int, shape)
    item = np.dtype(params["dtype"]).itemsize
    csr = 16 * int(nnz) + 8 * (n + 1)
    batch = min(params["batch_size"], n if method != "LightGCN" else params["samples_per_epoch"])
    if method == "LightGCN":
        embedding = (n + m) * params["rank"]
        return (3 * csr + 224 * int(nnz) + item * embedding * (10 + 3 * (params["layers"] + 1))
                + 64 * batch + 16 * m + item * m)
    dimensions = _layer_dimensions(method, m, params)
    parameters = sum((left + 1) * right for dims in dimensions for left, right in zip(dims, dims[1:]))
    activation = batch * (8 * m + 8 * sum(sum(dims[1:-1]) for dims in dimensions))
    return 3 * csr + item * (10 * parameters + activation + 2 * m) + 8 * n


def _stop(callback):
    if callback():
        raise InterruptedError()


def _matrix(method, matrix, p, stop):
    _need(getattr(matrix, "ndim", None) == 2 and all(type(int(v)) is int and v > 0 for v in matrix.shape),
          "NEURAL_MATRIX")
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    _need(values.dtype.kind in "biuf", "NEURAL_MATRIX")
    nnz = int(matrix.nnz) if sparse.issparse(matrix) else int(np.count_nonzero(values))
    estimate = memory_estimate(method, matrix.shape, nnz, p)
    _need(estimate <= p["max_bytes"], "NEURAL_MEMORY_BUDGET")
    _stop(stop)
    _need(np.isfinite(values).all() and np.isin(values, (0, 1)).all(), "NEURAL_BINARY_MATRIX")
    x = sparse.csr_matrix(matrix, dtype=p["dtype"], copy=True)
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    _need(x.nnz > 0 and np.all(x.data == 1) and np.all(np.diff(x.indptr) > 0), "NEURAL_BINARY_MATRIX")
    if method == "LightGCN":
        _need(np.all(np.diff(x.indptr) < x.shape[1]), "NEURAL_NO_NEGATIVES")
    _stop(stop)
    return x, estimate


@contextmanager
def _runtime(torch, threads, *, seed=None):
    """Restore process CPU RNG/settings after a serialized fit or score call."""
    with _LOCK:
        old_threads = torch.get_num_threads()
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            if old_threads != threads:
                torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(True)
            if seed is None:
                yield
            else:
                with torch.random.fork_rng(devices=[], enabled=True):
                    torch.random.default_generator.manual_seed(seed)
                    yield
        finally:
            torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
            if torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)


def _normalized_graph(torch, x):
    n, m = x.shape
    coo = x.tocoo(copy=False)
    row, col = coo.row.astype(np.int64), coo.col.astype(np.int64)
    degree_u = np.diff(x.indptr)
    degree_i = np.asarray(x.sum(axis=0)).ravel()
    weights = (1 / np.sqrt(degree_u[row] * degree_i[col])).astype(x.dtype)
    index = np.empty((2, 2 * x.nnz), dtype=np.int64)
    index[0, :x.nnz], index[1, :x.nnz] = row, n + col
    index[0, x.nnz:], index[1, x.nnz:] = n + col, row
    values = np.concatenate((weights, weights))
    return torch.sparse_coo_tensor(torch.from_numpy(index), torch.from_numpy(values),
                                  (n + m, n + m), device="cpu").coalesce()


def _make_model(torch, method, x, p):
    """PyTorch types are defined here so metadata-only imports need no Torch."""
    nn, functional = torch.nn, torch.nn.functional
    dtype = getattr(torch, p["dtype"])
    if method == "LightGCN":
        class LightGCN(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Parameter(torch.empty((sum(x.shape), p["rank"]), dtype=dtype, device="cpu"))
                nn.init.normal_(self.embedding, mean=0, std=p["embedding_std"])
                self.register_buffer("adjacency", _normalized_graph(torch, x))

            def propagate(self):
                value = self.embedding
                combined = value * p["layer_weights"][0]
                for weight in p["layer_weights"][1:]:
                    value = torch.sparse.mm(self.adjacency, value)
                    combined = combined + weight * value
                return combined

        return LightGCN()

    def network(dims, *, linear_output):
        modules = []
        for position, (left, right) in enumerate(zip(dims, dims[1:])):
            layer = nn.Linear(left, right, dtype=dtype, device="cpu")
            nn.init.xavier_uniform_(layer.weight)
            if p["bias_std"]:
                nn.init.trunc_normal_(layer.bias, mean=0, std=p["bias_std"],
                                     a=-2 * p["bias_std"], b=2 * p["bias_std"])
            else:
                nn.init.zeros_(layer.bias)
            modules.append(layer)
            if position < len(dims) - 2 or not linear_output:
                modules.append(nn.Tanh())
        return nn.Sequential(*modules)

    class Multinomial(nn.Module):
        def __init__(self):
            super().__init__()
            dimensions = _layer_dimensions(method, x.shape[1], p)
            self.encoder = network(dimensions[0], linear_output=True)
            self.decoder = network(dimensions[1], linear_output=True) if method == "MultiVAE" else None

        def forward(self, values):
            # Binary nonempty rows have norm >=1. This also maps a zero vector
            # to zero without inventing features or changing nonzero rows.
            normalized = values / values.square().sum(1, keepdim=True).sqrt().clamp(min=1)
            hidden = self.encoder(functional.dropout(normalized, p["input_dropout"], self.training))
            kl = values.new_zeros(len(values))
            if self.decoder is not None:
                mean, logvar = hidden.chunk(2, dim=1)
                kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).sum(1)
                latent = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if self.training else mean
                hidden = self.decoder(latent)
            return hidden, kl

    return Multinomial()


def _kl_weight(p, updates):
    warmup = p["kl_warmup_updates"]
    return min(p["kl_max_weight"], updates / warmup) if warmup else p["kl_max_weight"]


def _objective(torch, method, model, batch, p, updates):
    if method == "LightGCN":
        user, positive, negative = batch
        propagated = model.propagate()
        margin = (propagated[user] * (propagated[negative] - propagated[positive])).sum(1)
        likelihood = torch.nn.functional.softplus(margin).mean()
        regularizer = sum(model.embedding[index].square().sum() for index in batch) / (2 * len(user))
        return likelihood + p["l2"] * regularizer
    logits, kl = model(batch)
    likelihood = -(torch.nn.functional.log_softmax(logits, dim=1) * batch).sum(1).mean()
    regularizer = sum(layer.weight.square().sum() for layer in model.modules() if isinstance(layer, torch.nn.Linear))
    result = likelihood + p["l2"] * regularizer
    return result + _kl_weight(p, updates) * kl.mean() if method == "MultiVAE" else result


def _dense_batch(torch, x, rows):
    return torch.from_numpy(x[rows].toarray())


def _triples(torch, x, rng, count, stop):
    users = rng.integers(x.shape[0], size=count, dtype=np.int64)
    positives, negatives = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
    for offset, user in enumerate(users):
        _stop(stop)
        pos = x.indices[x.indptr[user]:x.indptr[user + 1]]
        positives[offset] = pos[rng.integers(len(pos))]
        # Map a uniform rank among missing IDs onto its exact canonical ID.
        # No rejection loop, dense complement, or sampled-catalogue fallback.
        rank = rng.integers(x.shape[1] - len(pos))
        negatives[offset] = rank + np.searchsorted(pos - np.arange(len(pos)), rank, side="right")
    return tuple(torch.from_numpy(a) for a in (users, x.shape[0] + positives, x.shape[0] + negatives))


class _Scorer:
    def __init__(self, torch, method, model, x, p, stop, info):
        self.torch, self.method, self.model, self.matrix = torch, method, model, x
        self.params, self.stop, self.info = deepcopy(p), stop, info
        self.embeddings = None
        if method == "LightGCN":
            with torch.no_grad():
                self.embeddings = model.propagate().detach()

    def __call__(self, user):
        _need(type(user) is int and 0 <= user < self.matrix.shape[0], "NEURAL_USER")
        _stop(self.stop)
        torch = self.torch
        with _runtime(torch, self.params["threads"]), torch.no_grad():
            if self.embeddings is None:
                values = _dense_batch(torch, self.matrix, [user])
                scores = self.model(values)[0][0]
            else:
                scores = self.embeddings[user] @ self.embeddings[self.matrix.shape[0]:].T
            _need(torch.isfinite(scores).all().item(), "NEURAL_NONFINITE_SCORE")
            return scores.detach().cpu().numpy().copy()


def fit(method, matrix, *, seed, stop, **params):
    """Train one explicit configuration and return full-catalog score(user)."""
    validate_parameters(method, params)
    _need(type(seed) is int and 0 <= seed < 2**63 and callable(stop), "NEURAL_SEED_OR_STOP")
    p = deepcopy(params)
    x, estimate = _matrix(method, matrix, p, stop)
    import torch  # Optional until an actual neural configuration is executed.

    rng = np.random.default_rng(seed)
    updates = 0
    with _runtime(torch, p["threads"], seed=seed):
        _stop(stop)
        model = _make_model(torch, method, x, p)
        optimizer = torch.optim.Adam(model.parameters(), lr=p["learning_rate"],
            betas=(p["adam_beta1"], p["adam_beta2"]), eps=p["adam_epsilon"],
            weight_decay=0, amsgrad=False, foreach=False, fused=False)
        model.train()
        for epoch in range(p["epochs"]):
            _stop(stop)
            order = rng.permutation(x.shape[0]) if method != "LightGCN" else None
            count = x.shape[0] if order is not None else p["samples_per_epoch"]
            for start in range(0, count, p["batch_size"]):
                _stop(stop)
                end = min(start + p["batch_size"], count)
                batch = (_dense_batch(torch, x, order[start:end]) if order is not None
                         else _triples(torch, x, rng, end - start, stop))
                optimizer.zero_grad(set_to_none=True)
                loss = _objective(torch, method, model, batch, p, updates)
                _need(torch.isfinite(loss).item(), "NEURAL_NONFINITE_LOSS")
                loss.backward()
                _need(all(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                          for parameter in model.parameters()), "NEURAL_NONFINITE_GRADIENT")
                optimizer.step()
                updates += 1
                _stop(stop)
            _need(all(torch.isfinite(parameter).all().item() for parameter in model.parameters()),
                  "NEURAL_NONFINITE_WEIGHTS")
        del optimizer
        model.eval()
        model.requires_grad_(False)
        result = _Scorer(torch, method, model, x, p, stop, dict(method=method,
            rows=x.shape[0], columns=x.shape[1], positive_edges=x.nnz, epochs=p["epochs"],
            updates=updates, memory_estimate_bytes=estimate, device="cpu", dtype=p["dtype"],
            recovery_status=RECOVERY_STATUS, checkpoint=False))
        _stop(stop)
        return result
