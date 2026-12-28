"""Approved R01 ID-MLP Two-Tower variant: normalized vectors and pairwise BPR.

Each tower is an actual nonlinear MLP over canonical one-hot IDs. Its first
linear map is represented by an embedding table plus bias, avoiding dense
one-hot arrays. Both towers require at least one hidden layer. No auxiliary
features, sampled catalog fallback, dropout or embedding-only MF is substituted.

Every numeric setting is explicit. BPR is averaged over sampled triples; the
explicit all_parameters L2 term is l2/2 times the sum of all parameter squares.
Normalization divides by max(L2 norm, normalization_epsilon). All item columns,
including zero-positive columns, remain model outputs and negative candidates.

CPU only. max_bytes is an array preflight estimate, not an OS RSS limit. Stop
is cooperative. Interrupted fitting is discarded and restarted from the seed;
no model/optimizer checkpoint or scientific qualification is claimed.
"""
from copy import deepcopy
import math
import numpy as np
from scipy import sparse
from r01_neural_adapters import _runtime, _stop, _triples, RECOVERY_STATUS


METHODS = frozenset(("Two-Tower",))
DEPENDENCIES = ("numpy", "scipy", "torch")
SOURCE_FILES = ("r01_two_tower.py", "r01_neural_adapters.py")
PARAMETERS = {"Two-Tower": frozenset((
    "user_hidden_dims", "item_hidden_dims", "output_dim", "activation", "normalization_epsilon",
    "weight_init", "bias_std", "epochs", "batch_size", "samples_per_epoch",
    "learning_rate", "optimizer", "adam_beta1", "adam_beta2", "adam_epsilon", "l2", "l2_scope",
    "dtype", "device", "threads", "max_bytes", "loss", "catalog_policy", "input_encoding",
    "sampling", "negative_sampling", "empty_user_policy", "saturated_user_policy",
))}


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_parameters(method, params):
    """Complete JSON-compatible configuration; metadata import needs no Torch."""
    _need(type(method) is str and method in METHODS, "TWO_TOWER_METHOD")
    _need(type(params) is dict and set(params) == PARAMETERS[method], "EXPLICIT_TWO_TOWER_PARAMETERS")
    p = params
    _need(all(type(p[key]) is int and p[key] > 0 for key in
              ("output_dim", "epochs", "batch_size", "samples_per_epoch", "threads", "max_bytes")),
          "TWO_TOWER_PARAMETERS")
    _need(all(type(p[key]) is list and p[key] and all(type(n) is int and n > 0 for n in p[key])
              for key in ("user_hidden_dims", "item_hidden_dims")), "TWO_TOWER_PARAMETERS")
    _need(all(_finite(p[key]) and p[key] > 0 for key in
              ("learning_rate", "adam_epsilon", "normalization_epsilon"))
          and all(_finite(p[key]) and 0 <= p[key] < 1 for key in ("adam_beta1", "adam_beta2"))
          and all(_finite(p[key]) and p[key] >= 0 for key in ("l2", "bias_std")), "TWO_TOWER_PARAMETERS")
    _need(p["activation"] in ("relu", "tanh") and p["weight_init"] == "xavier_uniform"
          and p["optimizer"] == "adam" and p["l2_scope"] == "all_parameters"
          and p["device"] == "cpu" and p["dtype"] in ("float32", "float64")
          and p["loss"] == "bpr" and p["catalog_policy"] == "all_input_columns"
          and p["input_encoding"] == "canonical_id"
          and p["sampling"] == "uniform_user_positive" and p["negative_sampling"] == "uniform_unobserved"
          and p["empty_user_policy"] == p["saturated_user_policy"] == "error", "TWO_TOWER_PARAMETERS")


def _parameter_count(count, hidden, output):
    return count * hidden[0] + hidden[0] + sum(
        (left + 1) * right for left, right in zip(hidden, [*hidden[1:], output]))


def memory_estimate(shape, nnz, p):
    """Conservative live-array budget; framework/Python process RSS is separate."""
    n, m = map(int, shape)
    unit = np.dtype(p["dtype"]).itemsize
    parameters = (_parameter_count(n, p["user_hidden_dims"], p["output_dim"])
                  + _parameter_count(m, p["item_hidden_dims"], p["output_dim"]))
    batch = min(p["batch_size"], max(p["samples_per_epoch"], m))
    activations = batch * (sum(p["user_hidden_dims"]) + 2 * sum(p["item_hidden_dims"]) + 6 * p["output_dim"])
    csr = 16 * int(nnz) + 8 * (n + 1)
    return 3 * csr + unit * (12 * parameters + 12 * activations + m * p["output_dim"] + 4 * m) + 96 * batch + 32 * m


def _matrix(matrix, p, stop):
    _need(sparse.issparse(matrix) and matrix.format == "csr" and matrix.ndim == 2
          and min(matrix.shape) > 0 and matrix.dtype.kind in "biuf", "TWO_TOWER_MATRIX")
    estimate = memory_estimate(matrix.shape, matrix.nnz, p)
    _need(estimate <= p["max_bytes"], "TWO_TOWER_MEMORY_BUDGET")
    _stop(stop)
    _need(np.isfinite(matrix.data).all() and np.isin(matrix.data, (0, 1)).all(), "TWO_TOWER_BINARY_MATRIX")
    # Sum duplicate entries before compacting to bytes; uint8 summation could
    # turn 257 duplicate positives into an incorrectly accepted single 1.
    x = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    try:
        x.check_format(full_check=True)
    except (ValueError, TypeError) as error:
        raise RuntimeError("TWO_TOWER_MATRIX") from error
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    _need(x.nnz > 0 and np.all(x.data == 1), "TWO_TOWER_BINARY_MATRIX")
    x.data = x.data.astype(np.uint8)
    counts = np.diff(x.indptr)
    _need(np.all(counts > 0), "TWO_TOWER_EMPTY_USER")
    _need(np.all(counts < x.shape[1]), "TWO_TOWER_SATURATED_USER")
    _stop(stop)
    return x, estimate


def _make_model(torch, shape, p):
    """Lazy module types; no one-hot interaction or full user×item allocation."""
    nn, functional = torch.nn, torch.nn.functional
    dtype = getattr(torch, p["dtype"])

    def initialize_bias(bias):
        if p["bias_std"]:
            nn.init.trunc_normal_(bias, mean=0, std=p["bias_std"], a=-2 * p["bias_std"], b=2 * p["bias_std"])
        else:
            nn.init.zeros_(bias)

    class Tower(nn.Module):
        def __init__(self, count, hidden):
            super().__init__()
            # Mathematically the first Linear(one_hot(ID)) weight column.
            self.lookup = nn.Embedding(count, hidden[0], dtype=dtype, device="cpu")
            self.bias = nn.Parameter(torch.empty(hidden[0], dtype=dtype, device="cpu"))
            nn.init.xavier_uniform_(self.lookup.weight)
            initialize_bias(self.bias)
            self.layers = nn.ModuleList()
            for left, right in zip(hidden, [*hidden[1:], p["output_dim"]]):
                layer = nn.Linear(left, right, dtype=dtype, device="cpu")
                nn.init.xavier_uniform_(layer.weight)
                initialize_bias(layer.bias)
                self.layers.append(layer)

        def activation(self, values):
            return torch.tanh(values) if p["activation"] == "tanh" else functional.relu(values)

        def raw(self, ids):
            value = self.activation(self.lookup(ids) + self.bias)
            for index, layer in enumerate(self.layers):
                value = layer(value)
                if index + 1 < len(self.layers):
                    value = self.activation(value)
            return value

        def forward(self, ids):
            return functional.normalize(self.raw(ids), p=2, dim=-1, eps=p["normalization_epsilon"])

    class TwoTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.user = Tower(shape[0], p["user_hidden_dims"])
            self.item = Tower(shape[1], p["item_hidden_dims"])

        def pair_scores(self, users, items):
            return (self.user(users) * self.item(items)).sum(1)

    return TwoTower()


def _sample(torch, matrix, rng, count, stop):
    users, positive, negative = _triples(torch, matrix, rng, count, stop)
    # The shared graph sampler returns item IDs offset by the user count.
    return users, positive - matrix.shape[0], negative - matrix.shape[0]


def _objective(torch, model, batch, p):
    users, positive, negative = batch
    user_vectors = model.user(users)
    item_vectors = model.item(torch.cat((positive, negative)))
    pos, neg = item_vectors.chunk(2)
    loss = torch.nn.functional.softplus((user_vectors * (neg - pos)).sum(1)).mean()
    regularizer = sum(parameter.square().sum() for parameter in model.parameters())
    return loss + p["l2"] * regularizer / 2


class _Scorer:
    def __init__(self, torch, model, matrix, params, stop, info):
        self.torch, self.model, self.matrix = torch, model, matrix
        self.params, self.stop, self.info = deepcopy(params), stop, info
        self.items = torch.empty((matrix.shape[1], params["output_dim"]),
                                 dtype=getattr(torch, params["dtype"]), device="cpu")
        with torch.no_grad():
            for first in range(0, matrix.shape[1], params["batch_size"]):
                _stop(stop)
                last = min(first + params["batch_size"], matrix.shape[1])
                self.items[first:last] = model.item(torch.arange(first, last, dtype=torch.int64, device="cpu"))
        _need(torch.isfinite(self.items).all().item(), "TWO_TOWER_NONFINITE_SCORE")

    def __call__(self, user):
        _need(type(user) is int and 0 <= user < self.matrix.shape[0], "TWO_TOWER_USER")
        _stop(self.stop)
        torch = self.torch
        with _runtime(torch, self.params["threads"]), torch.no_grad():
            vector = self.model.user(torch.tensor([user], dtype=torch.int64, device="cpu"))[0]
            score = self.items @ vector
            _need(torch.isfinite(score).all().item(), "TWO_TOWER_NONFINITE_SCORE")
            _stop(self.stop)
            return score.numpy().copy()


def fit(method, matrix, *, seed, stop, **params):
    validate_parameters(method, params)
    _need(type(seed) is int and 0 <= seed < 2**63 and callable(stop), "TWO_TOWER_SEED_OR_STOP")
    p = deepcopy(params)
    x, estimate = _matrix(matrix, p, stop)
    import torch
    rng = np.random.default_rng(seed)
    updates = 0
    with _runtime(torch, p["threads"], seed=seed):
        _stop(stop)
        model = _make_model(torch, x.shape, p)
        optimizer = torch.optim.Adam(model.parameters(), lr=p["learning_rate"],
            betas=(p["adam_beta1"], p["adam_beta2"]), eps=p["adam_epsilon"],
            weight_decay=0, amsgrad=False, foreach=False, fused=False)
        model.train()
        for epoch in range(p["epochs"]):
            _stop(stop)
            for first in range(0, p["samples_per_epoch"], p["batch_size"]):
                _stop(stop)
                count = min(p["batch_size"], p["samples_per_epoch"] - first)
                batch = _sample(torch, x, rng, count, stop)
                optimizer.zero_grad(set_to_none=True)
                loss = _objective(torch, model, batch, p)
                _need(torch.isfinite(loss).item(), "TWO_TOWER_NONFINITE_LOSS")
                loss.backward()
                _need(all(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                          for parameter in model.parameters()), "TWO_TOWER_NONFINITE_GRADIENT")
                optimizer.step()
                updates += 1
                _stop(stop)
            _need(all(torch.isfinite(parameter).all().item() for parameter in model.parameters()),
                  "TWO_TOWER_NONFINITE_WEIGHTS")
        del optimizer
        model.eval()
        model.requires_grad_(False)
        result = _Scorer(torch, model, x, p, stop, dict(method=method, rows=x.shape[0], columns=x.shape[1],
            positive_edges=x.nnz, updates=updates, epochs=p["epochs"], memory_estimate_bytes=estimate,
            device="cpu", dtype=p["dtype"], recovery_status=RECOVERY_STATUS, checkpoint=False))
        _stop(stop)
        return result
