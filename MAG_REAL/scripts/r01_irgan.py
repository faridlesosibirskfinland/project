"""Explicit pointwise MF IRGAN for the complete R01 input catalogue.

Primary definitions: Wang et al., arXiv:1705.10513v2, equations (13),
(22)--(24), and geek-ai/irgan/item_recommendation/{cf_gan,gen_model,
dis_model,cf_dns,dis_model_dns}.py. This is an original implementation.

The independent generator and discriminator score b_i + <u, v_i>.
Discriminator examples use ALL items, including observed positives, sampled
with replacement from softmax(G / d_temperature). Generator updates use
q = (1-alpha) p + alpha uniform(positives), p = softmax(G), and the detached
importance-corrected reward (2 sigmoid(D)-1) p/q. Only G ranks at inference.

Generator pretraining is explicit BPR-DNS, with negatives selected from the
unobserved catalogue at the beginning of each epoch. Its last epoch is kept.
The author's external pretrained pickle and best-P@5-on-test selection are
NOT loaded or reproduced. The discriminator starts independently at random.
The complete recipe still requires scientific registration; no defaults or
QUALIFIED admission are provided here.

The author's TensorFlow discriminator minimizes a VECTOR loss. TensorFlow
therefore sums BCE and repeats its scalar sampled L2 term for every example.
The mandatory d_loss_reduction tag declares this convention explicitly.
The SGD learning rates and L2 coefficients consequently depend on batch size.

Only one full-catalogue score/probability vector is needed at a time; no dense
user-by-item score table is built. max_bytes is an array/workspace preflight,
not an OS RSS hard cap. Torch CPU kernels are cooperative-stop boundaries.
There is no optimizer/model checkpoint: interrupted fits restart from seed.
"""

from contextlib import contextmanager
from copy import deepcopy
import math
import threading

import numpy as np
from scipy import sparse


DEPENDENCIES = ("numpy", "scipy", "torch")
SOURCE_FILES = ("r01_irgan.py",)
RECOVERY_STATUS = "DETERMINISTIC_FULL_FIT_RESTART"
PARAMETERS = {"IRGAN": frozenset((
    "g_rank", "d_rank", "rounds", "d_epochs", "g_epochs", "d_batch_pairs",
    "d_sample_refresh", "d_temperature", "g_samples_per_positive",
    "g_positive_mixture", "g_learning_rate", "d_learning_rate", "g_l2",
    "d_l2", "g_init_scale", "d_init_scale", "g_pretrain_epochs",
    "g_pretrain_candidates", "g_pretrain_learning_rate", "g_pretrain_l2",
    "threads", "max_bytes", "dtype", "device", "optimizer", "variant",
    "initialization", "pretraining", "pretrain_selection", "d_loss_reduction",
    "g_reward", "g_proposal", "catalog_policy", "returned_model"))}
METHODS = frozenset(PARAMETERS)
_LOCK = threading.RLock()


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_parameters(method, params):
    """Validate complete JSON-compatible settings without importing Torch."""
    _need(method in METHODS, "IRGAN_METHOD")
    _need(type(params) is dict and set(params) == PARAMETERS[method],
          "EXPLICIT_IRGAN_PARAMETERS")
    integer_keys = ("g_rank", "d_rank", "rounds", "d_epochs", "g_epochs",
        "d_batch_pairs", "d_sample_refresh", "g_samples_per_positive",
        "g_pretrain_epochs", "g_pretrain_candidates", "threads", "max_bytes")
    _need(all(type(params[key]) is int and params[key] > 0 for key in integer_keys),
          "IRGAN_PARAMETERS")
    _need(all(_finite(params[key]) and params[key] > 0 for key in
        ("d_temperature", "g_learning_rate", "d_learning_rate", "g_init_scale",
         "d_init_scale", "g_pretrain_learning_rate")), "IRGAN_PARAMETERS")
    _need(all(_finite(params[key]) and params[key] >= 0 for key in
        ("g_l2", "d_l2", "g_pretrain_l2"))
        and _finite(params["g_positive_mixture"])
        and 0 <= params["g_positive_mixture"] < 1, "IRGAN_PARAMETERS")
    fixed = dict(device="cpu", optimizer="sgd", variant="pointwise_mf",
        initialization="uniform_zero_bias", pretraining="generator_bpr_dns",
        pretrain_selection="last_epoch", d_loss_reduction="sum_bce_plus_batch_l2",
        g_reward="two_sigmoid_minus_one", g_proposal="model_positive_mixture",
        catalog_policy="all_input_columns", returned_model="generator")
    _need(all(params[key] == value for key, value in fixed.items())
          and params["dtype"] in ("float32", "float64"), "IRGAN_PARAMETERS")


def _stop(callback):
    if callback():
        raise InterruptedError()


def memory_estimate(shape, nnz, params):
    """Estimate owned CSR, models, dense gradients, sample caches and vectors."""
    n, m = map(int, shape)
    size = np.dtype(params["dtype"]).itemsize
    g = (n + m) * params["g_rank"] + m
    d = (n + m) * params["d_rank"] + m
    csr = 16 * int(nnz) + 8 * (n + 1)
    pairs = min(params["d_batch_pairs"], int(nnz))
    # A binary user row cannot have more than m positives. Include policy
    # samples and their indexed embeddings even when many draws repeat.
    draws = params["g_samples_per_positive"] * m
    rank = max(params["g_rank"], params["d_rank"])
    return (3 * csr + 16 * int(nnz) + size * (8 * (g + d) + 24 * m)
            + (64 + 8 * size * rank) * (2 * pairs + draws)
            + 32 * params["g_pretrain_candidates"] + 32 * m)


def _matrix(matrix, p, stop):
    _stop(stop)
    _need(sparse.issparse(matrix) and getattr(matrix, "ndim", None) == 2
          and all(int(v) > 0 for v in matrix.shape), "IRGAN_MATRIX")
    values = matrix.data
    _need(values.dtype.kind in "biuf", "IRGAN_MATRIX")
    estimate = memory_estimate(matrix.shape, matrix.nnz, p)
    _need(estimate <= p["max_bytes"], "IRGAN_MEMORY_BUDGET")
    _need(np.isfinite(values).all() and np.isin(values, (0, 1)).all(),
          "IRGAN_BINARY_MATRIX")
    try:
        x = sparse.csr_matrix(matrix, dtype=p["dtype"], copy=True)
        # A constructed CSR may carry invalid indices. In particular -1
        # would silently mean the last item when later used to index Torch.
        x.check_format(full_check=True)
    except (ValueError, TypeError, OverflowError) as error:
        raise RuntimeError("IRGAN_MATRIX") from error
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    _need(x.nnz > 0 and np.all(x.data == 1) and np.all(np.diff(x.indptr) > 0),
          "IRGAN_BINARY_MATRIX")
    _need(np.all(np.diff(x.indptr) < x.shape[1]), "IRGAN_NO_PRETRAIN_NEGATIVES")
    _stop(stop)
    return x, estimate


@contextmanager
def _runtime(torch, threads, *, seed=None):
    """Restore process CPU RNG/determinism/thread settings on every exit."""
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


def _make_mf(torch, shape, rank, scale, dtype):
    """Exposed internally for independent fixed-parameter formula controls."""
    class MF(torch.nn.Module):
        def __init__(self):
            super().__init__()
            n, m = shape
            self.users = torch.nn.Parameter(torch.empty((n, rank), dtype=dtype, device="cpu"))
            self.items = torch.nn.Parameter(torch.empty((m, rank), dtype=dtype, device="cpu"))
            self.bias = torch.nn.Parameter(torch.zeros(m, dtype=dtype, device="cpu"))
            torch.nn.init.uniform_(self.users, -scale, scale)
            torch.nn.init.uniform_(self.items, -scale, scale)

        def all_logits(self, user):
            return self.items @ self.users[user] + self.bias

        def logits(self, users, items):
            return (self.users[users] * self.items[items]).sum(-1) + self.bias[items]

    return MF()


def _sampled_l2(model, users, items):
    return (model.users[users].square().sum() + model.items[items].square().sum()
            + model.bias[items].square().sum()) / 2


def _d_loss(torch, model, users, items, labels, coefficient):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        model.logits(users, items), labels, reduction="sum")
    return bce + len(labels) * coefficient * _sampled_l2(model, users, items)


def _pretrain_loss(torch, model, user, positive, negative, coefficient):
    margin = model.logits(user, positive) - model.logits(user, negative)
    penalty = (model.users[user].square().sum() + model.items[positive].square().sum()
        + model.items[negative].square().sum() + model.bias[positive].square().sum()
        + model.bias[negative].square().sum()) / 2
    return torch.nn.functional.softplus(-margin).mean() + coefficient * penalty


def _policy(torch, logits, positives, alpha):
    """Return differentiable log p and detached normalized p, q."""
    logp = torch.nn.functional.log_softmax(logits, dim=0)
    p = logp.detach().exp()
    p = p / p.sum()
    q = (1 - alpha) * p
    q[positives] += alpha / len(positives)
    q = q / q.sum()
    _need(torch.isfinite(logp).all().item() and torch.isfinite(q).all().item(),
          "IRGAN_NONFINITE_POLICY")
    return logp, p, q


def _g_loss(torch, generator, discriminator, user, samples, logp, p, q, coefficient):
    # Both reward and sampling correction are constants in the score-function
    # estimator. Backpropagating through p/q would be a different estimator.
    with torch.no_grad():
        reward = 2 * torch.sigmoid(discriminator.logits(user, samples)) - 1
        corrected = reward * p[samples] / q[samples]
    likelihood = -(logp[samples] * corrected).mean()
    return likelihood + coefficient * _sampled_l2(generator, user, samples)


def _step(torch, model, loss, learning_rate, stop):
    _stop(stop)
    _need(torch.isfinite(loss).item(), "IRGAN_NONFINITE_LOSS")
    model.zero_grad(set_to_none=True)
    loss.backward()
    _stop(stop)
    _need(all(value.grad is not None and torch.isfinite(value.grad).all().item()
              for value in model.parameters()), "IRGAN_NONFINITE_GRADIENT")
    with torch.no_grad():
        for value in model.parameters():
            value.add_(value.grad, alpha=-learning_rate)
    _need(all(torch.isfinite(value).all().item() for value in model.parameters()),
          "IRGAN_NONFINITE_WEIGHTS")
    _stop(stop)


def _dns_samples(torch, model, x, rng, candidates, stop):
    """One frozen-per-epoch DNS draw per positive; first candidate wins ties."""
    selected = np.empty(x.nnz, dtype=np.int64)
    for user in range(x.shape[0]):
        _stop(stop)
        begin, end = x.indptr[user:user + 2]
        positives = x.indices[begin:end]
        gaps = positives - np.arange(len(positives), dtype=np.int64)
        with torch.no_grad():
            logits = model.all_logits(user).detach().cpu().numpy()
        _need(np.isfinite(logits).all(), "IRGAN_NONFINITE_SCORE")
        for offset in range(begin, end):
            _stop(stop)
            missing = rng.integers(x.shape[1] - len(positives), size=candidates, dtype=np.int64)
            choices = missing + np.searchsorted(gaps, missing, side="right")
            selected[offset] = choices[int(np.argmax(logits[choices]))]
    return selected


def _d_samples(torch, generator, x, temperature, stop):
    """Unrestricted full-catalogue negatives, including possible positives."""
    selected = np.empty(x.nnz, dtype=np.int64)
    for user in range(x.shape[0]):
        _stop(stop)
        begin, end = x.indptr[user:user + 2]
        with torch.no_grad():
            prob = torch.softmax(generator.all_logits(user) / temperature, dim=0)
            _need(torch.isfinite(prob).all().item(), "IRGAN_NONFINITE_POLICY")
            selected[begin:end] = torch.multinomial(prob, int(end - begin), replacement=True).numpy()
        _stop(stop)
    return selected


def _pairs(torch, x, negatives, begin, end):
    positions = np.arange(begin, end, dtype=np.int64)
    users = np.repeat(np.searchsorted(x.indptr, positions, side="right") - 1, 2)
    items = np.empty(2 * len(positions), dtype=np.int64)
    items[0::2], items[1::2] = x.indices[begin:end], negatives[begin:end]
    labels = np.zeros(len(items), dtype=x.dtype)
    labels[0::2] = 1
    return tuple(torch.from_numpy(value) for value in (users, items, labels))


class _Scorer:
    def __init__(self, torch, generator, shape, params, stop, info):
        self.torch, self.model, self.shape = torch, generator, tuple(shape)
        self.params, self.stop, self.info = deepcopy(params), stop, info

    def __call__(self, user):
        _need(type(user) is int and 0 <= user < self.shape[0], "IRGAN_USER")
        _stop(self.stop)
        with _runtime(self.torch, self.params["threads"]), self.torch.no_grad():
            value = self.model.all_logits(user)
            _need(self.torch.isfinite(value).all().item(), "IRGAN_NONFINITE_SCORE")
            result = value.detach().cpu().numpy().copy()
        _stop(self.stop)
        return result


def fit(method, matrix, *, seed, stop, **params):
    """Fit the whole explicit recipe and return generator score(user)."""
    validate_parameters(method, params)
    _need(type(seed) is int and 0 <= seed < 2**63 and callable(stop), "IRGAN_SEED_OR_STOP")
    p = deepcopy(params)
    x, estimate = _matrix(matrix, p, stop)
    import torch  # Optional until actual IRGAN training; CPU only.

    rng = np.random.default_rng(seed)
    counts = dict(g_pretrain_updates=0, d_updates=0, g_updates=0, d_sample_refreshes=0)
    with _runtime(torch, p["threads"], seed=seed):
        _stop(stop)
        dtype = getattr(torch, p["dtype"])
        generator = _make_mf(torch, x.shape, p["g_rank"], p["g_init_scale"], dtype)
        discriminator = _make_mf(torch, x.shape, p["d_rank"], p["d_init_scale"], dtype)
        for _ in range(p["g_pretrain_epochs"]):
            negatives = _dns_samples(torch, generator, x, rng, p["g_pretrain_candidates"], stop)
            for user in range(x.shape[0]):
                for position in range(x.indptr[user], x.indptr[user + 1]):
                    _stop(stop)
                    loss = _pretrain_loss(torch, generator, user, int(x.indices[position]),
                        int(negatives[position]), p["g_pretrain_l2"])
                    _step(torch, generator, loss, p["g_pretrain_learning_rate"], stop)
                    counts["g_pretrain_updates"] += 1
        del negatives
        for _ in range(p["rounds"]):
            for epoch in range(p["d_epochs"]):
                if epoch % p["d_sample_refresh"] == 0:
                    negatives = _d_samples(torch, generator, x, p["d_temperature"], stop)
                    counts["d_sample_refreshes"] += 1
                for begin in range(0, x.nnz, p["d_batch_pairs"]):
                    _stop(stop)
                    users, items, labels = _pairs(torch, x, negatives, begin,
                                                 min(begin + p["d_batch_pairs"], x.nnz))
                    loss = _d_loss(torch, discriminator, users, items, labels, p["d_l2"])
                    _step(torch, discriminator, loss, p["d_learning_rate"], stop)
                    counts["d_updates"] += 1
            del negatives
            for _ in range(p["g_epochs"]):
                for user in range(x.shape[0]):
                    _stop(stop)
                    positives = torch.from_numpy(x.indices[x.indptr[user]:x.indptr[user + 1]].astype(np.int64))
                    logp, prob, proposal = _policy(torch, generator.all_logits(user),
                                                 positives, p["g_positive_mixture"])
                    samples = torch.multinomial(proposal, p["g_samples_per_positive"] * len(positives),
                                                replacement=True)
                    loss = _g_loss(torch, generator, discriminator, user, samples,
                                   logp, prob, proposal, p["g_l2"])
                    _step(torch, generator, loss, p["g_learning_rate"], stop)
                    counts["g_updates"] += 1
        generator.zero_grad(set_to_none=True)
        generator.eval().requires_grad_(False)
        result = _Scorer(torch, generator, x.shape, p, stop, dict(method=method,
            rows=x.shape[0], columns=x.shape[1], positive_edges=x.nnz,
            memory_estimate_bytes=estimate, dtype=p["dtype"], device="cpu",
            returned_model="generator", recovery_status=RECOVERY_STATUS, checkpoint=False,
            pretrain_selection="last_epoch", **counts))
        _stop(stop)
        return result
