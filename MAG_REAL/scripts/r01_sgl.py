"""Full-catalog SGL-ED with exact, memory-bounded same-type InfoNCE.

Mechanism reference: wujcan/SGL-Torch commit
c56328817daa6ebd7669cb9c0429a1f0f3dad5b9, and arXiv:2010.10783v4.
Each epoch draws two independent uniform fixed-size edge subsets. The same
normalized view graph is used by every LightGCN layer. Recommendation uses
the original graph. User and item contrastive denominators are separate and
contain the complete respective input groups, including cold item columns.
Repeated batch anchors contribute repeatedly; BPR, InfoNCE and initial-embedding
regularization are summed, as in the author's PyTorch training code.

Every setting below must be supplied. Numerical fixture values are not study
defaults. Full-catalog CSR input is never trimmed. Empty training users and
users without a possible negative are rejected instead of silently removed.
The original sampler's law is preserved: a uniform user, a uniform positive,
one uniform unobserved item, and positive-edge-count samples per epoch. This
adapter does not promise the author's legacy RNG bit sequence.

The chunked contrastive operator recomputes bounded logits in backward; simply
accumulating ordinary chunk losses would retain every logit matrix in autograd.
max_bytes is an allocation estimate, not an OS RSS limit. Stop is cooperative.
There is no optimizer checkpoint or scientific qualification in this module.
"""

from copy import deepcopy
import math

import numpy as np
from scipy import sparse

import r01_neural_adapters as _common


METHODS = frozenset(("SGL",))
DEPENDENCIES = ("numpy", "scipy", "torch")
SOURCE_FILES = ("r01_sgl.py", "r01_neural_adapters.py")
RECOVERY_STATUS = "DETERMINISTIC_FULL_FIT_RESTART"
PARAMETERS = {"SGL": frozenset((
    "epochs", "batch_size", "learning_rate", "optimizer", "adam_beta1",
    "adam_beta2", "adam_epsilon", "l2", "dtype", "device", "threads",
    "max_bytes", "catalog_policy", "rank", "layers", "layer_weights",
    "weight_init", "init_gain", "sampling", "negative_sampling",
    "samples_per_epoch", "graph_augmentation", "edge_sampling",
    "view_resampling", "ssl_temperature", "ssl_weight", "ssl_ratio",
    "ssl_normalization_epsilon", "ssl_groups", "ssl_direction", "ssl_anchors",
    "loss", "loss_reduction", "contrastive_anchor_chunk", "contrastive_candidate_chunk",
))}


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_parameters(method, params):
    """Strict metadata validation; importing this module does not import Torch."""
    _need(method in METHODS, "SGL_METHOD")
    _need(type(params) is dict and set(params) == PARAMETERS[method], "EXPLICIT_SGL_PARAMETERS")
    p = params
    _need(all(type(p[key]) is int and p[key] > 0 for key in (
        "epochs", "batch_size", "rank", "layers", "threads", "max_bytes",
        "contrastive_anchor_chunk", "contrastive_candidate_chunk")), "SGL_PARAMETERS")
    _need(all(_positive(p[key]) for key in (
        "learning_rate", "adam_epsilon", "init_gain", "ssl_temperature",
        "ssl_normalization_epsilon")), "SGL_PARAMETERS")
    _need(all(type(p[key]) in (int, float) and math.isfinite(p[key]) and p[key] >= 0
              for key in ("l2", "ssl_weight")), "SGL_PARAMETERS")
    _need(all(type(p[key]) in (int, float) and math.isfinite(p[key]) and 0 <= p[key] < 1
              for key in ("adam_beta1", "adam_beta2")), "SGL_PARAMETERS")
    _need(type(p["ssl_ratio"]) in (int, float) and math.isfinite(p["ssl_ratio"])
          and 0 <= p["ssl_ratio"] <= 1, "SGL_PARAMETERS")
    literals = {
        "optimizer": "adam", "device": "cpu", "catalog_policy": "all_input_columns",
        "weight_init": "xavier_uniform", "sampling": "uniform_user_positive",
        "negative_sampling": "uniform_unobserved", "samples_per_epoch": "positive_edge_count",
        "graph_augmentation": "edge_dropout", "edge_sampling": "uniform_fixed_size_without_replacement",
        "view_resampling": "epoch", "ssl_groups": "separate_users_items",
        "ssl_direction": "view1_to_view2", "ssl_anchors": "batch_occurrences",
        "loss": "bpr_plus_infonce", "loss_reduction": "sum",
    }
    _need(all(type(p[key]) is str and p[key] == value for key, value in literals.items())
          and type(p["dtype"]) is str and p["dtype"] in ("float32", "float64"), "SGL_PARAMETERS")
    weights = p["layer_weights"]
    # SGL-Torch uses an unweighted mean of layers 0..L. A different weight
    # vector would be another variant; it is not silently accepted here.
    _need(type(weights) is list and len(weights) == p["layers"] + 1
          and all(type(value) in (int, float) and value == 1 / (p["layers"] + 1)
                  for value in weights), "SGL_UNIFORM_LAYER_WEIGHTS")


def dependencies(method):
    _need(method in METHODS, "SGL_METHOD")
    return DEPENDENCIES


def source_files(method):
    _need(method in METHODS, "SGL_METHOD")
    return SOURCE_FILES


def memory_estimate(shape, nnz, params):
    """Conservative explicit-array accounting, independent of user×item size."""
    n, m = map(int, shape)
    edges = int(nnz)
    nodes = n + m
    item = np.dtype(params["dtype"]).itemsize
    rank = params["rank"]
    batch = min(params["batch_size"], edges)
    anchor = min(params["contrastive_anchor_chunk"], batch)
    candidates = min(params["contrastive_candidate_chunk"], max(n, m))
    csr_and_views = 512 * edges + 160 * nodes + 32 * (n + 1)
    parameters_states_and_activations = item * nodes * rank * (32 + 6 * (params["layers"] + 1))
    contrastive_blocks = item * (8 * anchor * candidates + 16 * batch * rank + 6 * batch)
    index_and_output = 64 * batch + 4 * item * m
    return 65536 + csr_and_views + parameters_states_and_activations + contrastive_blocks + index_and_output


def _matrix(matrix, p, stop):
    _common._stop(stop)
    _need(sparse.issparse(matrix) and getattr(matrix, "format", None) == "csr"
          and matrix.ndim == 2 and matrix.shape[0] > 0 and matrix.shape[1] > 0, "SGL_CSR_MATRIX")
    estimate = memory_estimate(matrix.shape, matrix.nnz, p)
    _need(estimate <= p["max_bytes"], "SGL_MEMORY_BUDGET")
    # Check before the dtype conversion, including extended-precision inputs.
    _need(matrix.data.dtype.kind in "biuf" and np.isfinite(matrix.data).all()
          and np.isin(matrix.data, (0, 1)).all(), "SGL_BINARY_MATRIX")
    x = sparse.csr_matrix(matrix, dtype=p["dtype"], copy=True)
    try:
        x.check_format(full_check=True)
    except (ValueError, TypeError) as error:
        raise RuntimeError("SGL_CSR_MATRIX") from error
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    lengths = np.diff(x.indptr)
    _need(x.nnz > 0 and np.all(x.data == 1), "SGL_BINARY_MATRIX")
    _need(np.all(lengths > 0), "SGL_EMPTY_TRAINING_USER")
    _need(np.all(lengths < x.shape[1]), "SGL_NO_NEGATIVE")
    _common._stop(stop)
    return x, estimate


def _edge_view(x, rng, ratio, stop):
    """Uniform edge subset with the author's floor(E*(1-ratio)) rule."""
    _common._stop(stop)
    count = int(x.nnz * (1 - ratio))
    selected = rng.choice(x.nnz, size=count, replace=False)
    _common._stop(stop)
    coo = x.tocoo(copy=False)
    result = sparse.csr_matrix((np.ones(count, dtype=x.dtype),
        (coo.row[selected], coo.col[selected])), shape=x.shape, dtype=x.dtype)
    result.sort_indices()
    _common._stop(stop)
    return result


def _view_graph(torch, x, rng, ratio, stop):
    view = _edge_view(x, rng, ratio, stop)
    graph = _common._normalized_graph(torch, view)
    _common._stop(stop)
    return graph


def _make_model(torch, x, p):
    class SGL(torch.nn.Module):
        def __init__(self):
            super().__init__()
            dtype = getattr(torch, p["dtype"])
            self.users = torch.nn.Parameter(torch.empty((x.shape[0], p["rank"]), dtype=dtype, device="cpu"))
            self.items = torch.nn.Parameter(torch.empty((x.shape[1], p["rank"]), dtype=dtype, device="cpu"))
            # Separate tables preserve the source's fan-in/fan-out dimensions.
            torch.nn.init.xavier_uniform_(self.users, gain=p["init_gain"])
            torch.nn.init.xavier_uniform_(self.items, gain=p["init_gain"])
            self.register_buffer("adjacency", _common._normalized_graph(torch, x))

        def initial(self):
            return torch.cat((self.users, self.items), dim=0)

        def propagate(self, graph, stop, initial=None):
            value = self.initial() if initial is None else initial
            combined = p["layer_weights"][0] * value
            for weight in p["layer_weights"][1:]:
                _common._stop(stop)
                value = torch.sparse.mm(graph, value)
                combined = combined + weight * value
            _common._stop(stop)
            return combined

    return SGL()


def _info_nce(torch, query, candidates, positive_ids, p, stop):
    """Exact sum of InfoNCE; bounded forward AND first-order backward logits."""
    temperature = p["ssl_temperature"]
    anchor_chunk = p["contrastive_anchor_chunk"]
    candidate_chunk = p["contrastive_candidate_chunk"]

    class ExactInfoNCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, queries, keys, ids):
            log_normalizer = queries.new_empty(len(queries))
            total = queries.new_zeros(())
            for start in range(0, len(queries), anchor_chunk):
                _common._stop(stop)
                end = min(start + anchor_chunk, len(queries))
                block = queries[start:end]
                normalizer = block.new_full((len(block),), -math.inf)
                for first in range(0, len(keys), candidate_chunk):
                    _common._stop(stop)
                    logits = (block @ keys[first:first + candidate_chunk].T) / temperature
                    normalizer = torch.logaddexp(normalizer, torch.logsumexp(logits, dim=1))
                positive = (block * keys[ids[start:end]]).sum(1) / temperature
                total = total + (normalizer - positive).sum()
                log_normalizer[start:end] = normalizer
            ctx.save_for_backward(queries, keys, ids, log_normalizer)
            return total

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, output_gradient):
            queries, keys, ids, log_normalizer = ctx.saved_tensors
            query_gradient = torch.zeros_like(queries)
            key_gradient = torch.zeros_like(keys)
            for start in range(0, len(queries), anchor_chunk):
                _common._stop(stop)
                end = min(start + anchor_chunk, len(queries))
                block = queries[start:end]
                grad = query_gradient[start:end]
                for first in range(0, len(keys), candidate_chunk):
                    _common._stop(stop)
                    last = min(first + candidate_chunk, len(keys))
                    key_block = keys[first:last]
                    probabilities = ((block @ key_block.T) / temperature
                                     - log_normalizer[start:end, None]).exp()
                    grad.add_((probabilities @ key_block) / temperature)
                    key_gradient[first:last].add_((probabilities.T @ block) / temperature)
                selected = ids[start:end]
                grad.sub_(keys[selected] / temperature)
                key_gradient.index_add_(0, selected, -block / temperature)
            _common._stop(stop)
            return query_gradient * output_gradient, key_gradient * output_gradient, None

    return ExactInfoNCE.apply(query, candidates, positive_ids)


def _objective(torch, model, batch, views, p, stop):
    users, positives, negatives = batch
    n = len(model.users)
    initial = model.initial()
    recommendation = model.propagate(model.adjacency, stop, initial)
    first = model.propagate(views[0], stop, initial)
    second = model.propagate(views[1], stop, initial)
    first = torch.nn.functional.normalize(first, dim=1, eps=p["ssl_normalization_epsilon"])
    second = torch.nn.functional.normalize(second, dim=1, eps=p["ssl_normalization_epsilon"])
    margin = (recommendation[users] * (recommendation[positives] - recommendation[negatives])).sum(1)
    bpr = torch.nn.functional.softplus(-margin).sum()
    l2 = 0.5 * sum(initial[index].square().sum() for index in batch)
    user_loss = _info_nce(torch, first[users], second[:n], users, p, stop)
    item_loss = _info_nce(torch, first[positives], second[n:], positives - n, p, stop)
    return bpr + p["l2"] * l2 + p["ssl_weight"] * (user_loss + item_loss)


class _Scorer:
    def __init__(self, torch, model, shape, p, stop, info):
        self.torch, self.model, self.shape = torch, model, shape
        self.params, self.stop, self.info = deepcopy(p), stop, info
        with torch.no_grad():
            self.embeddings = model.propagate(model.adjacency, stop).detach()

    def __call__(self, user):
        _need(type(user) is int and 0 <= user < self.shape[0], "SGL_USER")
        _common._stop(self.stop)
        torch = self.torch
        with _common._runtime(torch, self.params["threads"]), torch.no_grad():
            scores = self.embeddings[user] @ self.embeddings[self.shape[0]:].T
            _need(torch.isfinite(scores).all().item(), "SGL_NONFINITE_SCORE")
            result = scores.detach().cpu().numpy().copy()
        _common._stop(self.stop)
        return result


def fit(method, matrix, *, seed, stop, **params):
    """Fit the registered SGL-ED mechanism, returning score(user) for all items."""
    validate_parameters(method, params)
    _need(type(seed) is int and 0 <= seed < 2**63 and callable(stop), "SGL_SEED_OR_STOP")
    p = deepcopy(params)
    x, estimate = _matrix(matrix, p, stop)
    import torch  # Optional until actual SGL training; metadata stays lightweight.

    seeds = np.random.SeedSequence(seed).spawn(3)
    first_rng, second_rng, sample_rng = (np.random.default_rng(s) for s in seeds)
    updates = 0
    with _common._runtime(torch, p["threads"], seed=seed):
        _common._stop(stop)
        model = _make_model(torch, x, p)
        optimizer = torch.optim.Adam(model.parameters(), lr=p["learning_rate"],
            betas=(p["adam_beta1"], p["adam_beta2"]), eps=p["adam_epsilon"],
            weight_decay=0, amsgrad=False, foreach=False, fused=False)
        model.train()
        for epoch in range(p["epochs"]):
            _common._stop(stop)
            views = (_view_graph(torch, x, first_rng, p["ssl_ratio"], stop),
                     _view_graph(torch, x, second_rng, p["ssl_ratio"], stop))
            for start in range(0, x.nnz, p["batch_size"]):
                _common._stop(stop)
                count = min(p["batch_size"], x.nnz - start)
                batch = _common._triples(torch, x, sample_rng, count, stop)
                optimizer.zero_grad(set_to_none=True)
                loss = _objective(torch, model, batch, views, p, stop)
                _need(torch.isfinite(loss).item(), "SGL_NONFINITE_LOSS")
                loss.backward()
                _need(all(value.grad is not None and torch.isfinite(value.grad).all().item()
                          for value in model.parameters()), "SGL_NONFINITE_GRADIENT")
                _common._stop(stop)
                optimizer.step()
                updates += 1
                _common._stop(stop)
            _need(all(torch.isfinite(value).all().item() for value in model.parameters()), "SGL_NONFINITE_WEIGHTS")
            del views
        del optimizer
        model.eval()
        model.requires_grad_(False)
        result = _Scorer(torch, model, x.shape, p, stop, dict(
            method=method, variant="SGL-ED", rows=x.shape[0], columns=x.shape[1],
            positive_edges=x.nnz, epochs=p["epochs"], updates=updates,
            samples_per_epoch=x.nnz, view_pairs=p["epochs"],
            edges_per_view=int(x.nnz * (1 - p["ssl_ratio"])),
            memory_estimate_bytes=estimate, device="cpu", dtype=p["dtype"],
            recovery_status=RECOVERY_STATUS, checkpoint=False, early_stopping=False,
            contrastive_groups="separate_users_items", contrastive_candidates="all_input_group",
            loss_reduction="sum"))
        _common._stop(stop)
        return result
