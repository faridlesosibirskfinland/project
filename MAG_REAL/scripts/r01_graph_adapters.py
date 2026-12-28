"""Full-catalog CSR implementations of the four registered graph components.

These are the variants in graph_core.py, not replacements by library defaults.
P3alpha/RP3beta keep every nonzero item link, clear the diagonal and score X@W.
AsymKNN/BM25 keep the k largest entries of each SOURCE item row, breaking ties
by ascending canonical item index, and also score X@W (never X@W.T).

BM25 uses log((items+1)/(user_degree+0.5)) and cosine-normalized item rows.
For binary input its positive TF/length row factor cancels mathematically in
cosine normalization: k1 and b are explicit but cannot change exact scores.
This differs from implicit.BM25Recommender's weighting and unnormalized dot
product. These registered variants still require scientific qualification.

All scientific and allocation parameters are mandatory. block_items controls
only sparse multiplication batches; no input or catalog is sampled/truncated.
max_bytes is a conservative live-array preflight budget, not an OS RSS limit.
The model stores CSR item blocks and creates only one dense item score vector.
Cooperative cancellation occurs between rows/blocks, not inside a SciPy call.
"""

import math
import numpy as np
from scipy import sparse
from boot import need


METHODS = frozenset(("P3α", "RP3β", "AsymKNN", "ItemKNN-BM25"))
PARAMETERS = {
    "P3α": frozenset(("alpha", "block_items", "max_bytes")),
    "RP3β": frozenset(("alpha", "beta", "block_items", "max_bytes")),
    "AsymKNN": frozenset(("alpha", "k", "block_items", "max_bytes")),
    "ItemKNN-BM25": frozenset(("k1", "b", "k", "block_items", "max_bytes")),
}
SOURCE_FILES = ("r01_graph_adapters.py", "boot.py")
DEPENDENCIES = ("numpy", "scipy")


def validate_parameters(method, params):
    """The seed belongs to the enclosing experiment, never to the grid dict."""
    need(type(method) is str and method in METHODS and type(params) is dict, "R01_GRAPH_METHOD")
    need(set(params) == PARAMETERS[method], "R01_EXPLICIT_GRAPH_PARAMETERS")
    integers = {"block_items", "max_bytes"} | ({"k"} if "k" in params else set())
    need(all(type(params[key]) is int and params[key] >= 1 for key in integers),
         "R01_GRAPH_PARAMETERS")
    numbers = set(params) - integers
    try:
        finite = all(type(params[key]) in (int, float) and math.isfinite(params[key])
                     for key in numbers)
    except OverflowError:
        finite = False
    need(finite, "R01_GRAPH_PARAMETERS")
    if method in ("P3α", "RP3β"):
        # alpha=0 would make the legacy dense 0**0 transition ambiguous.
        need(params["alpha"] > 0, "R01_GRAPH_PARAMETERS")
        if method == "RP3β":
            need(params["beta"] >= 0, "R01_GRAPH_PARAMETERS")
    elif method == "AsymKNN":
        need(0 <= params["alpha"] <= 1, "R01_GRAPH_PARAMETERS")
    else:
        need(params["k1"] > 0 and 0 <= params["b"] <= 1, "R01_GRAPH_PARAMETERS")


def _check_stop(stop):
    if stop():
        raise InterruptedError()


def _csr_bytes(value):
    return int(value.data.nbytes + value.indices.nbytes + value.indptr.nbytes)


def _csr_bound(rows, entries):
    """Float64 values and int64 indices/pointers, even for int32 SciPy builds."""
    return 16 * int(entries) + 8 * (int(rows) + 1)


def _memory(estimate, maximum):
    need(estimate <= maximum, "R01_GRAPH_MEMORY")


def _scale_rows(value, factors, stop):
    _check_stop(stop)
    value.data *= np.repeat(factors, np.diff(value.indptr))
    _check_stop(stop)


def _operators(method, x, item_degree, user_degree, params, stop):
    """Return item-user and user-item factors; no dense interaction table."""
    left = x.T.tocsr(copy=True)
    _check_stop(stop)
    if method in ("P3α", "RP3β"):
        right = x.copy()
        _scale_rows(left, np.maximum(item_degree, 1.0) ** (-params["alpha"]), stop)
        _scale_rows(right, np.maximum(user_degree, 1.0) ** (-params["alpha"]), stop)
        return left, right
    if method == "AsymKNN":
        return left, x

    idf = np.log((x.shape[1] + 1.0) / (user_degree + 0.5))
    mean_length = float(item_degree.mean())
    # This stable form equals (k1+1)/(1+k1*length_norm) on binary entries.
    fraction = params["k1"] / (params["k1"] + 1.0)
    residual = 1.0 / (params["k1"] + 1.0)
    for item in range(x.shape[1]):
        _check_stop(stop)
        begin, end = left.indptr[item:item + 2]
        if begin == end:
            continue
        values = left.data[begin:end]
        length_norm = (1.0 - params["b"]) + params["b"] * item_degree[item] / mean_length
        values *= idf[left.indices[begin:end]] / (residual + fraction * length_norm)
        magnitude = float(np.linalg.norm(values))
        need(math.isfinite(magnitude) and magnitude > 0, "R01_GRAPH_NONFINITE")
        values /= magnitude
    _check_stop(stop)
    return left, left.T.tocsr(copy=True)


def _finish_block(method, block, first, item_degree, params, stop):
    """Preserve the registered SOURCE row orientation and canonical tie order."""
    block.sum_duplicates()
    block.sort_indices()
    for row in range(block.shape[0]):
        _check_stop(stop)
        begin, end = block.indptr[row:row + 2]
        columns = block.indices[begin:end]
        values = block.data[begin:end]
        source = first + row
        if method == "AsymKNN":
            values /= (max(item_degree[source], 1.0) ** params["alpha"]
                       * np.maximum(item_degree[columns], 1.0) ** (1.0 - params["alpha"]))
        elif method == "RP3β":
            values *= np.maximum(item_degree[columns], 1.0) ** (-params["beta"])
        values[columns == source] = 0
        need(np.isfinite(values).all() and (values >= 0).all(), "R01_GRAPH_NONFINITE")
        if "k" in params and len(values) > params["k"]:
            order = np.lexsort((columns, -values))
            values[order[params["k"]:]] = 0
    block.eliminate_zeros()
    return block


def fit(method, matrix, *, seed, stop, **params):
    """Return score(canonical_user_index), with one finite value for every item.

    Input must be a binary CSR matrix. Empty users and cold catalog columns are
    preserved. Duplicate coordinates, explicit stored zeroes, nonbinary values,
    empty catalogs and an entirely empty training graph are rejected. Unsorted
    input indices are accepted and sorted on a private copy. Deterministic
    methods retain the explicit seed in their caller's experiment identity.
    """
    validate_parameters(method, params)
    need(type(seed) is int and seed >= 0 and callable(stop), "R01_GRAPH_SEED_STOP")
    _check_stop(stop)
    need(sparse.issparse(matrix) and matrix.format == "csr" and matrix.ndim == 2
         and min(matrix.shape) > 0 and matrix.nnz > 0
         and matrix.dtype.kind in "biuf", "R01_GRAPH_BINARY_CSR")
    n, m = map(int, matrix.shape)
    span = min(params["block_items"], m)
    # Covers source, private CSR, both operators, conversion/scaling scratch,
    # degree vectors, row scoring and at most one block's Python metadata.
    base = (_csr_bytes(matrix) + 6 * _csr_bound(n + m, matrix.nnz)
            + 8 * 12 * (n + m) + 4096)
    # Sparse matmul can densify a block. Allow its result, sorting/filtering
    # copies and multiplication/row scratch before making that call.
    workspace = 4 * _csr_bound(span, span * m) + 8 * 8 * m
    _memory(base + workspace, params["max_bytes"])
    # Validate in the supplied precision: an extended-precision nonbinary
    # value must not become an accepted 1 merely through float64 rounding.
    need(np.isfinite(matrix.data).all() and (matrix.data == 1).all(), "R01_GRAPH_BINARY_CSR")
    x = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    try:
        x.check_format(full_check=True)
    except (ValueError, TypeError) as exc:
        raise RuntimeError("R01_GRAPH_BINARY_CSR") from exc
    x.sort_indices()
    need(x.has_canonical_format and np.isfinite(x.data).all() and (x.data == 1).all(),
         "R01_GRAPH_BINARY_CSR")
    _check_stop(stop)
    item_degree = np.asarray(x.sum(axis=0)).ravel()
    user_degree = np.asarray(x.sum(axis=1)).ravel()
    left, right = _operators(method, x, item_degree, user_degree, params, stop)
    blocks, retained = [], 0
    for first in range(0, m, span):
        _check_stop(stop)
        _memory(base + retained + workspace, params["max_bytes"])
        last = min(first + span, m)
        block = left[first:last] @ right
        _check_stop(stop)
        block = _finish_block(method, block.tocsr(), first, item_degree, params, stop)
        # Metadata allowance is explicit bookkeeping, not a scientific cutoff.
        retained += _csr_bytes(block) + 1024
        _memory(base + retained + workspace, params["max_bytes"])
        blocks.append(block)
    blocks = tuple(blocks)
    _check_stop(stop)

    def score(user):
        need(type(user) is int and 0 <= user < n, "R01_GRAPH_USER")
        _check_stop(stop)
        values = np.zeros(m, dtype=np.float64)
        begin, end = x.indptr[user:user + 2]
        # Iterate only this user's positive history. No dense users x items
        # predictions or repeated scans of all item blocks are needed.
        for item in x.indices[begin:end]:
            _check_stop(stop)
            group, row = divmod(int(item), span)
            weight = blocks[group]
            start, finish = weight.indptr[row:row + 2]
            values[weight.indices[start:finish]] += weight.data[start:finish]
        need(np.isfinite(values).all(), "R01_GRAPH_NONFINITE")
        _check_stop(stop)
        return values

    return score
