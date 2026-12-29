"""Explicit Random and SLIM catalog adapters; no scientific defaults or admission.

SLIM uses the coordinate updates and KKT criterion already checked in
factor_checks.slim. Its Gram matrix is formed from CSR training data, without
materializing a dense users-by-items matrix or truncating the source. Allocation
estimates are a preflight guard, not an operating-system RSS guarantee. Interrupted
training is retrained deterministically; the caller checkpoints completed rankings.
"""

import math
import numpy as np
from scipy import sparse
from boot import need


METHODS = frozenset(("Random", "SLIM"))
PARAMETERS = {
    "Random": frozenset(),
    "SLIM": frozenset(("l1", "l2", "tolerance", "max_iter", "max_bytes")),
}


def validate_parameters(method, params):
    """Grid parameters exclude seed; every actual seed is supplied separately."""
    need(method in METHODS and type(params) is dict, "R01_NATIVE_METHOD")
    need(set(params) == PARAMETERS[method], "R01_EXPLICIT_NATIVE_PARAMETERS")
    if method == "SLIM":
        need(all(type(params[k]) in (int, float) and math.isfinite(params[k])
                 for k in ("l1", "l2", "tolerance"))
             and params["l1"] >= 0 and params["l2"] > 0 and params["tolerance"] > 0
             and all(type(params[k]) is int and params[k] >= 1
                     for k in ("max_iter", "max_bytes")), "R01_NATIVE_PARAMETERS")


def _check_stop(stop):
    if stop():
        raise InterruptedError()


def _sparse_slim(x, params, stop, csr_bytes):
    """Same cyclic updates and global KKT stop on the exact active support.

    For binary X, G=X'X is nonnegative. At any coordinate with G[j,t]
    <= l1 the initial gradient is nonnegative. All off-diagonal contributions
    are nonnegative for W>=0. That weight stays zero throughout every sweep.
    Keep only candidates with G[j,t]>l1 and j!=t, without a top-N cutoff.
    """
    n, m = map(int, x.shape)
    cap = params["max_bytes"]
    fixed = 4 * csr_bytes + 128 * (m + n + 1)
    need(fixed < cap, "SLIM_MEMORY")
    width = max(1, min(256, (cap - fixed) // (128 * m)))
    reserve = fixed + 48 * width * m
    need(reserve < cap, "SLIM_MEMORY")
    transpose = x.T.tocsr()
    def chunks():
        for start in range(0, m, width):
            _check_stop(stop)
            part = transpose[start:start+width] @ x
            part.sort_indices()
            yield part
    # Size the complete Gram structure before retaining it.
    entries = 0
    for part in chunks():
        entries += part.nnz
        need(reserve + entries * 96 <= cap, "SLIM_MEMORY")
    gram = sparse.vstack(list(chunks()), format="csr")
    diagonal = gram.diagonal() + params["l2"]
    support = gram.copy()
    support.setdiag(0)
    support.data[support.data <= params["l1"]] = 0
    support.eliminate_zeros()
    support.sort_indices()
    gradient = params["l1"] - support.data
    weights = support.data
    weights.fill(0.)
    for _ in range(params["max_iter"]):
        for j in range(m):
            _check_stop(stop)
            lo, hi = support.indptr[j:j+2]
            if lo == hi:
                continue
            targets = support.indices[lo:hi]
            new = np.maximum(0., weights[lo:hi] - gradient[lo:hi] / diagonal[j])
            delta = new - weights[lo:hi]
            weights[lo:hi] = new
            gradient[lo:hi] += diagonal[j] * delta
            if not np.any(delta):
                continue
            for index in range(gram.indptr[j], gram.indptr[j+1]):
                k = gram.indices[index]
                if k == j:
                    continue
                a,b = support.indptr[k:k+2]
                _, left, right = np.intersect1d(support.indices[a:b], targets,
                                                assume_unique=True, return_indices=True)
                gradient[a + left] += gram.data[index] * delta[right]
        residual = np.where(weights > 0, gradient, np.minimum(gradient, 0))
        error = float(np.max(np.abs(residual), initial=0.))
        need(math.isfinite(error) and np.isfinite(weights).all(), "SLIM_NONFINITE")
        if error <= params["tolerance"]:
            support.eliminate_zeros()
            return support
    raise RuntimeError("SLIM_KKT")


def _slim_weights(x, params, stop):
    m = int(x.shape[1])
    csr_bytes = x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
    # Six dense m*m buffers plus sparse work/input storage and row temporaries.
    # The bound deliberately includes conversion to C layout before prediction.
    estimate = 6 * 8 * m * m + 3 * csr_bytes + 8 * m * 8
    if estimate > params["max_bytes"]:
        return _sparse_slim(x, params, stop, csr_bytes)
    _check_stop(stop)
    gram = (x.T @ x).toarray()
    h = gram.copy()
    h.flat[::m + 1] += params["l2"]
    w = np.zeros_like(h)
    grad = params["l1"] - gram
    del gram
    for _ in range(params["max_iter"]):
        _check_stop(stop)
        for j in range(m):
            _check_stop(stop)
            new = np.maximum(0, w[j] - grad[j] / h[j, j])
            new[j] = 0
            grad += h[:, j, None] * (new - w[j])
            w[j] = new
        residual = np.where(w > 0, grad, np.minimum(grad, 0))
        np.fill_diagonal(residual, 0)
        error = float(np.max(np.abs(residual)))
        del residual
        need(math.isfinite(error) and np.isfinite(w).all(), "SLIM_NONFINITE")
        if error <= params["tolerance"]:
            _check_stop(stop)
            return np.ascontiguousarray(w)
    raise RuntimeError("SLIM_KKT")


def fit(method, matrix, *, seed, stop, **params):
    """Return score(user_index) for the complete, canonical training catalog.

    Random reproduces a seeded PCG64 uniform matrix row without allocating the
    complete matrix. Advancing by user_index*items makes resumed and reordered
    calls identical to one canonical row-major draw. SLIM is deterministic;
    its supplied seed is retained in the caller's experiment identity.
    """
    validate_parameters(method, params)
    need(type(seed) is int and seed >= 0 and callable(stop), "R01_NATIVE_SEED_STOP")
    _check_stop(stop)
    x = sparse.csr_matrix(matrix, dtype=float, copy=True)
    x.sort_indices()
    need(x.ndim == 2 and min(x.shape) > 0 and x.nnz and x.has_canonical_format
         and np.isfinite(x.data).all() and (x.data == 1).all(), "R01_NATIVE_BINARY")
    n, m = map(int, x.shape)

    def check_user(user):
        need(type(user) is int and 0 <= user < n, "R01_NATIVE_USER")
        _check_stop(stop)

    if method == "Random":
        def score(user):
            check_user(user)
            generator = np.random.PCG64(seed)
            generator.advance(user * m)
            return np.random.Generator(generator).random(m)
        return score
    w = _slim_weights(x, params, stop)

    def score(user):
        check_user(user)
        row = x[user] @ w
        return row.toarray()[0] if sparse.issparse(row) else row[0]
    return score
