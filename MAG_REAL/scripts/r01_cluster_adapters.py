"""Full-CSR KMeans-Pop and KMeans-UserKNN, without scientific defaults.

This is the converged KMeans++/Lloyd variant in graph_core.clustered, rather
than the historical six-update/linspace-seed probe in checked/scripts/core.py.
Its selection in a scientific release still requires explicit registration.
Every fit uses all supplied users and items. No dense users-by-items or
users-by-users array is formed. Centers and cluster sums stay sparse; a single
distance column, similarity column, or complete catalog score can be dense.

``tolerance`` is an absolute allowance for floating-point increases in SSE,
matching graph_core's objective control. It never allows an unconverged result:
Lloyd assignments must reach a fixed point within the explicit ``steps`` bound.
For ``n_init`` restarts one seeded Generator supplies successive KMeans++ draws;
the first restart reproduces the component's initialization. The smallest final
SSE wins, with the first restart retained on an exact tie. Empty clusters are
removed in center-index order, as in graph_core. Center ties use that order;
neighbor ties use the original, caller-bound user row index.

Memory estimates guard allocations in advance; they are not an OS RSS limit.
Stop is cooperative between sparse operations. Interrupted fitting is retrained
deterministically; callers can retain already completed prediction checkpoints.
"""

import math

import numpy as np
from scipy import sparse

from boot import need


METHODS = frozenset(("KMeans-Pop", "KMeans-UserKNN"))
DEPENDENCIES = ("numpy", "scipy")
SOURCE_FILES = ("r01_cluster_adapters.py",)
RECOVERY_STATUS = "DETERMINISTIC_FULL_FIT_RESTART"
_COMMON = frozenset(("clusters", "n_init", "steps", "tolerance", "max_bytes"))
PARAMETERS = {"KMeans-Pop": _COMMON, "KMeans-UserKNN": _COMMON | {"k"}}


def validate_parameters(method, params):
    """Require every fit parameter explicitly; seed is a separate argument."""
    need(method in METHODS and type(params) is dict, "R01_CLUSTER_METHOD")
    need(set(params) == PARAMETERS[method], "R01_EXPLICIT_CLUSTER_PARAMETERS")
    integers = PARAMETERS[method] - {"tolerance"}
    need(all(type(params[key]) is int and params[key] >= 1 for key in integers)
         and type(params["tolerance"]) in (int, float)
         and math.isfinite(params["tolerance"]) and params["tolerance"] >= 0,
         "R01_CLUSTER_PARAMETERS")


def _check_stop(stop):
    if stop():
        raise InterruptedError()


def _input(matrix, params, seed, stop):
    need(type(seed) is int and seed >= 0 and callable(stop), "R01_CLUSTER_SEED_STOP")
    _check_stop(stop)
    need(sparse.issparse(matrix) and matrix.format == "csr"
         and len(matrix.shape) == 2 and min(matrix.shape) > 0 and matrix.nnz > 0,
         "R01_CLUSTER_CSR")
    n, m = map(int, matrix.shape)
    nnz = int(matrix.nnz)
    # Each cluster sum/mean contains at most nnz(X) nonzeros: the row groups
    # partition X. Budget input/copies, sparse multiplication work, both best
    # and current centers, normalized X, group membership, and vector work.
    # Indices are conservatively charged at 64 bits, even for int32 CSR input.
    original = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    csr = 8 * (2 * nnz + n + 1)
    groups = min(n, params["clusters"])
    membership = 8 * (2 * n + groups + 1)
    estimate = (original + 12 * csr + 5 * membership
                + 8 * (32 * n + 16 * m + 8 * groups) + 128 * params["steps"])
    need(estimate <= params["max_bytes"], "R01_CLUSTER_MEMORY")
    need(matrix.dtype.kind in "biuf" and np.isfinite(matrix.data).all()
         and (matrix.data == 1).all(), "R01_CLUSTER_BINARY")
    x = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    x.sort_indices()
    need(x.has_canonical_format and np.isfinite(x.data).all()
         and (x.data == 1).all(), "R01_CLUSTER_BINARY")
    _check_stop(stop)
    return x


def _distance(x, norms, center, stop):
    _check_stop(stop)
    # Only n-by-1 is materialized. Sparse multiplication never makes n-by-k.
    distance = (x @ center.T).toarray().ravel()
    distance *= -2
    distance += norms + float(center.data @ center.data)
    np.maximum(distance, 0, out=distance)
    need(np.isfinite(distance).all(), "R01_CLUSTER_NONFINITE")
    _check_stop(stop)
    return distance


def _initial_centers(x, norms, clusters, rng, stop):
    count = min(clusters, x.shape[0])
    selected = np.empty(count, dtype=np.int64)
    selected[0] = rng.integers(x.shape[0])
    used = 1
    nearest = _distance(x, norms, x.getrow(int(selected[0])), stop)
    while used < count:
        _check_stop(stop)
        total = float(nearest.sum())
        need(math.isfinite(total), "R01_CLUSTER_NONFINITE")
        if total == 0:
            break  # Fewer distinct input vectors than requested clusters.
        selected[used] = rng.choice(x.shape[0], p=nearest / total)
        np.minimum(nearest, _distance(x, norms, x.getrow(int(selected[used])), stop),
                   out=nearest)
        used += 1
    _check_stop(stop)
    return x[selected[:used]].copy()


def _assign(x, norms, centers, stop):
    labels = np.zeros(x.shape[0], dtype=np.int64)
    nearest = np.full(x.shape[0], np.inf)
    for group in range(centers.shape[0]):
        distance = _distance(x, norms, centers.getrow(group), stop)
        better = distance < nearest
        labels[better] = group
        nearest[better] = distance[better]
    return labels, nearest


def _group_sums(x, labels, stop):
    _check_stop(stop)
    unique, compact = np.unique(labels, return_inverse=True)
    counts = np.bincount(compact, minlength=len(unique))
    order = np.argsort(compact, kind="stable")
    indptr = np.empty(len(counts) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    membership = sparse.csr_matrix(
        (np.ones(len(labels)), order, indptr), shape=(len(counts), x.shape[0]))
    sums = (membership @ x).tocsr()
    sums.sort_indices()
    _check_stop(stop)
    return compact, counts, sums


def _one_run(x, norms, params, rng, stop):
    centers = _initial_centers(x, norms, params["clusters"], rng, stop)
    labels, nearest = _assign(x, norms, centers, stop)
    trace = []
    for _ in range(params["steps"]):
        _check_stop(stop)
        objective = float(nearest.sum())
        need(math.isfinite(objective), "R01_CLUSTER_NONFINITE")
        trace.append(objective)
        compact, counts, centers = _group_sums(x, labels, stop)
        for group, count in enumerate(counts):
            _check_stop(stop)
            centers.data[centers.indptr[group]:centers.indptr[group + 1]] /= count
        updated, nearest = _assign(x, norms, centers, stop)
        final = float(nearest.sum())
        need(math.isfinite(final) and final <= objective + params["tolerance"],
             "R01_CLUSTER_OBJECTIVE")
        if np.array_equal(updated, compact):
            _check_stop(stop)
            return compact, centers, trace, final
        labels = updated
    raise RuntimeError("LLOYD_NOT_CONVERGED")


def _clustering(x, params, seed, stop):
    norms = np.diff(x.indptr).astype(np.float64)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(params["n_init"]):
        _check_stop(stop)
        candidate = _one_run(x, norms, params, rng, stop)
        if best is None or candidate[3] < best[3]:
            best = candidate
    _check_stop(stop)
    return best[:3]


def clustering(matrix, *, seed, stop, clusters, n_init, steps, tolerance, max_bytes):
    """Return (labels, CSR_centers, SSE_trace) for independent controls.

    Trace entries are the assignment SSE before each mean update, just as in
    graph_core.clustered. Returned labels are fixed-point assignments to the
    returned means. Restart selection uses the final, post-update SSE.
    """
    params = dict(clusters=clusters, n_init=n_init, steps=steps,
                  tolerance=tolerance, max_bytes=max_bytes)
    validate_parameters("KMeans-Pop", params)
    x = _input(matrix, params, seed, stop)
    return _clustering(x, params, seed, stop)


def fit(method, matrix, *, seed, stop, **params):
    """Return complete score(user_index), with self excluded from both methods.

    Pop sums the other binary user rows in the selected cluster. UserKNN sums
    those rows weighted by cosine, keeping at most k positive-weight neighbors
    from that cluster. Dropping zero-weight neighbors has the same scores as
    graph_core.keep's zero padding. The caller excludes already seen items.
    """
    validate_parameters(method, params)
    x = _input(matrix, params, seed, stop)
    labels, centers, trace = _clustering(x, params, seed, stop)
    del centers, trace
    n, m = map(int, x.shape)

    def check_user(user):
        need(type(user) is int and 0 <= user < n, "R01_CLUSTER_USER")
        _check_stop(stop)

    if method == "KMeans-Pop":
        _, _, totals = _group_sums(x, labels, stop)

        def score(user):
            check_user(user)
            result = totals.getrow(int(labels[user])).toarray().ravel()
            result[x.indices[x.indptr[user]:x.indptr[user + 1]]] -= 1
            _check_stop(stop)
            return result

        return score

    normalized = x.copy()
    for user in range(n):
        _check_stop(stop)
        start, end = normalized.indptr[user:user + 2]
        if end > start:
            normalized.data[start:end] /= math.sqrt(end - start)
    _check_stop(stop)

    def score(user):
        check_user(user)
        similarities = (normalized @ normalized.getrow(user).T).toarray().ravel()
        similarities[labels != labels[user]] = 0
        similarities[user] = 0
        # stable argsort makes the original row index the tie-breaker, like
        # graph_core.keep. Self and cross-cluster rows cannot contribute.
        order = np.argsort(-similarities, kind="stable")[:params["k"]]
        selected = np.sort(order[similarities[order] > 0])
        _check_stop(stop)
        if not len(selected):
            result = np.zeros(m, dtype=np.float64)
            _check_stop(stop)
            return result
        row = sparse.csr_matrix((similarities[selected], selected,
                                 np.array([0, len(selected)])), shape=(1, n))
        result = (row @ x).toarray().ravel()
        need(np.isfinite(result).all(), "R01_CLUSTER_NONFINITE")
        _check_stop(stop)
        return result

    return score
