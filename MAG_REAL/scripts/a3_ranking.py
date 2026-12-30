"""Full-catalog A3 scoring in a private worker. Input is strictly past history."""

import numpy as np
from scipy import sparse
import ease_disk
from boot import need
import ranking_core
import r01_graph_adapters
import r01_native_adapters


def top(scores, viewed):
    need(np.isfinite(scores).all(), "SCORES")
    z = scores.copy()
    z[viewed] = -np.inf
    count = min(10, len(z) - len(viewed))
    if not count:
        return []
    cutoff = np.partition(z, len(z) - count)[len(z) - count]
    above = np.flatnonzero(z > cutoff)
    ties = np.flatnonzero(z == cutoff)[: count - len(above)]
    ids = np.concatenate([above, ties])
    return ids[np.lexsort((ids, -z[ids]))].tolist()


def item_knn(x, k):
    # Same row-wise cosine as ranking_core. Materialize the transposes once.
    left = x.T.tocsr()
    left = sparse.diags(1 / np.maximum(np.sqrt(left.multiply(left).sum(axis=1).A1), 1)) @ left
    right = left.T.tocsr()
    n = left.shape[0]
    cols = np.empty(n * k, dtype=np.int32)
    weights = np.empty(n * k)
    ptr = [0]
    for i in range(n):
        row = left[i] @ right
        order = np.lexsort((row.indices, -row.data))
        ids = order[row.indices[order] != i][:k]
        end = ptr[-1] + len(ids)
        cols[ptr[-1] : end] = row.indices[ids]
        weights[ptr[-1] : end] = row.data[ids]
        ptr.append(end)
    w = sparse.csr_matrix((weights[: ptr[-1]], cols[: ptr[-1]], ptr), shape=(n, n)).T.tocsr()
    return lambda u: (x[u] @ w).toarray()[0]


def scorer(method, x, params, seed, budget):
    if method == "ItemKNN":
        need(0 < params["k"] <= 100 and x.shape[1] * params["k"] * 64 + 128 * x.nnz <= budget, "KNN_MEMORY")
        return item_knn(x, params["k"])
    if method in r01_graph_adapters.METHODS:
        need(params["max_bytes"] <= budget, "GRAPH_BUDGET")
        return r01_graph_adapters.fit(method, x, seed=seed, stop=lambda: False, **params)
    if method == "Random":
        return r01_native_adapters.fit(method, x, seed=seed, stop=lambda: False, **params)
    return ranking_core.fit(method, x, seed=seed, max_bytes=budget, **params)


def ease(x, seen, reg, budget):
    """Apply exact normalized columns as computed. Never store a full score table."""
    n, m = x.shape
    need(x.has_canonical_format and seen.has_canonical_format and n <= 140000 and m <= 27000, "EASE_INPUT")
    best = np.full((n, 10), -np.inf)
    ids = np.full((n, 10), -1, dtype=np.int32)
    mask = seen.tocsc()
    position = 0

    def collect(cols, w):
        nonlocal position
        need(cols.start == position and np.isfinite(w).all(), "PANEL_ORDER")
        hidden = mask[:, cols].tocsr()
        for start in range(0, n, 512):
            rows = slice(start, min(n, start + 512))
            scores = x[rows] @ w
            need(np.isfinite(scores).all(), "EASE_NONFINITE")
            scores[hidden[rows].nonzero()] = -np.inf
            combined = np.concatenate([best[rows], scores], axis=1)
            # Old IDs precede every new ID. Stable sort preserves canonical ties.
            order = np.argsort(-combined, axis=1, kind="stable")[:, :10]
            best[rows] = np.take_along_axis(combined, order, axis=1)
            old = np.take_along_axis(ids[rows], np.minimum(9, order), axis=1)
            ids[rows] = np.where(order < 10, old, order - 10 + cols.start)
        position = cols.stop

    ease_disk.solve(x, reg, budget, lambda: False, consume=collect)
    need(position == m, "PANEL_INCOMPLETE")
    return [row[np.isfinite(scores)].tolist() for row, scores in zip(ids, best, strict=True)]
