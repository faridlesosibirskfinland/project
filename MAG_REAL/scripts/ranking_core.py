"""R01 binary implicit feedback. Rows and columns must use canonical ID order."""

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.special import expit
from boot import need


def prepare(events, cut):
    # events: timestamp, stable user ID, stable item ID, positive
    history = set()
    positive = set()
    for t, u, i, p in events:
        if t >= cut:
            continue
        history.add((u, i))
        if p:
            positive.add((u, i))
    users = sorted({u for u, i in positive})
    items = sorted({i for u, i in history})
    need(users and items, "EMPTY_TRAIN")
    a = {u: j for j, u in enumerate(users)}
    b = {i: j for j, i in enumerate(items)}

    def matrix(rows):
        r, c = zip(*((a[u], b[i]) for u, i in rows if u in a))
        return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(a), len(b)))

    return users, items, matrix(positive), matrix(history)


def top(scores, seen, k):
    need(k > 0 and scores.ndim == 1 and np.isfinite(scores).all(), "SCORES")
    allow = np.ones(len(scores), bool)
    allow[seen] = False
    ids = np.flatnonzero(allow)
    return ids[np.argsort(-scores[ids], kind="stable")[:k]]


def neighbors(x, k):
    need(k >= 1, "K")
    x = sparse.diags(1 / np.maximum(np.sqrt(x.multiply(x).sum(axis=1).A1), 1)) @ x
    r = []
    c = []
    z = []
    for i in range(x.shape[0]):
        v = (x[i] @ x.T).tocsr()
        j = np.lexsort((v.indices, -v.data))
        j = j[v.indices[j] != i][:k]
        r.extend([i] * len(j))
        c.extend(v.indices[j])
        z.extend(v.data[j])
    return sparse.csr_matrix((z, (r, c)), shape=(x.shape[0], x.shape[0]))


def least_squares(x, factors, alpha, reg):
    need(reg > 0 and alpha >= 0, "CONFIDENCE")
    g = factors.T @ factors + np.eye(factors.shape[1]) * reg
    out = np.empty((x.shape[0], factors.shape[1]))
    for u in range(len(out)):
        f = factors[x.indices[x.indptr[u] : x.indptr[u + 1]]]
        out[u] = solve(g + alpha * (f.T @ f), (1 + alpha) * f.sum(0), assume_a="pos")
    return out


def bpr_step(u, i, j, lr, reg):
    d = i - j
    factor = expit(-u @ d)
    return (
        u + lr * (factor * d - reg * u),
        i + lr * (factor * u - reg * i),
        j + lr * (-factor * u - reg * j),
    )


def fit(
    name,
    x,
    *,
    seed=17,
    k=10,
    rank=8,
    alpha=10.0,
    reg=0.1,
    steps=2,
    lr=0.01,
    max_bytes=512 * 2**20,
    stop=lambda: False,
):
    x = sparse.csr_matrix(x, dtype=float, copy=True)
    x.sort_indices()
    need(
        x.has_canonical_format
        and x.nnz
        and (x.data == 1).all()
        and reg > 0
        and steps > 0
        and rank > 0,
        "BINARY",
    )
    n, m = x.shape
    rng = np.random.default_rng(seed)
    if name == "MostPopular":
        pop = x.sum(axis=0).A1
        return lambda u: pop.copy()
    if name == "ItemKNN":
        w = neighbors(x.T.tocsr(), k)
        return lambda u: (x[u] @ w.T).toarray()[0]
    if name == "UserKNN":
        w = neighbors(x, k)
        return lambda u: (w[u] @ x).toarray()[0]
    if name == "EASE":
        if 40*m*m > max_bytes:
            from ease_disk import fit as blocked_ease
            return blocked_ease(x, reg, max_bytes, stop)
        g = (x.T @ x).toarray()
        g.flat[:: m + 1] += reg
        w = solve(g, np.eye(m), assume_a="pos")
        w /= -np.diag(w).copy()
        np.fill_diagonal(w, 0)
        # CSR matmul flattens in C order; avoid copying all weights per request.
        w = np.ascontiguousarray(w)
        return lambda u: (x[u] @ w)[0]
    if name == "PureSVD":
        from scipy.sparse.linalg import svds

        need(rank < min(n, m), "RANK")
        v = svds(
            x, k=rank, return_singular_vectors="vh", v0=rng.standard_normal(min(n, m))
        )[2]
        return lambda u: ((x[u] @ v.T) @ v)[0]
    items = rng.normal(0, 0.1, (m, rank))
    if name == "iALS":
        xt = x.T.tocsr()
        for _ in range(steps):
            if stop():
                raise InterruptedError()
            users = least_squares(x, items, alpha, reg)
            items = least_squares(xt, users, alpha, reg)
    elif name == "BPR-MF":
        users = rng.normal(0, 0.1, (n, rank))
        a, b = x.nonzero()
        seen = [set(x[u].indices) for u in range(n)]
        valid = np.flatnonzero(np.diff(x.indptr)[a] < m)
        need(len(valid) > 0 and lr > 0, "NO_PAIRS")
        for _ in range(steps):
            for h in rng.permutation(valid):
                if stop():
                    raise InterruptedError()
                u, i = a[h], b[h]
                j = rng.integers(m)
                while j in seen[u]:
                    j = rng.integers(m)
                users[u], items[i], items[j] = bpr_step(
                    users[u], items[i], items[j], lr, reg
                )
    else:
        raise ValueError(name)
    return lambda u: items @ users[u]
