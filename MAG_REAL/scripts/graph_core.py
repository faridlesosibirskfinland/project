"""Binary matrix components. Diagnostic defaults only."""

import numpy as np
from scipy import sparse
from boot import need
from ranking_core import fit


def clustered(x, k, seed, limit=300):
    need(k > 0 and len(x) > 0, "K")
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    norms = (x * x).sum(1)

    def distance(c):
        return np.maximum(0, norms[:, None] + (c * c).sum(1) - 2 * x @ c.T)

    while len(centers) < k:
        d = distance(np.stack(centers)).min(1)
        if d.sum() == 0:
            break
        centers.append(x[rng.choice(len(x), p=d / d.sum())])
    centers = np.stack(centers)
    trace = []
    for _ in range(limit):
        d = distance(centers)
        g = d.argmin(1)
        trace.append(d.min(1).sum())
        centers = np.stack([x[g == j].mean(0) for j in np.unique(g)])
        _, labels = np.unique(g, return_inverse=True)
        if np.array_equal(distance(centers).argmin(1), labels):
            return labels, centers, trace
    raise RuntimeError("LLOYD_NOT_CONVERGED")


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-15)


def keep(w, k):
    np.fill_diagonal(w, 0)
    np.put_along_axis(w, np.argsort(-w, axis=1, kind="stable")[:, k:], 0, axis=1)
    return w


def graph_scores(name, x, seed, steps=2, rank=8, layers=2):
    import torch as T
    from torch import nn

    n, m = x.shape
    rng = np.random.default_rng(seed)
    a, b = np.nonzero(x)
    idx = x.sum(1)[a] < m
    a, b = a[idx], b[idx]
    need(len(a) > 0 and steps > 0 and layers >= 1, "NO_PAIRS")
    graph = sparse.bmat(
        [[None, sparse.csr_matrix(x)], [sparse.csr_matrix(x.T), None]], format="csr"
    )
    d = sparse.diags(1 / np.sqrt(np.maximum(1, graph.sum(1).A1)))
    g = (d @ graph @ d).tocoo()
    adj = T.sparse_coo_tensor(np.stack([g.row, g.col]), g.data, g.shape).coalesce()
    e = nn.Parameter(T.tensor(rng.normal(0, 0.1, (n + m, rank))))
    opt = T.optim.Adam([e], lr=0.01)

    def propagate():
        states = [e]
        for _ in range(layers):
            states.append(T.sparse.mm(adj, states[-1]))
        return T.stack(states).mean(0)

    for _ in range(steps):
        for h in np.array_split(rng.permutation(len(a)), int(np.ceil(len(a) / 512))):
            u = a[h]
            i = n + b[h]
            j = rng.integers(m, size=len(h))
            bad = x[u, j] > 0
            while bad.any():
                j[bad] = rng.integers(m, size=bad.sum())
                bad = x[u, j] > 0
            j += n
            opt.zero_grad()
            z = propagate()
            loss = nn.functional.softplus((z[u] * (z[j] - z[i])).sum(1)).mean()
            reg = sum(e[t].square().sum() for t in (u, i, j)) / len(h)
            (loss + 1e-4 * reg).backward()
            opt.step()
    with T.no_grad():
        z = propagate()
        return (z[:n] @ z[n:].T).numpy()


def score(name, x, *, seed=42, k=12, features=None, last=None):
    need(x.ndim == 2 and np.isin(x, [0, 1]).all() and x.any() and k > 0, "BINARY")
    n, m = x.shape
    need(max(n, m) ** 2 * 8 * 8 < 512 * 2**20, "DENSE_COMPONENT_LIMIT")
    if name == "LightGCN":
        return graph_scores(name, x, seed)
    if name == "Random":
        return np.random.default_rng(seed).random(x.shape)
    if name == "RecentPop":
        need(
            last.shape == x.shape
            and np.isfinite(last[x > 0]).all()
            and np.ptp(last[x > 0]) > 0,
            "HISTORY",
        )
        return np.tile((x * (last >= np.quantile(last[x > 0], 0.8))).sum(0), (n, 1))
    if name == "GenreCos":
        return norm(x @ features) @ norm(features).T
    if name in ("KMeans-Pop", "KMeans-UserKNN"):
        labels, centers, trace = clustered(x, 5, seed)
        need((np.diff(trace) <= 1.0e-8).all(), "OBJECTIVE")
        w = (labels[:, None] == labels).astype(float)
        np.fill_diagonal(w, 0)
        if name == "KMeans-UserKNN":
            w = keep(w * (norm(x) @ norm(x).T), k)
        return w @ x
    item = np.maximum(1, x.sum(0))
    user = np.maximum(1, x.sum(1))
    if name in ("P3α", "RP3β"):
        w = (x.T / item[:, None]) ** 0.8 @ (x / user[:, None]) ** 0.8
        np.fill_diagonal(w, 0)
        if name == "RP3β":
            w /= item**0.45
        return x @ w
    if name == "AsymKNN":
        w = (x.T @ x) / (item[:, None] ** 0.3 * item[None, :] ** 0.7)
        return x @ keep(w, k)
    if name == "ItemKNN-BM25":
        tf = x.T
        length = tf.sum(1, keepdims=True)
        z = norm(
            tf
            * 2.2
            / (tf + 1.2 * (0.25 + 0.75 * length / length.mean()))
            * np.log((m + 1) / (user + 0.5))
        )
        return x @ keep(z @ z.T, k)
    model = fit(name, x, seed=seed, k=k, steps=2)
    return np.stack([model(u) for u in range(n)])
