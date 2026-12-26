"""Small independent fitting components. No evaluation labels allowed."""

import numpy as np
from scipy.stats import wishart
from boot import need


def slim(x, l1=0.1, l2=0.1, tolerance=1e-6, limit=5000, stop=lambda: False):
    """Cyclic coordinate descent over predictors, all target columns in parallel."""
    need(
        x.ndim == 2 and np.isfinite(x).all() and l1 >= 0 and l2 > 0 and tolerance > 0,
        "DOMAIN",
    )
    need(x.shape[1] ** 2 * 40 < 512 * 2**20, "DENSE_GRAM")
    gram = x.T @ x
    h = gram + np.eye(len(gram)) * l2
    w = np.zeros_like(h)
    grad = l1 - gram
    for epoch in range(limit):
        if stop():
            raise InterruptedError()
        for j in range(len(h)):
            new = np.maximum(0, w[j] - grad[j] / h[j, j])
            new[j] = 0
            grad += h[:, j, None] * (new - w[j])
            w[j] = new
        residual = np.where(w > 0, grad, np.minimum(grad, 0))
        np.fill_diagonal(residual, 0)
        if np.max(abs(residual)) <= tolerance:
            return w, epoch + 1
    raise RuntimeError("SLIM_KKT")


def nmf(r, mask, rank, steps, seed):
    """Masked nonnegative squared error. Never impute unobserved values as labels."""
    y = np.where(mask, r, 0.0)
    need(
        mask.dtype == bool and np.isfinite(y).all() and y.min() >= 0 and steps > 0,
        "RATING",
    )
    rng = np.random.default_rng(seed)
    u = rng.random((len(r), rank))
    v = rng.random((rank, r.shape[1]))
    trace = []
    for _ in range(steps):
        u *= y @ v.T / np.maximum((mask * (u @ v)) @ v.T, 1.0e-15)
        v *= (u.T @ y) / np.maximum(u.T @ (mask * (u @ v)), 1.0e-15)
        trace.append(np.sum((y - mask * (u @ v)) ** 2))
    return u, v, np.asarray(trace)


def co_cluster(r, mask, k=4, limit=100, seed=19):
    """Weighted additive user and item means plus alternating block residual means."""
    y = np.where(mask, r, 0.0)
    need(mask.any() and np.isfinite(y).all(), "NO_TRAIN")
    rng = np.random.default_rng(seed)
    a = rng.integers(k, size=len(y))
    b = rng.integers(k, size=y.shape[1])

    def mean(z, n):
        return np.divide(z, n, out=np.full_like(z, y.sum() / mask.sum()), where=n > 0)

    offset = (
        mean(y.sum(1), mask.sum(1))[:, None]
        + mean(y.sum(0), mask.sum(0))
        - y.sum() / mask.sum()
    )
    z = y - offset
    trace = []
    for _ in range(limit):
        A = np.eye(k)[a]
        B = np.eye(k)[b]
        block = (A.T @ (mask * z) @ B) / np.maximum(1, A.T @ mask @ B)
        err = (z - block[a[:, None], b]) ** 2 * mask
        trace.append(err.sum())
        aa = np.stack([np.sum(mask * (z - v[b]) ** 2, axis=1) for v in block]).argmin(0)
        bb = np.stack(
            [np.sum(mask * (z - v[aa, None]) ** 2, axis=0) for v in block.T]
        ).argmin(0)
        if np.array_equal(a, aa) and np.array_equal(b, bb):
            return offset + block[a[:, None], b], trace
        a, b = aa, bb
    raise RuntimeError("COCLUSTER_LIMIT")


def hyper(f, rng):
    # Gaussian-Wishart population prior with beta0=1, W0=I, nu0=d, mu0=0.
    n, d = f.shape
    avg = f.mean(0)
    z = f - avg
    inv = np.eye(d) + z.T @ z + n / (n + 1) * np.outer(avg, avg)
    prec = wishart.rvs(df=d + n, scale=np.linalg.inv(inv), random_state=rng)
    mean = rng.multivariate_normal(avg * n / (n + 1), np.linalg.inv(prec) / (n + 1))
    return mean, prec


def conditional(z, y, mu, precision, alpha):
    p = precision + alpha * z.T @ z
    return np.linalg.solve(p, precision @ mu + alpha * z.T @ y), p


def bpmf(r, mask, seed, steps=10, burn=5, rank=4, alpha=2.0):
    need(0 <= burn < steps and rank > 1 and alpha > 0 and mask.any(), "PARAM")
    rng = np.random.default_rng(seed)
    avg = r[mask].mean()
    a = rng.normal(size=(len(r), rank))
    b = rng.normal(size=(r.shape[1], rank))

    def update(u, v, y, m):
        mu, prec = hyper(u, rng)
        for j, ids in enumerate(m):
            mean, p = conditional(v[ids], y[j, ids] - avg, mu, prec, alpha)
            u[j] = mean + np.linalg.solve(
                np.linalg.cholesky(p).T, rng.normal(size=rank)
            )

    draws = []
    for epoch in range(steps):
        update(a, b, r, mask)
        update(b, a, r.T, mask.T)
        if epoch >= burn:
            draws.append(avg + a @ b.T)
    return np.stack(draws)


def gcmc(r, mask, seed, levels):
    import torch as T
    from torch import nn

    # The scale belongs to the source schema, never to the holdout distribution.
    need(levels in (5, 10), "SCALE")
    scale = np.arange(1, levels + 1) * (5.0 / levels)
    need(np.isin(r[mask], scale).all(), "RATING_SCALE")
    relations = np.stack([mask & (r == k) for k in scale])
    degree = np.sqrt(np.maximum(1, mask.sum(1))[:, None] * np.maximum(1, mask.sum(0)))
    adj = T.tensor(relations / degree, dtype=T.float32)
    n, m = r.shape
    with T.random.fork_rng(devices=[]):
        T.default_generator.manual_seed(seed)
        u = nn.Parameter(T.randn(levels, n, 12) * 0.1)
        v = nn.Parameter(T.randn(levels, m, 12) * 0.1)
        dec = nn.Parameter(T.randn(levels, 12, 12) * 0.1)
        opt = T.optim.Adam([u, v, dec], lr=0.01)
        idx = T.tensor(mask)
        labels = T.tensor(np.searchsorted(scale, r[mask]), dtype=T.long)

        def logits():
            left = T.relu((adj @ v.cumsum(0)).sum(0))
            right = T.relu((adj.transpose(1, 2) @ u.cumsum(0)).sum(0))
            return T.einsum("uh,rhk,ik->uir", left, dec, right)

        for _ in range(4):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(logits()[idx], labels)
            loss.backward()
            opt.step()
        prob = logits().softmax(-1).detach().numpy()
    return prob, relations
