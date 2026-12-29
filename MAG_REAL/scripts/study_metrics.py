"""Pure validation and scoring primitives. No access to training code or private files."""

import math
import numpy as np
from scipy.stats import rankdata


def require(test):
    if not test:
        raise ValueError("Invalid evaluation input")


def ranking(candidates, scores, truth, k):
    ids = np.asarray(candidates)
    z = np.asarray(scores, dtype=float)
    truth = set(truth)
    require(
        k > 0
        and ids.ndim == 1
        and ids.shape == z.shape
        and len(set(ids)) == len(ids)
        and np.isfinite(z).all()
        and truth.issubset(set(ids))
    )
    if not truth:
        return None
    ranked = ids[np.lexsort((ids, -z))[:k]]
    positions = [i for i, v in enumerate(ranked, 1) if v in truth]
    discount = lambda seq: math.fsum(1 / math.log2(i + 1) for i in seq)
    return dict(
        ndcg=discount(positions) / discount(range(1, 1 + min(k, len(truth)))),
        recall=len(positions) / len(truth),
        hr=int(bool(positions)),
        mrr=1 / positions[0] if positions else 0.0,
    )


def aligned(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    require(
        y.ndim == 1
        and len(y) > 0
        and y.shape == p.shape
        and np.isfinite(y).all()
        and np.isfinite(p).all()
    )
    return y, p


def rating(y, p):
    y, p = aligned(y, p)
    mse = np.mean((p - y) ** 2)
    return dict(mse=float(mse), rmse=math.sqrt(mse), mae=float(np.mean(abs(p - y))))


def clicks(y, p):
    y, p = aligned(y, p)
    require(np.isin(y, [0, 1]).all() and ((0 <= p) & (p <= 1)).all())
    n = int(y.sum())
    z = np.clip(p, 1e-15, 1 - 1e-15)
    auc = (
        (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        if 0 < n < len(y)
        else None
    )
    return dict(
        auc=auc, logloss=float(-np.mean(y * np.log(z) + (1 - y) * np.log1p(-z)))
    )


def importance(reward, logged, target):
    # Caller must establish full action support and independence of the evaluated policy.
    r, p = aligned(reward, logged)
    _, q = aligned(r, target)
    require(((0 < p) & (p <= 1) & (0 <= q) & (q <= 1)).all())
    w = q / p
    require(np.isfinite(w).all() and w.sum() > 0)
    return dict(
        ips=float(np.mean(w * r)),
        snips=float(w @ r / w.sum()),
        ess=float(w.sum() ** 2 / (w @ w)),
    )


def paired(a, b, seed, draws, alpha, *, stop=lambda: False):
    # Keys must be the independent sampling units, after aggregation over repeats.
    require(a.keys() == b.keys() and len(a) > 1 and draws > 0 and 0 < alpha < 1)
    ids = sorted(a)
    x, y = aligned([a[i] for i in ids], [b[i] for i in ids])
    d = x - y
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    batch = max(1, 250000 // len(d))
    for start in range(0, draws, batch):
        if stop():
            raise InterruptedError()
        count = min(batch, draws - start)
        means[start : start + count] = rng.choice(d, (count, len(d))).mean(1)
    return dict(
        n=len(d),
        difference=float(d.mean()),
        interval=np.quantile(means, [alpha / 2, 1 - alpha / 2]).tolist(),
    )
