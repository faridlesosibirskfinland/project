"""One fixed slot under verified uniform logging. No replay of adaptive actions."""

import numpy as np
from boot import need
from study_metrics import importance


def validate(x, a, r):
    need(x.ndim == 2 and len(x) > 1 and np.isfinite(x).all(), "FEATURES")
    need(
        a.shape == r.shape
        and a.ndim == 1
        and len(a) > 0
        and a.dtype.kind in "iu"
        and ((a >= 0) & (a < len(x))).all(),
        "ACTION",
    )
    need(np.isin(r, [0, 1]).all(), "REWARD")


def freeze(name, x, a, r, temperature=0.01, alpha=0.3):
    validate(x, a, r)
    n = len(x)
    count = np.bincount(a, minlength=n)
    return from_totals(name,x,count,np.bincount(a,weights=r,minlength=n),temperature=temperature,alpha=alpha)


def from_totals(name,x,count,hits,*,temperature=0.01,alpha=0.3):
    n=len(x)
    need(x.ndim==2 and n>1 and np.isfinite(x).all() and count.shape==hits.shape==(n,)
         and np.isfinite(hits).all() and (hits>=0).all() and (hits<=count).all()
         and np.isfinite([temperature,alpha]).all(),"POLICY_TOTALS")
    need((count > 0).all() and temperature > 0 and alpha >= 0, "SUPPORT")
    mean = hits / count
    if name == "UniformPolicy":
        pi = np.ones(n) / n
    elif name == "SoftmaxPolicy":
        z = np.exp((mean - mean.max()) / temperature)
        pi = z / z.sum()
    else:
        if name == "GreedyPolicy":
            value = mean
        elif name == "LinUCB":
            # Shared ridge parameter with action features, frozen after logged warm-up.
            gram = np.eye(x.shape[1]) + x.T @ (count[:, None] * x)
            inv_x = np.linalg.solve(gram, x.T)
            theta = inv_x @ (mean * count)
            value = x @ theta + alpha * np.sqrt(np.maximum(0, (x * inv_x.T).sum(1)))
        else:
            raise ValueError(name)
        pi = np.eye(n)[value.argmax()]
    return pi, mean


def evaluate(pi, mean, a, r, logged):
    validate(mean[:, None], a, r)
    need(
        pi.shape == mean.shape
        and (pi >= 0).all()
        and abs(pi.sum() - 1) < 1.0e-12
        and ((mean >= 0) & (mean <= 1)).all(),
        "POLICY",
    )
    need(
        logged.shape == a.shape
        and np.allclose(logged, 1 / len(pi), atol=1.0e-12, rtol=0),
        "NONUNIFORM_LOG",
    )
    result = importance(r, logged, pi[a])
    result["dr"] = float(pi @ mean + np.mean(pi[a] * (r - mean[a]) / logged))
    return result
