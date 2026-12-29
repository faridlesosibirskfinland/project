"""Prefix adapters. Query labels are separated from inputs, including tied target groups."""

from dataclasses import dataclass
import numpy as np
from boot import need
from graph_core import norm, keep


@dataclass(frozen=True)
class Prefix:
    train: np.ndarray
    query: np.ndarray
    last: np.ndarray
    transition: np.ndarray
    eligible: np.ndarray
    recency: np.ndarray


def sessions(seq, clock, m):
    need(
        seq.shape == clock.shape
        and seq.ndim == 2
        and (seq < m).all()
        and (seq >= -1).all()
        and np.isfinite(clock).all(),
        "SEQ",
    )
    n = len(seq)
    hist = np.zeros((n, m))
    last = hist.copy()
    target = hist.copy()
    recent = hist.copy()
    transition = np.zeros((m, m))
    test = np.arange(n) % 4 == 0
    for u, (s, c) in enumerate(zip(seq, clock)):
        idx = s >= 0
        groups = [np.unique(s[idx & (c == time)]) for time in np.unique(c[idx])]
        if test[u]:
            if len(groups) < 2:
                continue
            target[u, groups.pop()] = 1
            last[u, groups[-1]] = 1 / len(groups[-1])
        else:
            for a, b in zip(groups, groups[1:]):
                transition[np.ix_(a, b)] += 1 / (len(a) * len(b))
        for j, g in enumerate(groups, 1):
            hist[u, g] = 1
            recent[u, g] = j
    train = hist[~test]
    q = test & hist.any(1)
    need(q.any() and train.any(), "NO_PREFIX")
    eligible = np.broadcast_to(train.any(0), hist[q].shape)
    return Prefix(train, hist[q], last[q], transition, eligible, recent[q]), target[q]


def baskets(task, orders, seed=431):
    need(
        orders.ndim == 3 and np.isin(orders, [0, 1]).all() and orders.shape[1] >= 2,
        "ORDERS",
    )
    n, h, m = orders.shape
    rng = np.random.default_rng(seed)
    prior = orders[:, :-1].copy()
    y = orders[:, -1].copy()
    flat = prior.reshape(-1, m)
    flat = flat[flat.any(1)]
    visible = np.zeros_like(y)
    if task == "R11":
        for u, r in enumerate(y):
            # Mask positions using a seed independent of item ID order.
            ids = np.flatnonzero(r)
            show = rng.permutation(ids)[len(ids) // 2 :] if len(ids) >= 2 else ids[:0]
            visible[u, show] = 1
            r[show] = 0
        active = visible.any(1)
    else:
        need(task == "R10", "TASK")
        active = prior.any((1, 2))
    active &= y.any(1)
    need(active.any() and len(flat) > 0, "NO_ORDER")
    pool = flat.any(0) & ~visible.astype(bool)
    x = visible if task == "R11" else prior.sum(1)
    return Prefix(
        flat, x[active], prior[active, -1], np.empty(0), pool[active], prior[active]
    ), y[active]


def score(name, data, k=12):
    a = data.train
    q = data.query
    if name == "MostPopular":
        return np.tile(a.sum(0), (len(q), 1))
    if name == "Markov-1":
        z = data.transition
        return data.last @ (z / np.maximum(z.sum(1, keepdims=True), 1.0e-12))
    if name in ("SKNN", "V-SKNN"):
        z = norm(data.recency if name == "V-SKNN" else q) @ norm(a).T
        np.put_along_axis(z, np.argsort(-z, axis=1, kind="stable")[:, k:], 0, axis=1)
        return z @ a
    if name == "PersonalFreq":
        return q.copy()
    if name == "LastBasket":
        return data.last.copy()
    if name == "TIFU-KNN":
        vectors = []
        for history in data.recency:
            rows = history[history.any(1)]
            parts = np.array_split(rows, min(4, len(rows)))

            def decay(z, r):
                return r ** np.arange(len(z) - 1, -1, -1) @ np.asarray(z) / len(z)

            vectors.append(decay([decay(part, 0.8) for part in parts], 0.75))
        v = np.stack(vectors)
        out = v.copy()
        for u, row in enumerate(v):
            d = np.linalg.norm(v - row, axis=1)
            d[u] = np.inf
            ids = np.argsort(d, kind="stable")[: min(k, len(v) - 1)]
            if len(ids):
                out[u] = 0.5 * (row + v[ids].mean(0))
        return out
    if name == "ItemKNN":
        return q @ keep(norm(a.T) @ norm(a.T).T, k)
    need(name in ("CoVisit", "Apriori-Lift"), "METHOD")
    w = a.T @ a
    if name == "Apriori-Lift":
        count = a.sum(0)
        w = w * len(a) / np.maximum(1, np.outer(count, count))
    np.fill_diagonal(w, 0)
    return q @ w
