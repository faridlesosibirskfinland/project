"""Static explicit regression components. No inference-time access to scores or aspects."""

from pathlib import Path
import hashlib
import numpy as np
import torch as T
from torch import nn
from boot import need
from heldout import Request, fit


def split(task, pairs, side, seed=431):
    pairs = np.asarray(pairs)
    need(pairs.ndim == 2 and pairs.shape[1] == 3 and np.isfinite(pairs).all(), "PAIR")
    ids = pairs[:, :2].astype(int)
    need((ids == pairs[:, :2]).all() and (ids >= 0).all(), "INDEX")
    groups, inverse = np.unique(ids, axis=0, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(groups))
    # Assign the entire user/item pair, including repeated contexts, to one partition.
    folds = (order % 5)[inverse.reshape(-1)]
    train = folds >= 2
    labels = pairs[:, 2:3]
    side = np.asarray(side)
    if task == "X04":
        need(side.shape == (len(ids), 4), "ASPECTS")
        labels = np.column_stack((labels, side))
    need(np.isfinite(labels).all(), "TARGET")
    extras = np.empty((len(ids), 0))
    if task == "X03":
        need(
            len(side) == len(ids) and side.ndim == 2 and np.isfinite(side).all(),
            "CONTEXT",
        )
        extras = side[:, np.any(side[train] != 0, axis=0)]
    keys = tuple(range(len(ids)))
    enc = np.zeros_like(ids)
    dims = []
    for j in (0, 1):
        lookup = {k: i + 1 for i, k in enumerate(np.unique(ids[train, j]))}
        enc[:, j] = [lookup.get(k, 0) for k in ids[:, j]]
        dims.append(len(lookup) + 1)

    def part(mask):
        idx = np.flatnonzero(mask)
        need(len(idx) > 0, "EMPTY_PART")
        return Request(
            enc[idx],
            tuple(keys[i] for i in idx),
            (1,) * len(idx),
            dict(context=extras[idx], shape=np.array(dims)),
        ), labels[idx]

    return part(train), part(folds == 1), part(folds == 0)


def classic(name, train, y, q, k=20, reg=5.0, iterations=20):
    n, m = train.context["shape"]
    u, i = train.features.T
    z = y[:, 0]
    a, b = q.features.T
    avg = z.mean()
    if name == "GlobalMean":
        return np.full((len(a), 1), avg)
    if name == "Bias":
        need(reg > 0 and iterations > 0, "REG")
        bi = np.zeros(m)
        for _ in range(iterations):
            bu = np.bincount(u, z - avg - bi[i], minlength=n) / (
                reg + np.bincount(u, minlength=n)
            )
            bi = np.bincount(i, z - avg - bu[u], minlength=m) / (
                reg + np.bincount(i, minlength=m)
            )
        return (avg + bu[a] + bi[b])[:, None]
    need(name in ("SlopeOne", "UserKNN-Means", "ItemKNN-Means") and k > 0, "CLASSIC")
    need(n * m < 20000000, "MEMORY")
    mat = np.zeros((n, m))
    cnt = np.zeros_like(mat)
    np.add.at(mat, (u, i), z)
    np.add.at(cnt, (u, i), 1)
    mat /= np.maximum(cnt, 1)
    if name == "ItemKNN-Means":
        mat = mat.T
        cnt = cnt.T
        a, b = b, a
    seen = cnt > 0
    mean = mat.sum(1) / np.maximum(seen.sum(1), 1)
    mean[0] = avg
    result = []
    for r, j in zip(a, b):
        if name == "SlopeOne":
            co = seen[:, j, None] & seen[:, seen[r]]
            delta = mat[:, j, None] - mat[:, seen[r]] + mat[r, seen[r]]
            value = delta[co].mean() if co.any() else mean[r]
        else:
            ids = np.flatnonzero(seen[:, j])
            overlap = seen[ids] & seen[r]
            left = mat[ids] * overlap
            right = mat[r] * overlap
            den = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            sim = (left * right).sum(1) / np.maximum(den, 1.0e-15)
            best = np.argsort(-sim, kind="stable")[:k]
            w = sim[best]
            v = ids[best]
            value = mean[r] + (
                w @ (mat[v, j] - mean[v]) / w.sum() if w.sum() > 0 else 0
            )
        result.append(value)
    return np.array(result)[:, None]


class Regression(nn.Module):
    def __init__(self, name, train, width, rank=8):
        super().__init__()
        n, m = map(int, train.context["shape"])
        self.name = name
        self.u = nn.Embedding(n, rank, padding_idx=0)
        self.i = nn.Embedding(m, rank, padding_idx=0)
        self.bu = nn.Embedding(n, 1, padding_idx=0)
        self.bi = nn.Embedding(m, 1, padding_idx=0)
        c = train.context["context"].shape[1]
        if name == "SVD++":
            self.implicit = nn.Embedding(m, rank, padding_idx=0)
            rows = [[] for _ in range(n)]
            for u, i in np.unique(train.features, axis=0):
                rows[u].append(i)
            self.register_buffer(
                "hist",
                nn.utils.rnn.pad_sequence(
                    [T.tensor(r, dtype=T.long) for r in rows], batch_first=True
                ),
            )
        elif name == "ContextFM":
            self.context = nn.Parameter(T.empty(c, rank))
            nn.init.normal_(self.context, std=0.1)
            self.linear = nn.Linear(c, 1, bias=False)
        elif name in ("IndNeuMF", "MONeuMF", "NeuCMFi"):
            self.p = nn.Embedding(n, rank, padding_idx=0)
            self.q = nn.Embedding(m, rank, padding_idx=0)
            self.mlp = nn.Sequential(
                nn.Linear(2 * rank + (c if name == "NeuCMFi" else 0), 32),
                nn.ReLU(),
                nn.Linear(32, rank),
                nn.ReLU(),
            )
            self.out = nn.Linear(2 * rank, width)
        else:
            need(name in ("BiasedMF", "FM"), "MODEL")

    def forward(self, x, c):
        a, b = x.T
        u, v = self.u(a), self.i(b)
        if self.name == "SVD++":
            ids = self.hist[a]
            u = (
                u
                + self.implicit(ids).sum(1)
                / (ids != 0).sum(1, keepdim=True).clamp(min=1).sqrt()
            )
        if hasattr(self, "mlp"):
            terms = [self.p(a), self.q(b)]
            if self.name == "NeuCMFi":
                terms.append(c)
            return self.out(T.cat([u * v, self.mlp(T.cat(terms, 1))], 1))
        z = self.bu(a) + self.bi(b) + (u * v).sum(1, keepdim=True)
        if self.name == "ContextFM":
            h = c @ self.context
            z = (
                z
                + self.linear(c)
                + (
                    (u + v) * h
                    + 0.5 * (h.square() - c.square() @ self.context.square())
                ).sum(1, keepdim=True)
            )
        return z


def predict(
    name, train, y, q, seed=42, epochs=2, batch=128, location=None, stop=lambda: False
):
    need(not set(train.keys) & set(q.keys) and len(y) == len(train.keys), "OVERLAP")
    need(np.array_equal(train.context["shape"], q.context["shape"]), "DOMAIN")
    if stop():
        raise InterruptedError()
    if name in ("GlobalMean", "Bias", "SlopeOne", "UserKNN-Means", "ItemKNN-Means"):
        return classic(name, train, y, q)

    def tensors(data):
        return T.tensor(data.features, dtype=T.long), T.tensor(
            data.context["context"], dtype=T.float32
        )

    tx, tc = tensors(train)
    qx, qc = tensors(q)

    def one(j, targets):
        with T.random.fork_rng(devices=[]):
            T.default_generator.manual_seed(seed + j)
            model = Regression(name, train, targets.shape[1])
            mean = T.tensor(targets.mean(0), dtype=T.float32)
            labels = T.tensor(targets, dtype=T.float32)

            def loss(idx):
                return nn.functional.mse_loss(
                    model(tx[idx], tc[idx]) + mean, labels[idx]
                )

            pin = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            path = Path(str(location) + f".{j}") if location else None
            fit(
                name + pin + str(j),
                model,
                train,
                targets,
                seed + j,
                epochs,
                batch,
                loss,
                path,
                stop,
            )
            with T.no_grad():
                return (model(qx, qc) + mean).numpy()

    if name == "IndNeuMF":
        return np.column_stack([one(j, y[:, j : j + 1]) for j in range(5)])
    return one(0, y if name == "MONeuMF" else y[:, :1])
