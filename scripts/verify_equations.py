"""Small independent oracles and falsification tests. Never use these as rankings."""

import sys, json, math, os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "checked/scripts"))
from core import scoring


def cos(A):
    return np.array(
        [
            [
                0 if i == j else sum(u * v) / math.sqrt(sum(u * u) * sum(v * v))
                for j, v in enumerate(A)
            ]
            for i, u in enumerate(A)
        ]
    )


def unit(A):
    return np.array([a / math.sqrt(sum(a * a)) for a in A])


r = np.random.default_rng(942)
results = {}


def check(m, oracle, x, d=None, t="R01"):
    actual = scoring(m, d or {}, x, t)
    want = np.broadcast_to(oracle, actual.shape)
    np.testing.assert_allclose(actual, want, rtol=0, atol=1e-10)
    results[m] = max(results.get(m, 0), float(np.abs(actual - want).max()))


for repeat in range(5):
    x = (r.random((9, 10)) < 0.47).astype(float)
    x[:, 0] = 1
    x[0, :] = 1
    n, b = x.shape
    w = cos(x.T)
    pop = x.sum(0)
    check("MostPopular", pop, x)
    check("UserKNN", cos(x) @ x, x)
    check("ItemKNN", x @ w, x)
    check("SKNN", cos(x) @ x, x)
    check("PlaylistKNN", cos(x) @ x, x)
    check(
        "AsymKNN",
        x
        @ np.array(
            [
                [
                    0
                    if i == j
                    else sum(x[:, i] * x[:, j]) / pop[i] ** 0.3 / pop[j] ** 0.7
                    for j in range(b)
                ]
                for i in range(b)
            ]
        ),
        x,
    )
    z = x.T * np.log((b + 1) / (x.sum(1) + 0.5))
    check("ItemKNN-BM25", x @ cos(z), x)
    A = np.zeros((b, b))
    for i in range(b):
        for j in range(b):
            if i != j:
                A[i, j] = sum((row[i] * row[j] / pop[i] / sum(row)) ** 0.8 for row in x)
    check("P3α", x @ A, x)
    check("RP3β", x @ (A / pop**0.45), x)
    pred = []
    for j in range(b):
        M = np.delete(x, j, 1)
        wj = np.linalg.lstsq(
            np.vstack([M, math.sqrt(15) * np.eye(b - 1)]),
            np.r_[x[:, j], np.zeros(b - 1)],
            rcond=None,
        )[0]
        pred.append(M @ wj)
    check("EASE", np.array(pred).T, x)
    z = scoring("PureSVD", {}, x, "R01")
    np.testing.assert_allclose(
        np.linalg.norm(x - z) ** 2, np.linalg.eigvalsh(x @ x.T)[:3].sum(), atol=1e-10
    )
    if np.linalg.matrix_rank(z) > 6:
        raise ValueError("rank")
    results["PureSVD"] = max(
        results.get("PureSVD", 0),
        abs(float(np.linalg.norm(x - z) ** 2 - np.linalg.eigvalsh(x @ x.T)[:3].sum())),
    )
    rng = np.random.default_rng(72)
    Y = rng.normal(size=(b, 6)) * 0.1

    def als(X, V):
        out = []
        for row in X:
            scale = np.sqrt(1 + 12 * row)
            out.append(
                np.linalg.lstsq(
                    np.vstack([scale[:, None] * V, np.eye(6) * math.sqrt(0.12)]),
                    np.r_[scale * row, np.zeros(6)],
                    rcond=None,
                )[0]
            )
        return np.array(out)

    for _ in range(3):
        U = als(x, Y)
        Y = als(x.T, U)
    check("iALS", U @ Y.T, x)
    check("TrackCooccur", x @ (x.T @ x - np.diag(pop)), x)
    V = r.random((b, 5))
    d = dict(V=V, text=V)
    cb = unit(x @ unit(V)) @ unit(V).T
    check("GenreCos", cb, x, d)
    check("TFIDF-Cos", cb, x, d)
    check("CF+CBF", 0.6 * unit(x @ w) + 0.4 * unit(cb), x, d)
    check(
        "SwitchHybrid",
        np.where((pop[None, :] < 3) | (x.sum(1)[:, None] < 4), cb, unit(x @ w)),
        x,
        d,
    )
    orders = np.stack([x, np.roll(x, 1, 1)], axis=1)
    d = dict(orders=orders, visible=x)
    check("LastBasket", orders[:, 1], x, d)
    check("PersonalFreq", orders[:, 0] + orders[:, 1], x, d)
    baskets = orders.reshape(-1, b)
    C = sum(np.outer(a, a) for a in baskets)
    np.fill_diagonal(C, 0)
    check("CoVisit", x @ C, x, d)
    check(
        "Apriori-Lift",
        x @ (C * len(baskets) / np.outer(baskets.sum(0), baskets.sum(0))),
        x,
        d,
    )
    R = x * r.integers(1, 6, x.shape)
    d = dict(R=R)
    check("GlobalMean", R[x > 0].mean(), x, d)
    expected = np.zeros_like(R)
    for u in range(n):
        for j in range(b):
            values = [
                R[u, k] + R[v, j] - R[v, k]
                for k in range(b)
                if x[u, k] and j != k
                for v in range(n)
                if x[v, j] and x[v, k]
            ]
            expected[u, j] = np.mean(values) if values else R[x > 0].mean()
    check("SlopeOne", expected, x, d)
    check("UniformPolicy", 1 / b, x)
    check("FeasiblePop", pop, x, dict(origin=np.zeros((n, 2)), coords=np.zeros((b, 2))))
    check(
        "RuleFilter",
        -np.arange(b),
        x,
        dict(origin=np.zeros((n, 2)), coords=np.zeros((b, 2))),
    )
    check(
        "CohortPop",
        (V[:n] @ V[:n].T @ x) / (V[:n] @ V[:n].T).sum(1)[:, None] + 0.1 * x.mean(0),
        x,
        dict(U=V[:n]),
    )
    group = np.eye(n) + np.roll(np.eye(n), 1, 0)
    z = x @ w
    z = z / z.sum(1)[:, None]
    d = dict(individual=x, members=group)
    check("MeanGroup", (z + np.roll(z, 1, 0)) / 2, x, d)
    check("LeastMisery", np.minimum(z, np.roll(z, 1, 0)), x, d)
print(len(results), max(results.values()))
Path(sys.argv[1]).write_text(
    json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
)
