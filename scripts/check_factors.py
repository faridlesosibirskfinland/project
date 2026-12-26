"""Equation and mask tests. Targets never enter the training API as visible ratings."""

import os, sys, json
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
import numpy as np
from factor_checks import slim, co_cluster, bpmf, nmf, gcmc, conditional
from scipy.optimize import nnls
from explicit_core import split


def check_rating(p, r, mask):
    u, i = np.nonzero(mask)
    (train, y), _, _ = split("X01", np.column_stack([u, i, r[u, i]]), [])
    known = np.zeros_like(mask, dtype=bool)
    known[u[list(train.keys)], i[list(train.keys)]] = True
    assert (mask & ~known).any()
    x = np.where(known, r, np.nan)
    for name in ("NMF", "CoClustering", "BPMF", "GC-MC"):
        if name == "NMF":
            a, b, z = nmf(x, known, 6, 40, 82)
            assert min(a.min(), b.min()) >= 0 and np.all(np.diff(z) <= 1.0e-7)
            assert abs(np.linalg.norm((a @ b - r)[known]) ** 2 - z[-1]) < 1.0e-7
            check = "MASKED_LOSS"
        if name == "CoClustering":
            score, z = co_cluster(x, known)
            assert np.isfinite(score).all() and np.all(np.diff(z) <= 1.0e-7)
            assert abs(np.linalg.norm((score - r)[known]) ** 2 - z[-1]) < 1.0e-7
            check = "ALTERNATING_LOSS"
        if name == "BPMF":
            z = bpmf(x, known, 11)
            assert (
                np.isfinite(z).all()
                and z.std(0).mean() > 0
                and np.array_equal(z, bpmf(r, known, 11))
            )
            rng = np.random.default_rng(42)
            f = rng.normal(size=(len(y), 4))
            a, h = conditional(f, y[:, 0], np.zeros(4), np.eye(4), 2.0)
            ref = np.linalg.lstsq(
                np.vstack([f, np.eye(4) / np.sqrt(2)]),
                np.r_[y[:, 0], np.zeros(4)],
                rcond=None,
            )[0]
            np.testing.assert_allclose(a, ref, atol=1.0e-9)
            check = "POSTERIOR_MEAN_ONLY"
        if name == "GC-MC":
            levels = 10 if p == "ML20" else 5
            prob, edges = gcmc(x, known, 42, levels)
            np.testing.assert_array_equal(
                (edges.argmax(0)[known] + 1) * (5.0 / levels), r[known]
            )
            assert np.array_equal(edges.sum(0), known) and np.array_equal(
                prob, gcmc(r, known, 42, levels)[0]
            )
            assert np.allclose(prob.sum(2), 1) and (prob > 0).all()
            check = "RELATION_MASK"
        print(p, name, check)
        yield dict(
            task="X01", profile=p, method=name, check=check, train=int(known.sum())
        )


def check_slim(p, x):
    w, n = slim(x)
    g = x.T @ (x @ w - x) + 0.1 * w + 0.1
    kkt = np.where(w > 0, np.abs(g), np.maximum(0, -g))
    np.fill_diagonal(kkt, 0)
    assert np.min(w) >= 0 and not np.diag(w).any() and kkt.max() < 1.01e-6
    cols = np.argsort(-x.sum(0))[:3]
    for j in cols:
        # Positive least squares with an augmented diagonal encodes both penalties.
        A = np.delete(x, j, 1)
        ref, _ = nnls(
            np.vstack([A, np.sqrt(0.1) * np.eye(A.shape[1])]),
            np.r_[x[:, j], np.full(A.shape[1], -0.1 / np.sqrt(0.1))],
        )
        assert np.max(abs(ref - np.delete(w[:, j], j))) < 1.0e-4
    print(p, "SLIM", n, kkt.max())
    return dict(
        task="R01",
        method="SLIM",
        profile=p,
        check="KKT_NNLS",
        max_error=float(kkt.max()),
        sweeps=n,
    )


out = []
for p in ("ML100", "ML1", "ML20", "OR", "AB", "GO"):
    if not Path("data/samples", p + ".npz").exists():
        continue
    with np.load("data/samples/" + p + ".npz") as d:
        r = d["R"]
        mask = d["mask"] > 0
    if p.startswith("ML"):
        out.extend(check_rating(p, r, mask))
    if p != "ML100":
        out.append(
            check_slim(p, (mask & (r >= (1 if p in ("OR", "GO") else 4))).astype(float))
        )
assert len(out) == 17
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
