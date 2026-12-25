"""Equation checks on cached training matrices. No validation or test scores."""

from pathlib import Path
import numpy as np, sys, json, hashlib
from scipy import sparse

sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
import ranking_core as rc

events = [(1, "a", 1, False), (1, "a", 3, True), (2, "b", 2, True), (3, "a", 4, True)]
u, i, x, seen = rc.prepare(events, 3)
assert (
    i == [1, 2, 3]
    and u == ["a", "b"]
    and rc.top(np.ones(3), seen[0].indices, 10).tolist() == [1]
)
assert rc.prepare(events[:-1], 3)[2].toarray().tolist() == x.toarray().tolist()
assert rc.top(np.ones(3), [1], 3).tolist() == [0, 2]
try:
    rc.fit("EASE", x, max_bytes=1)
except RuntimeError:
    pass
else:
    raise AssertionError()
out = []
for p in ("ML1", "ML20", "AB", "OR", "GO"):
    raw = Path("data/samples", p + ".npz")
    with np.load(raw, allow_pickle=False) as d:
        a = (d["R"] >= (1 if p in ["OR", "GO"] else 4)).astype(float)
    n, m = a.shape

    def check(method, pred, ref, tol=1.0e-9):
        err = float(np.max(np.abs(pred - ref)))
        assert np.isfinite(err) and err < tol, (method, err)
        out.append(
            dict(
                profile=p,
                method=method,
                max_error=err,
                limit=tol,
                shape=a.shape,
                input_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
            )
        )

    def run(method, **kw):
        score = rc.fit(method, a, **kw)
        return np.stack([score(u) for u in range(len(a))])

    check("MostPopular", run("MostPopular"), np.count_nonzero(a, axis=0))
    for k, data in [("ItemKNN", a.T), ("UserKNN", a)]:
        norms = np.linalg.norm(data, axis=1)
        w = data @ data.T / np.maximum(np.outer(norms, norms), 1)
        np.fill_diagonal(w, 0)
        ref = a @ w if k == "ItemKNN" else w @ a
        check(k, run(k, k=max(n, m)), ref)
    ref = np.zeros_like(a)
    for j in range(m):
        z = np.delete(a, j, axis=1)
        ref[:, j] = z @ np.linalg.solve(z.T @ z + 0.1 * np.eye(m - 1), z.T @ a[:, j])
    check("EASE", run("EASE"), ref)
    u, s, v = np.linalg.svd(a, full_matrices=False)
    rank = next(j for j in range(8, 1, -1) if s[j - 1] - s[j] > 1.0e-6)
    check("PureSVD", run("PureSVD", rank=rank), (u[:, :rank] * s[:rank]) @ v[:rank])
    f = np.random.default_rng(17).normal(0, 0.1, (m, 8))

    def dense(x, f):
        return np.stack(
            [
                np.linalg.solve(
                    f.T @ np.diag(1 + 10 * r) @ f + 0.1 * np.eye(8),
                    f.T @ ((1 + 10 * r) * r),
                )
                for r in x
            ]
        )

    for _ in range(2):
        user = dense(a, f)
        f = dense(a.T, user)
    check("iALS", run("iALS"), user @ f.T)
    z = run("BPR-MF")
    assert np.isfinite(z).all() and np.array_equal(z, run("BPR-MF"))
    row = next(r for r in a if 0 < r.sum() < m)
    theta = np.array([row, a.sum(0) / n, a.mean(0)[::-1]]).ravel()

    def obj(vec):
        h, i, j = vec.reshape(3, -1)
        return np.logaddexp(0, -h @ (i - j)) + 0.05 * (vec @ vec)

    new = np.stack(rc.bpr_step(*theta.reshape(3, -1), 0.01, 0.1)).ravel()
    grad = np.array(
        [
            (obj(theta + d) - obj(theta - d)) / 2.0e-5
            for d in np.eye(len(theta)) * 1.0e-5
        ]
    )
    check("BPR-MF", (theta - new) / 0.01, grad, 1.0e-8)
    print(p, "PASS", len(out), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
