"""Diagnostic variants on training-only metadata columns."""

import numpy as np
from scipy import sparse
from boot import need
from graph_core import norm
from ranking_core import fit


def features(meta, active):
    ids = np.diag(active.astype(float))
    if meta is not None:
        ids = np.column_stack([ids, meta[:, np.any(meta[active] != 0, axis=0)]])
    return sparse.csr_matrix(
        ids / np.maximum(1, ids.sum(1, keepdims=True)), dtype=np.float32
    )


def lightfm(x, users, items, seed=11):
    from lightfm import LightFM

    ur = x.any(1)
    ir = x.any(0)
    a = features(users, ur)
    b = features(items, ir)
    model = LightFM(no_components=8, loss="bpr", random_state=seed)
    # Restrict the negative sampler to known items, including in item cold start.
    model.fit(
        sparse.coo_matrix(x[ur][:, ir]),
        user_features=a[ur],
        item_features=b[ir],
        epochs=3,
        num_threads=1,
    )
    ub, u = model.get_user_representations(a)
    ib, v = model.get_item_representations(b)
    score = u @ v.T + ub[:, None] + ib
    rows, cols = np.indices(x.shape, dtype=np.int32)
    ref = model.predict(
        rows.ravel(), cols.ravel(), user_features=a, item_features=b, num_threads=1
    )
    need(
        np.allclose(score, ref.reshape(x.shape), atol=2.0e-6, rtol=1.0e-6),
        "LIGHTFM_LIBRARY_MISMATCH",
    )
    return score


def hybrid(name, x, meta, mask):
    if name == "TFIDF-Cos":
        f = meta[:, np.any(meta[mask] > 0, axis=0)]
        f = f * (1 + np.log((1 + mask.sum()) / (1 + (f[mask] > 0).sum(0))))
    else:
        f = meta
    feature = norm(f)
    cb = norm(x @ feature) @ feature.T
    if name == "TFIDF-Cos":
        return cb
    fn = fit("ItemKNN", x)
    cf = norm(np.stack([fn(j) for j in range(len(x))]))
    if name == "CF+CBF":
        return 0.6 * cf + 0.4 * norm(cb)
    need(name == "SwitchHybrid", "METHOD")
    return np.where((x.sum(0) < 3) | (x.sum(1) < 4)[:, None], cb, cf)


def cohort(x, meta):
    active = x.any(1)
    w = meta @ meta[active].T
    return w / np.maximum(1, w.sum(1, keepdims=True)) @ x[active] + 0.1 * x[
        active
    ].mean(0)


def km(a, b):
    need(np.isfinite(a).all() and np.isfinite(b).all(), "COORD")
    need(all((np.abs(z) <= np.array([90.0, 180.0])).all() for z in [a, b]), "RANGE")
    lat, lon = np.radians(a).T
    phi, lam = np.radians(b).T
    h = (
        np.sin((lat[:, None] - phi) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(phi) * np.sin((lon[:, None] - lam) / 2) ** 2
    )
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def geo(name, s, c, coords):
    m = len(coords)
    need(np.all((s >= -1) & (s < m)) and s.shape == c.shape, "SHAPE")
    valid = s >= 0
    when = np.where(valid, c, -np.inf).max(1)
    keep = valid & (c < when[:, None])
    active = keep.any(1)
    last = np.where(keep, c, -np.inf).max(1)
    here = keep & (c == last[:, None])
    active &= here.sum(1) == 1
    need(
        active.any() and (c[keep] > 1.0e8).all() and (c[keep] < 1.0e10).all(),
        "UTC_SECONDS",
    )
    last_id = s[active][here[active]]
    table = np.zeros((6, m))
    np.add.at(table, (((c[keep] // 14400) % 6).astype(int), s[keep]), 1)
    if name == "ContextPop":
        return table[((last[active] // 14400) % 6).astype(int)], active
    need(name == "GeoPop", "MODEL")
    return table.sum(0) / (1 + km(coords[last_id], coords)), active
