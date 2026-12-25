"""Engineering diagnostics. Never use these small, preselected samples as a thesis test set."""

import numpy as np
import hashlib, time
import probe
from learn03 import track_updates
from prefixes import SEQUENTIAL
from boot import need

HIDDEN = {
    "R01",
    "R02",
    "R03",
    "R04",
    "R14",
    "R15",
    "R17",
    "R22",
    "R23",
    "X01",
    "X02",
    "X06",
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def array_id(d):
    h = hashlib.sha256()
    for k in sorted(d):
        v = np.asarray(d[k])
        h.update(repr((k, str(v.dtype), tuple(v.shape))).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def split(p, t, src):
    data = dict(src)
    known = src["mask"] > 0
    target = None
    style = "IO"
    if t in HIDDEN:
        if p == "Y3":
            target = data.pop("target")
            style = "random_panel"
        else:
            eligible = known.copy()
            if t.startswith("R") and p in (
                "AB",
                "AT",
                "AS",
                "AZ",
                "CD",
                "DC",
                "ML1",
                "ML20",
                "ML100",
            ):
                eligible &= src["R"] >= 4
            hold = np.zeros_like(known)
            rng = np.random.default_rng(431)
            for u in range(len(eligible)):
                pos = np.flatnonzero(eligible[u])
                if len(pos) > 1:
                    k = (
                        pos[src["last"][u, pos].argmax()]
                        if p in ("MP","AOTM")
                        else rng.choice(pos)
                    )
                    hold[u, k] = 1
            target = (
                hold.astype(float)
                if t.startswith("R")
                else np.where(hold, src["R"], 0.0)
            )
            style = "last_retained_track" if p in ("MP","AOTM") else "one_per_row_431"
            for k in ("R", "mask", "last", "freq", "response"):
                if k in data:
                    data[k] = np.where(hold, 0, data[k])
            for k in ("seq", "clock", "orders"):
                data.pop(k, None)
            if t == "R23":
                from prefixes import compact

                seq = src["seq"]
                visible = (seq >= 0) & (
                    data["mask"][np.arange(len(seq))[:, None], seq.clip(min=0)] > 0
                )
                data["seq"], data["clock"] = compact(seq, src["clock"], visible)
    d, x, pool, active = probe.inputs(p, t, data)
    if t in SEQUENTIAL:
        target = np.zeros_like(x)
        s = src["seq"]
        c = src["clock"]
        for u in np.flatnonzero(active):
            target[u, s[u, (s[u] >= 0) & (c[u] == c[u, -1])]] = 1
        style = "last_time_group"
    if t in ("R05", "R06"):
        target = known * (src["R"] >= 4)
        style = "cold_rows" if t == "R05" else "cold_items"
    if t in ("R10", "R11"):
        target = src["orders"][:, -1]
        style = "last_basket" if t == "R10" else "partial_basket"
    if t == "R21":
        target = (
            known
            & (src["last"] == np.where(known, src["last"], -np.inf).max(1)[:, None])
            & (src["R"] >= 4)
        )
        style = "last_in_shortlist"
    if t == "R20":
        pool = src["shown"].astype(bool)
        active = pool.sum(1) >= 5
    return d, x, pool, active, target, style


def measure(p, t, m, src):
    if t == "X08":
        need(src.get("simulator") == ("LOGGED_KUAIRAND" if p=="KLOG" else "OFFLINE_KUAISIM_TRACE_ONLY"), "TRACE_REQUIRED")
    if m in ("KBRD", "KGSF"):
        need("kg" in src, "GRAPH_REQUIRED")
    d, x, pool, active, target, style = split(p, t, src)
    steps = []
    before = time.perf_counter()
    with track_updates(steps):
        if m == "FFM":
            from exposure import ffm

            scores = ffm(d)
        elif t == "R20" and m in ("NRMS", "NAML", "LSTUR", "LambdaMART"):
            from exposure import news

            scores = news(m, d, x)
        else:
            scores = probe.scoring(m, d, x, t)
    ms = (time.perf_counter() - before) * 1000
    v = probe.verify(scores, x, pool, active, t, m, d)
    v.update(
        ms=round(ms, 4),
        updates=len(steps),
        split=style,
        users=int(x.shape[0]),
        items=int(x.shape[1]),
    )
    if t == "X08":
        v["split"] = "offline_logged_updates" if p=="KLOG" else "offline_trace"
    if t == "R20":
        v["split"] = "logged_impressions_io"
    if t == "X05":
        v["split"] = "ctr_io"
    if target is None:
        return v
    v["target_sha"] = digest(target)
    if t.startswith("X"):
        test = target > 0
        if test.any():
            e = np.asarray(scores)[test] - target[test]
            v.update(
                rmse=float(np.sqrt((e**2).mean())),
                mae=float(np.abs(e).mean()),
                n=int(test.sum()),
            )
        return v
    valid = active & (pool.sum(1) > 0)
    rel = (target > 0) & pool
    beta = 1 / np.log2(2 + np.arange(10))
    metrics = []
    for u in np.flatnonzero(valid & rel.any(1)):
        ids = np.flatnonzero(pool[u])
        top = ids[np.argsort(-scores[u, ids], kind="stable")[:10]]
        z = rel[u, top]
        count = rel[u].sum()
        metrics.append(
            [
                float(z @ beta[: len(z)]) / beta[:count].sum(),
                z.sum() / count,
                float(z.any()),
            ]
        )
    v.update(n=len(metrics), eligible=int(valid.sum()), pool_sha=digest(pool))
    if metrics:
        nd, re, hr = np.mean(metrics, axis=0)
        v.update(ndcg10=float(nd), recall10=float(re), hr10=float(hr))
    return v
