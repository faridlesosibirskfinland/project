"""Label perturbation checks on static diagnostic masks, never final partitions."""

from pathlib import Path
import os, json, sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
import numpy as np, torch as T
from graph_core import score, clustered
from ranking_core import top
from study_metrics import ranking

T.set_num_threads(1)
methods = {
    "MostPopular",
    "ItemKNN",
    "UserKNN",
    "iALS",
    "BPR-MF",
    "EASE",
    "LightGCN",
    "KMeans-Pop",
    "KMeans-UserKNN",
    "AsymKNN",
    "ItemKNN-BM25",
    "RecentPop",
    "Random",
    "P3α",
    "RP3β",
    "GenreCos",
}
stage = json.load(open("MAG_REAL/science/stage.json"))["cells"]
old = {
    (r["task"], r["dataset"], r["method"])
    for r in stage
    if r["component"] in ("coreq.json", "blind.json")
}
cache = {}
out = []
for c in json.load(open("checked/scope.json"))["cells"]:
    t, p, name = c["task"], c["dataset"], c["method"]
    if (
        (t, p, name) in old
        or name not in methods
        or t
        not in ("R01", "R02", "R03", "R04", "R05", "R06", "R14", "R15", "R17", "R23")
    ):
        continue
    with np.load(f"data/samples/{p}.npz", allow_pickle=False) as pack:
        d = dict(pack)
    known = d["mask"] > 0
    hold = np.zeros_like(known)
    if t == "R05":
        hold[:8] = True
    elif t == "R06":
        hold[:, :32] = True
    else:
        rng = np.random.default_rng(942)
        for u, items in enumerate(known):
            pos = np.flatnonzero(items)
            if len(pos) > 1:
                hold[u, rng.choice(pos, size=max(1, len(pos) // 5), replace=False)] = (
                    True
                )

    def build(values):
        seen = known & ~hold
        train = (
            seen & (values >= 4)
            if p in ("ML100", "ML1", "ML20", "AB", "AS", "AZ", "CD", "DC")
            else seen & (values > 0)
        ).astype(float)
        pool = (~seen) & seen.any(0)
        if t == "R06":
            pool = hold.copy()
        return train, pool

    a, pool = build(d["R"])
    b, pool2 = build(np.where(hold, -777, d["R"]))
    assert np.array_equal(a, b) and np.array_equal(pool, pool2)
    if name.startswith("KMeans"):
        ids, centers, trace = clustered(a, 5, 42)
        delta = np.stack([np.sum((a - v) ** 2, axis=1) for v in centers], 1)
        assert np.allclose(delta[np.arange(len(a)), ids], delta.min(1), atol=1.0e-10)
        assert all(np.allclose(centers[i], a[ids == i].mean(0)) for i in np.unique(ids))
    key = (p, t if t in ("R05", "R06") else "mask", name)
    if key not in cache:
        args = dict(
            last=np.where(hold, 0, d["last"]) if "last" in d else None,
            features=d.get("V"),
        )
        scores = score(name, a, **args)
        assert (
            np.array_equal(scores, score(name, b, **args)) and np.isfinite(scores).all()
        )
        cache[key] = (scores, t)
    scores, origin = cache[key]
    if name == "MostPopular":
        assert np.array_equal(scores, np.tile(a.sum(0), (len(a), 1)))
    users = np.flatnonzero(hold.any(1) & pool.any(1))
    assert len(users) > 0
    for u in users:
        got = top(scores[u], np.flatnonzero(~pool[u]), 10)
        assert (
            got.tolist()
            == sorted(np.flatnonzero(pool[u]), key=lambda j: (-scores[u, j], j))[:10]
        )
    out.append(
        dict(
            task=t,
            profile=p,
            method=name,
            requests=len(users),
            invariant=True,
            origin=origin,
        )
    )
    print(t, p, name, len(out), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
