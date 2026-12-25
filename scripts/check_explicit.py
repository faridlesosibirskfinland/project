"""Static task component test. Hide all repeated pair ratings and aspects together."""

import sys, os, math, json, tempfile, itertools
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
sys.path[:0] = [str(Path(p).resolve()) for p in ("MAG_REAL/scripts", "checked/scripts")]
from explicit_core import split, predict, classic, T, np
from adapters import explicit
from study_metrics import rating

T.set_num_threads(1)
plan = json.load(open("checked/scope.json"))["cells"]
rows = []
for p in ("ML100", "ML1", "ML20", "CI", "EP", "DP", "TR", "YM", "OT"):
    if p == "CI":
        d = explicit(Path(sys.argv[1]) / "data/verified52/CI", p)
    else:
        with np.load(f"data/samples/{p}.npz", allow_pickle=False) as pack:
            d = dict(pack)
    t = next(
        c["task"]
        for c in plan
        if c["dataset"] == p and c["task"] in ("X01", "X02", "X03", "X04")
    )
    if "pairs" in d:
        pairs = d["pairs"]
        side = d["side"]
    else:
        u, i = np.nonzero(d["mask"])
        pairs = np.column_stack([u, i, d["R"][u, i]])
        side = np.empty((len(i), 0))
    a = split(t, pairs, side)
    sets = [{tuple(pairs[j, :2]) for j in q.keys} for q, y in a]
    assert sum(map(len, sets)) == len(set.union(*sets))
    assert sum(len(q.keys) for q, y in a) == len(pairs)
    idx = list(a[1][0].keys + a[2][0].keys)
    rev = pairs.copy()
    rev[idx, 2] += 1
    extra = side.copy()
    if t == "X04":
        extra[idx] += 1
    b = split(t, rev, extra)
    train, y = a[0]
    other, y2 = b[0]
    assert np.array_equal(y, y2)
    for (q, z), (q2, z2) in zip(a, b):
        assert q.keys == q2.keys and np.array_equal(q.features, q2.features)
        assert all(np.array_equal(q.context[k], q2.context[k]) for k in q.context)
    for c in plan:
        if c["task"] != t or c["dataset"] != p:
            continue
        name = c["method"]
        if name in ("CoClustering", "NMF", "BPMF", "GC-MC", "TrustSVD", "SocialMF"):
            continue
        for (q, z), (q2, z2) in zip(a[1:], b[1:]):
            assert np.all(z != z2)
            v = predict(name, train, y, q)
            w = predict(name, other, y2, q2)
            assert v.shape == (len(z), 5 if name in ("IndNeuMF", "MONeuMF") else 1)
            assert np.isfinite(v).all() and np.array_equal(v, w)
            for j in range(v.shape[1]):
                metrics = rating(z[:, j], v[:, j])
                err = (v[:, j] - z[:, j]).tolist()
                assert math.isclose(
                    metrics["rmse"],
                    math.sqrt(math.fsum(e * e for e in err) / len(err)),
                    abs_tol=1.0e-12,
                )
                assert math.isclose(
                    metrics["mae"], math.fsum(map(abs, err)) / len(err), abs_tol=1.0e-12
                )
        tested = False
        if name in (
            "BiasedMF",
            "SVD++",
            "ContextFM",
            "IndNeuMF",
            "MONeuMF",
            "NeuCMFi",
        ) and not any(r["method"] == name and r["resume"] for r in rows):
            with tempfile.TemporaryDirectory() as tmp:
                f = Path(tmp) / "checkpoint"
                ctr = itertools.count()
                try:
                    predict(name, train, y, q, location=f, stop=lambda: next(ctr) > 1)
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("cancel")
                assert Path(str(f) + ".0").exists()
                assert np.array_equal(v, predict(name, train, y, q, location=f))
                tested = True
        rows.append(
            dict(
                task=t,
                profile=p,
                method=name,
                resume=tested,
                parts=[len(q.keys) for q, z in a],
                pairs=list(map(len, sets)),
                columns=v.shape[1],
                invariant=True,
            )
        )
    print(t, p, len(rows), flush=True)
Path(sys.argv[2]).write_text(json.dumps(rows, indent=2) + "\n")
