import os, sys, io, json, zipfile, itertools, collections
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = [str(Path("MAG_REAL/scripts").resolve())]
from target_core import dialogue, mention_scores, weighted_mf, np
from ranking_core import fit
from explicit_core import split, classic

root = Path("data/mag_verified_cache")
out = []
for p in ("CO", "Y3"):
    if p == "CO":
        with zipfile.ZipFile(root / "CO.zip") as z:
            r = np.loadtxt(z.open("coat/train.ascii"))
            weights = np.loadtxt(z.open("coat/propensities.ascii"))
        u, i = np.nonzero(r)
        values = r[u, i]
        prob = weights[u, i]
    else:
        raw = np.loadtxt(
            Path(sys.argv[1])
            / "data/verified52/Y3/ydata-ymusic-rating-study-v1_0-train.txt",
            max_rows=4000,
        )
        _, u = np.unique(raw[:, 0], return_inverse=True)
        _, i = np.unique(raw[:, 1], return_inverse=True)
        values = raw[:, 2]
        prob = np.minimum(1, (np.bincount(i)[i] + 1) / (len(np.unique(u)) + 2))
    shape = (max(u) + 1, max(i) + 1)
    (train, y), (q, _), _ = split("X06", np.column_stack([u, i, values]), [])
    ref = classic("Bias", train, y, q)
    assert np.isfinite(ref).all()
    out.append(dict(profile=p, task="X06", method="Bias", check="TRAIN_ONLY"))
    for name, w in [("MF-Naive", np.ones_like(prob)), ("IPS-MF", prob)]:
        a, b, loss = weighted_mf(shape, u, i, values, w, 77)
        assert np.isfinite(loss).all() and (np.diff(loss) <= 1.0e-9).all()
        residual = (a[u] * b[i]).sum(1) - values
        for j in np.unique(i)[:20]:
            mask = i == j
            grad = a[u[mask]].T @ (residual[mask] / w[mask]) / len(i) + 0.01 * b[j]
            assert np.max(np.abs(grad)) < 1.0e-9
        out.append(
            dict(profile=p, task="X06", method=name, check="NORMAL_EQUATION_ONLY")
        )
    print(p, "train only", len(values))
with zipfile.ZipFile(root / "TM.zip") as z:
    edges = [
        tuple(map(int, r.split()))
        for r in itertools.islice(z.open("MBGCN-main/Tmall/train.txt"), 5000)
    ]
us = sorted(set(u for u, i in edges))[:128]
items = [
    k for k, _ in collections.Counter(i for u, i in edges if u in us).most_common(160)
]
pairs = set(edges)
x = np.array([[(u, i) in pairs for i in items] for u in us], float)
for name in ["MostPopular", "BPR-MF"]:
    model = fit(name, x)
    assert np.isfinite(np.stack([model(u) for u in range(len(x))])).all()
    out.append(
        dict(profile="TM", task="R16", method=name, check="PURCHASE_ONLY_NO_TIMESTAMPS")
    )
with (
    zipfile.ZipFile(root / "RD.zip") as outer,
    zipfile.ZipFile(io.BytesIO(outer.read("website-data/redial_dataset.zip"))) as z,
):
    samples = []
    used = set()
    for line in itertools.islice(z.open("train_data.jsonl"), 2000):
        r = json.loads(line)
        rec = dialogue(r)
        if rec is None:
            continue
        assert r["conversationId"] not in used
        used.add(r["conversationId"])
        part = dict(r)
        part["messages"] = []
        for msg in r["messages"]:
            part["messages"].append(msg)
            if msg["messageId"] == rec[2]:
                break
        assert dialogue(part) == rec and not set(rec[0]) & set(rec[1])
        samples.append(rec)
        if len(samples) == 400:
            break
assert len(samples) == 400
vocab = sorted({item for a, b, _ in samples[:300] for item in a + b})


def encode(seq):
    return np.array([[item in s for item in vocab] for s in seq], float)


a = encode([r[0] for r in samples[:300]])
b = encode([r[1] for r in samples[:300]])
q = encode([r[0] for r in samples[300:]])
for name in ["MostPopular", "MentionKNN"]:
    pred = mention_scores(a, b, q, name)
    assert np.isfinite(pred).all() and np.allclose(
        pred, mention_scores(a, b, q[::-1], name)[::-1]
    )
    out.append(
        dict(
            profile="RD",
            task="R19",
            method=name,
            check="SUGGESTED_RESPONDENT_PREFIX",
            requests=len(q),
        )
    )
print("PASS", len(out))
Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n")
