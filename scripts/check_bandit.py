"""Training fragment only. Exercise support, independent action probabilities and DR."""

import numpy as np, sys, json, zipfile, csv, io, math, hashlib
from pathlib import Path

sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
from bandit_core import freeze, evaluate

source = Path("data/mag_verified_cache/OB.zip")
with zipfile.ZipFile(source) as z:

    def reader(name):
        return csv.DictReader(
            io.TextIOWrapper(
                z.open("open_bandit_dataset/random/men/" + name + ".csv"),
                encoding="utf8",
            )
        )

    items = sorted(reader("item_context"), key=lambda x: int(x["item_id"]))
    n = len(items)
    assert [int(r["item_id"]) for r in items] == list(range(n))
    cols = [np.ones((n, 1)), np.array([[float(r["item_feature_0"])] for r in items])]
    for k in range(1, 4):
        _, codes = np.unique(
            [r[f"item_feature_{k}"] for r in items], return_inverse=True
        )
        cols.append(np.eye(1 + max(codes))[codes])
    x = np.column_stack(cols)
    rows = []
    for row in reader("men"):
        if row["position"] == "1":
            rows.append(
                (
                    row["timestamp"],
                    int(row["item_id"]),
                    int(row["click"]),
                    float(row["propensity_score"]),
                )
            )
            if len(rows) >= 30000:
                break
rows.sort(key=lambda t: t[0])
clock, a, y, p = map(np.asarray, zip(*rows))
cut = int(np.searchsorted(clock, clock[len(rows) * 2 // 3]))
assert clock[cut - 1] < clock[cut] and np.max(np.abs(p - 1 / n)) < 1.0e-12
assert set(a[:cut]) == set(a[cut:]) == set(range(n))
out = []
for name in ["UniformPolicy", "SoftmaxPolicy", "GreedyPolicy", "LinUCB"]:
    pi, mean = freeze(name, x, a[:cut], y[:cut])
    hidden = y.copy()
    hidden[cut:] = 1 - hidden[cut:]
    pi2, mu2 = freeze(name, x, a[:cut], hidden[:cut])
    assert np.array_equal(pi, pi2) and np.array_equal(mean, mu2)
    if name == "LinUCB":
        f = x[a[:cut]]
        mat = np.linalg.inv(np.eye(f.shape[1]) + f.T @ f)
        scores = [v @ mat @ f.T @ y[:cut] + 0.3 * math.sqrt(v @ mat @ v) for v in x]
        assert pi[np.argmax(scores)] == 1
    aa = a[cut:]
    rr = y[cut:]
    pp = p[cut:]
    z = evaluate(pi, mean, aa, rr, pp)
    by = np.array([(aa == j).sum() for j in range(n)])
    hits = np.array([rr[aa == j].sum() for j in range(n)])
    ref = dict(
        ips=n * (pi @ hits) / len(rr),
        snips=(pi @ hits) / (pi @ by),
        ess=(pi @ by) ** 2 / (pi**2 @ by),
        dr=pi @ (mean + n * (hits - by * mean) / len(rr)),
    )
    assert all(math.isclose(z[k], ref[k], rel_tol=1.0e-11, abs_tol=1.0e-12) for k in z)
    try:
        evaluate(pi, mean, aa, rr, pp * 0.5)
    except RuntimeError:
        pass
    else:
        raise AssertionError("propensity")
    out.append(
        dict(
            profile="OB",
            task="X07",
            method=name,
            actions=n,
            train=cut,
            held=len(rr),
            checks=list(z),
            invariant=True,
        )
    )
    print(name, "PASS", n, cut, len(rr))
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
