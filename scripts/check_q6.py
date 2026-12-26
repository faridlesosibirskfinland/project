"""Numerical cross-check of R01 scorers. Training fragments only. No ranking on holdout."""

import sys, os, zipfile, csv, gzip, datetime as dt, io, itertools, json, collections
from pathlib import Path

for n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[n] = "1"
sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
import numpy as np, torch, openpyxl
from boot import sha, need, read
from ranking_core import prepare, fit

T = torch
T.set_num_threads(1)


def events(p, path):
    if p == "OR":
        with zipfile.ZipFile(path) as z:
            b = openpyxl.load_workbook(
                io.BytesIO(z.read("online_retail_II.xlsx")),
                read_only=True,
                data_only=True,
            )
            try:
                for inv, i, _, qty, t, price, u, _ in b.worksheets[0].iter_rows(
                    min_row=2, values_only=True
                ):
                    if (
                        u
                        and i
                        and t
                        and str(inv).isdigit()
                        and qty > 0
                        and price > 0
                        and str(i)[0].isdigit()
                    ):
                        yield (
                            int((t - dt.datetime(1970, 1, 1)).total_seconds()),
                            str(u),
                            str(i),
                            True,
                        )
            finally:
                b.close()
    elif p == "GO":
        with gzip.open(path, "rt") as f:
            for row in csv.reader(f, delimiter="\t"):
                yield (
                    int(dt.datetime.fromisoformat(row[1]).timestamp()),
                    row[0],
                    row[4],
                    True,
                )
    elif p == "AB":
        with path.open() as f:
            for u, i, v, t in csv.reader(f):
                yield int(t), u, i, float(v) >= 4
    else:
        with (
            zipfile.ZipFile(path) as z,
            z.open("ml-1m/ratings.dat" if p == "ML1" else "ml-20m/ratings.csv") as f,
        ):
            if p == "ML20":
                next(f)
            for line in f:
                u, i, v, t = line.decode().strip().split("::" if p == "ML1" else ",")
                yield int(t), u, i, float(v) >= 4


def reference(name, x):
    n, m = x.shape
    if name == "MostPopular":
        return np.tile(x.sum(0), (n, 1))
    if name in ("UserKNN", "ItemKNN"):
        y = x if name == "UserKNN" else x.T
        w = np.zeros((len(y), len(y)))
        for i, a in enumerate(y):
            for j, b in enumerate(y):
                if i != j and a.any() and b.any():
                    w[i, j] = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        pred = w @ y
        return pred if name == "UserKNN" else pred.T
    if name == "PureSVD":
        u, s, v = np.linalg.svd(x, full_matrices=False)
        need(s[1] - s[2] > 1e-8, "SVD_BOUNDARY")
        return (u[:, :2] * s[:2]) @ v[:2]
    if name == "EASE":
        pred = []
        for j in range(m):
            a = np.delete(x, j, 1)
            coeff = np.linalg.lstsq(
                np.vstack([a, np.sqrt(0.1) * np.eye(m - 1)]),
                np.r_[x[:, j], np.zeros(m - 1)],
                rcond=None,
            )[0]
            pred.append(a @ coeff)
        return np.stack(pred, 1)
    rng = np.random.default_rng(17)
    v = rng.normal(0, 0.1, (m, 2))
    if name == "iALS":

        def solve(y, factors):
            out = []
            for r in y:
                weights = np.sqrt(1 + 10 * r)
                out.append(
                    np.linalg.lstsq(
                        np.vstack(
                            [weights[:, None] * factors, np.sqrt(0.1) * np.eye(2)]
                        ),
                        np.r_[r * weights, 0.0, 0.0],
                        rcond=None,
                    )[0]
                )
            return np.array(out)

        for _ in range(2):
            u = solve(x, v)
            v = solve(x.T, u)
        return u @ v.T
    need(name == "BPR-MF", "NAME")
    u = rng.normal(0, 0.1, (n, 2))
    pairs = [(i, j) for i in range(n) for j in range(m) if x[i, j] and not x[i].all()]
    for _ in range(2):
        for h in rng.permutation(len(pairs)):
            i, j = pairs[h]
            k = rng.integers(m)
            while x[i, k]:
                k = rng.integers(m)
            z = T.tensor(np.stack((u[i], v[j], v[k])), requires_grad=True)
            loss = (
                T.nn.functional.softplus(z[0] @ (z[2] - z[1])) + 0.05 * z.square().sum()
            )
            loss.backward()
            u[i], v[j], v[k] = (z.detach() - 0.01 * z.grad).numpy()
    return u @ v.T


def main():
    output = []
    for p, r in read(Path("MAG_REAL/science/windows.json")).items():
        path = Path("data/mag_verified_cache") / (
            p + dict(AB=".csv", GO=".gz").get(p, ".zip")
        )
        need(sha(path) == r["sha256"], "RAW")
        cut = r["end"] - 60 * 86400
        train = [
            z for z in itertools.islice(events(p, path), 75000) if z[0] < cut and z[3]
        ]
        users = set(
            k for k, _ in collections.Counter(z[1] for z in train).most_common(40)
        )
        items = set(
            k
            for k, _ in collections.Counter(
                z[2] for z in train if z[1] in users
            ).most_common(36)
        )
        rows = [z for z in train if z[1] in users and z[2] in items]
        a, b, s, _ = prepare(rows, cut)
        x = np.zeros(s.shape)
        for t, u, i, y in rows:
            x[a.index(u), b.index(i)] = 1
        need(np.array_equal(s.toarray(), x), "MATRIX")
        for name in [
            "MostPopular",
            "ItemKNN",
            "UserKNN",
            "EASE",
            "PureSVD",
            "iALS",
            "BPR-MF",
        ]:
            scorer = fit(name, s, rank=2, k=max(x.shape))
            got = np.stack([scorer(i) for i in range(len(a))])
            expected = reference(name, x)
            err = float(np.abs(got - expected).max())
            need(
                err < 1e-9 and expected.shape == x.shape and np.isfinite(got).all(),
                "SCORE",
            )
            print(p, name, x.shape, err)
            output.append(
                dict(
                    task="R01",
                    profile=p,
                    method=name,
                    source=r["sha256"],
                    cut=cut,
                    shape=x.shape,
                    positive=int(x.sum()),
                    max_error=err,
                    scope="TRAIN_SCORE_ONLY",
                )
            )
    need(len(output) == 35, "COUNT")
    Path(sys.argv[1]).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
