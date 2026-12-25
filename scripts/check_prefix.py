import os, sys, json
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path[:0] = [str(Path(p).resolve()) for p in ("MAG_REAL/scripts", "checked/scripts")]
from prefix_core import sessions, baskets, score, np
from adapters import orders
from ranking_core import top
from study_metrics import ranking

plan = json.load(open("checked/scope.json"))["cells"]
out = []
for t in ("R07", "R08", "R09", "R12", "R10", "R11"):
    for p in sorted({c["dataset"] for c in plan if c["task"] == t}):
        if p == "IC":
            d = orders(Path(sys.argv[1]) / "data/verified52/IC")
        else:
            with np.load(f"data/samples/{p}.npz", allow_pickle=False) as pack:
                d = dict(pack)
        if t not in ("R10", "R11"):
            seq, clock = d["seq"].copy(), d["clock"]
            m = d["mask"].shape[1]
            a, y = sessions(seq, clock, m)
            for u in range(0, len(seq), 4):
                valid = seq[u] >= 0
                if valid.any():
                    mask = valid & (clock[u] == clock[u, valid].max())
                    seq[u, mask] = (seq[u, mask] + 1) % m
            b, changed = sessions(seq, clock, m)
            assert not np.array_equal(y, changed)
        else:
            a, y = baskets(t, d["orders"])
            b, changed = baskets(t, d["orders"])
            assert not (y.astype(bool) & ~a.eligible & a.train.any(0)).any()
            if t == "R11":
                assert not (a.query * y).any()
                assert np.array_equal(
                    a.query + y, d["orders"][:, -1][d["orders"][:, -1].sum(1) >= 2]
                )
            else:
                altered = d["orders"].copy()
                altered[:, -1] = np.roll(altered[:, -1], 1, axis=1)
                b, changed = baskets(t, altered)
                assert not np.array_equal(changed, y)
        assert all(np.array_equal(v, vars(b)[k]) for k, v in vars(a).items())
        for c in plan:
            name = c["method"]
            if (c["task"], c["dataset"]) != (t, p) or name not in (
                "MostPopular",
                "ItemKNN",
                "Markov-1",
                "SKNN",
                "V-SKNN",
                "PersonalFreq",
                "LastBasket",
                "TIFU-KNN",
                "CoVisit",
                "Apriori-Lift",
            ):
                continue
            s = score(name, a)
            assert (
                s.shape == y.shape
                and np.isfinite(s).all()
                and np.array_equal(s, score(name, b))
            )
            if name == "CoVisit":
                assert np.array_equal(
                    s, (a.query @ a.train.T) @ a.train - a.query * a.train.sum(0)
                )
            if name == "MostPopular":
                assert np.array_equal(s[0], np.count_nonzero(a.train, axis=0))
            reached = 0
            for u, row in enumerate(s):
                ids = np.flatnonzero(a.eligible[u])
                truth = ids[y[u, ids] > 0]
                rr = ranking(ids, row[ids], truth, 20 if t == "R09" else 10)
                if rr is not None:
                    reached += 1
            out.append(
                dict(
                    task=t,
                    profile=p,
                    method=name,
                    requests=len(y),
                    reachable=reached,
                    check="MASK_REBUILD" if t == "R11" else "HIDDEN_CHANGE",
                )
            )
        print(t, p, len(out), reached, len(y), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n")
