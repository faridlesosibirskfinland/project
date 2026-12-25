import os, sys, json, math
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
import numpy as np
from list_core import group, constraints, rerank, evaluate_list
from graph_core import score
from ranking_core import top
from study_metrics import ranking

out = []


def data(p):
    with np.load("data/samples/" + p + ".npz", allow_pickle=False) as pack:
        return dict(pack)


d = data("UR")
for name in ("MostPopular", "FeasiblePop", "RuleFilter"):
    pop = d["mask"].sum(0)
    valid, results = constraints(name, pop, d["cost"], d["budget"])
    for u, (ids, count) in enumerate(results):
        assert len(set(ids)) == len(ids)
        if name != "MostPopular":
            assert count in (0, None) and len(ids) == min(
                10, sum(0 < c <= d["budget"][u] for c in d["cost"])
            )
        elif count is not None:
            assert count == sum(c > d["budget"][u] for c in d["cost"][ids])
    out.append(
        dict(
            task="R13",
            profile="UR",
            method=name,
            empty=int((~valid.any(1)).sum()),
            check="RULE_ONLY",
        )
    )
d = data("WE")
z = score("ItemKNN", d["individual"])
z = z / np.maximum(z.sum(1, keepdims=True), 1.0e-14)
for name in ("MeanGroup", "LeastMisery"):
    a = group(name, d["members"], z)
    assert np.allclose(a, group(name, d["members"][:, ::-1], z[::-1]))
    for g, v in zip(d["members"], a):
        expected = (np.mean if name == "MeanGroup" else np.min)(z[g > 0], axis=0)
        np.testing.assert_allclose(v, expected, rtol=0, atol=1.0e-12)
    out.append(
        dict(task="R18", profile="WE", method=name, groups=len(a), check="MEMBER_ORDER")
    )
assert (
    evaluate_list([0], {0, 1}, {0, 1}, 10, np.eye(2), np.array([1, 0]))["ndcg"] < 0.62
)
for p in ("ML1", "ML20"):
    d = data(p)
    mask = d["mask"] > 0
    hold = mask & (
        d["last"] == np.where(mask, d["last"], -np.inf).max(1, keepdims=True)
    )
    seen = mask & ~hold
    x = (seen & (d["R"] >= 4)).astype(float)
    scores = score("ItemKNN", x)
    pop = x.sum(0)
    tail = (pop > 0) & (pop <= np.median(pop[pop > 0]))
    for name in ("OriginalOrder", "LongTail-xQuAD", "MMR"):
        cases = 0
        for u, s in enumerate(scores):
            pool = seen.any(0) & ~seen[u]
            shortlist = top(s, np.flatnonzero(~pool), 100)
            ids = rerank(name, shortlist, s, d["V"], x[u], tail)
            assert len(ids) == min(len(shortlist), 10) and set(ids) <= set(shortlist)
            assert rerank(name, shortlist, s, d["V"], x[u], tail, weight=1) == list(
                shortlist[:10]
            )
            truth = np.flatnonzero(pool & hold[u] & (d["R"][u] >= 4))
            v = evaluate_list(ids, set(np.flatnonzero(pool)), truth, 10, d["V"], tail)
            if len(truth):
                full = np.array(
                    list(ids) + sorted(set(np.flatnonzero(pool)) - set(ids))
                )
                ref = ranking(full, -np.arange(len(full)), truth, 10)
                assert abs(v["ndcg"] - ref["ndcg"]) < 1.0e-12
                cases += 1
        assert cases
        out.append(
            dict(task="R21", profile=p, method=name, check="FULL_IDCG", requests=cases)
        )
print("PASS", len(out), "R13 R18 R21")
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
