"""Recompute binary top-K metrics from exported demo lists."""

import collections, csv, io, json, math, sys, zipfile

with zipfile.ZipFile(sys.argv[1]) as z:
    assert z.testzip() is None

    def rows(name):
        return csv.DictReader(
            io.TextIOWrapper(z.open(name + ".csv"), encoding="utf-8-sig")
        )

    groups = collections.defaultdict(list)
    for r in rows("per_query"):
        a, b = [json.loads(r[k]) for k in ("relevant_ids", "top_ids")]
        assert len(set(b)) == len(b) == int(r["k"])
        hits = [int(x in a) for x in b]
        dcg = lambda h: sum(v / math.log2(i + 2) for i, v in enumerate(h))
        vals = (
            dcg(hits) / dcg([1] * min(len(a), len(b))),
            sum(hits) / len(a),
            max(hits),
        )
        assert all(
            abs(v - float(r[k])) < 1e-12
            for v, k in zip(vals, ["ndcg", "recall", "hit"])
        )
        groups[r["step"], r["method"]].append(vals)
    print("DEMO", len(groups), sum(map(len, groups.values())))
    assert len(groups) == 180
    for r in rows("metrics"):
        a = groups.pop((r["step"], r["method"]))
        assert len(a) == int(r["queries"]) == 128
        for k, v in zip(["ndcg", "recall", "hr"], zip(*a)):
            assert abs(sum(v) / len(v) - float(r[k])) < 1e-12
    assert not groups
    print("PASS nDCG Recall HR")
