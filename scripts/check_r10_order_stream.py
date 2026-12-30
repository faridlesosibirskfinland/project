"""End-to-end artificial orders. No runtime, real training or final labels."""

import sqlite3
from contextlib import closing
from study_inventory import digest
from r11_study import orders
from r10_order_stream import prefix, item_knn
from r10_evaluation import evaluate
from r10_history import METHODS
from prefix_core import Prefix, score
import numpy as np


def go():
    return False


def rejected(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError


def check(profile, future):
    rng = np.random.default_rng(42)
    rows = []
    for j in range(100):
        for i in rng.choice(40, 8, replace=False):
            rows.append((j // 2, "u" + str(j % 9), str(j), str(i) if j < 80 else future))
            rows.append(rows[-1])
    with closing(sqlite3.connect(":memory:")) as db:
        stats = orders(db, profile, rows, go)
        cuts = stats["cuts"]
        rejected(lambda: prefix(db, "IC", 1, cuts, stop=go))
        users, items, source = prefix(db, profile, 1, cuts, stop=go)
        records = list(source)
        assert len(records) == 80 and future not in items and len(items) == 40
        assert all(t < cuts[0] and len(basket) == 8 for t, u, o, basket in records)
        _, catalog, other = prefix(db, profile, 2, cuts, stop=go)
        assert len(list(other)) == 90 and future in catalog
        db.execute("UPDATE orders SET fold=0 WHERE t>=?", (cuts[0],))
        rejected(lambda: prefix(db, profile, 1, cuts, stop=go))
    matrix = np.zeros((80, 40))
    q = np.zeros((9, 40))
    for j, (_, u, _, basket) in enumerate(records):
        matrix[j, basket] = 1
        q[u, basket] += 1
    data = Prefix(matrix, q, None, None, None, None)
    ids = list(range(9))
    priority = list(reversed(range(40)))
    outputs = []
    for k in (3, 15):
        hist, predict = item_knn(iter(records), cuts[0], k=k, budget=2**24, stop=go)
        pred, receipt = predict(ids, priority)
        dense = score("ItemKNN", data, k)
        for u, rank in pred:
            assert rank == sorted(priority, key=lambda z: -dense[u, z])[:10]
        rows = {"ItemKNN": pred}
        seals = {"ItemKNN": receipt}
        for method in METHODS:
            rows[method], seals[method] = hist.predict(method, ids, priority, stop=go)
        report = evaluate(
            rows,
            seals,
            [*METHODS, "ItemKNN"],
            hist.identity,
            hist.histories,
            priority,
            lambda: {u: [u, 100] for u in ids},
        )
        assert all(len(v) == 9 and all(r["unknown_share"] == 0.5 for r in v) for v in report.values())
        outputs.append(digest([rows, seals]))
    assert len(set(outputs)) == 2
    rejected(lambda: item_knn(records, cuts[0], k=3, budget=2000, stop=go))
    return outputs


for profile in ("OR", "TF"):
    assert check(profile, "ZZ") == check(profile, "000")
    print(
        "PASS",
        profile,
        "chronological masks, future-only ID invariance, no intra-order duplicates, sparse ItemKNN vs dense and four sealed methods",
    )
