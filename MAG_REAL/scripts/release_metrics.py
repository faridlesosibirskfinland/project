"""Trusted independent R01 evaluator. No imports from a model or fit worker."""

from collections import defaultdict
import json
import math
import numpy as np
from boot import need, sha
from thesis import digest
from study_metrics import paired


def read_rows(root, pin, stop):
    path = root / pin["path"]
    need(path.resolve() == path and sha(path) == pin["sha256"], "INPUT_CHANGED")
    rows = np.empty((pin["rows"], 4), dtype="<i4")
    with path.open("rb") as stream:
        for index, line in enumerate(stream):
            if index % 8192 == 0 and stop():
                raise InterruptedError
            rows[index] = json.loads(line)
    need(index + 1 == len(rows) and sha(path) == pin["sha256"], "INCOMPLETE_INPUT")
    return rows


def view(past, cut):
    history = past[past[:, 0] < cut]
    # ML1 parser emits decimal strings. Keep the project's canonical string order.
    users = sorted(np.unique(history[history[:, 3] == 1, 1]).tolist(), key=str)
    items = sorted(np.unique(history[:, 2]).tolist(), key=str)
    need(users and items and min(users + items) > 0 and max(users + items) < 100000, "ML1_AXIS")

    def index(values):
        axis = np.full(max(values) + 1, -1, dtype="<i4")
        axis[values] = np.arange(len(values))
        return axis

    ua, ia = index(users), index(items)
    rows = history[history[:, 1] < len(ua), 1:].copy()
    rows[:, 0] = ua[rows[:, 0]]
    rows = rows[rows[:, 0] >= 0]
    rows[:, 1] = ia[rows[:, 1]]
    seen = [set() for _ in users]
    for u, i, _ in rows.tolist():
        seen[u].add(i)
    return dict(users=users, items=items, seen=seen, train=rows.tobytes(), cut=cut)


def check_ranks(view, ranks):
    m = len(view["items"])
    need(type(ranks) is list and len(ranks) == len(view["users"]), "INCOMPLETE_PREDICTIONS")
    for seen, row in zip(view["seen"], ranks):
        need(
            type(row) is list
            and len(row) == len(set(row)) == min(10, m - len(seen))
            and all(type(i) is int and 0 <= i < m and i not in seen for i in row),
            "INVALID_TOP10",
        )


def targets(view, events, end, expected):
    users = {v: k for k, v in enumerate(view["users"])}
    items = {v: k for k, v in enumerate(view["items"])}
    excluded = dict(no_positive_history=0, outside_catalog=0, seen=0, nonpositive=0)
    labels = defaultdict(set)
    for t, u, i, p in events.tolist():
        need(view["cut"] <= t < end, "TARGET_WINDOW")
        if not p:
            excluded["nonpositive"] += 1
        elif u not in users:
            excluded["no_positive_history"] += 1
        elif i not in items:
            excluded["outside_catalog"] += 1
        elif items[i] in view["seen"][users[u]]:
            excluded["seen"] += 1
        else:
            labels[users[u]].add(items[i])
    n = sum(map(len, labels.values()))
    need(len(labels) == expected["eligible"] > 0 and n == expected["pairs"], "POPULATION_CHANGED")
    return labels, dict(
        train_users=len(users),
        catalog=len(items),
        eligible_users=len(labels),
        eligible_targets=n,
        events=len(events),
        excluded=excluded,
        query_sha256=digest(sorted(labels)),
    )


def evaluate(view, ranks, labels):
    check_ranks(view, ranks)
    ndcg, recall = {}, []
    for u, truth in labels.items():
        discounts = [1 / math.log2(i + 2) for i in range(10)]
        hits = [i for i, v in enumerate(ranks[u]) if v in truth]
        ndcg[u] = sum(discounts[i] for i in hits) / sum(discounts[: len(truth)])
        recall.append(len(hits) / len(truth))
    return {"nDCG@10": float(np.mean(list(ndcg.values()))), "Recall@10": float(np.mean(recall))}, ndcg


def contrasts(values, analysis, stop):
    means = {}
    for method, seeds in values.items():
        first = seeds[0]
        need(all(s.keys() == first.keys() for s in seeds), "INCOMPLETE_PAIRS")
        means[method] = {u: sum(s[u] for s in seeds) / len(seeds) for u in first}
    return {
        m: paired(
            means[m],
            means[analysis["baseline"]],
            analysis["seed"],
            analysis["draws"],
            analysis["alpha"],
            stop=stop,
        )
        for m in analysis["contrasts"]
    }
