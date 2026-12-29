"""Trusted R01 Online Retail II preparation and evaluation. No model imports."""

from collections import defaultdict
import json
import numpy as np
from boot import need, sha
from thesis import digest
from release_metrics import check_ranks, evaluate, contrasts


def read_rows(root, pin, stop):
    path = root / pin["path"]
    need(path.resolve() == path and sha(path) == pin["sha256"], "INPUT_CHANGED")
    rows = np.empty((pin["rows"], 4), dtype=object)
    count = 0
    with path.open("rb") as stream:
        for count, line in enumerate(stream, 1):
            if count % 4096 == 1 and stop():
                raise InterruptedError
            t, u, i, p = json.loads(line)
            need(
                type(t) is int
                and type(u) is str
                and u.isdigit()
                and type(i) is str
                and i
                and i[0].isdigit()
                and p == 1,
                "PURCHASE_ROW",
            )
            rows[count - 1] = (t, u, i, p)
    need(count == len(rows) > 0 and sha(path) == pin["sha256"], "INCOMPLETE_INPUT")
    return rows


def view(past, cut):
    # Stock codes can be alphanumeric, with significant leading zeroes.
    history = past[past[:, 0] < cut]
    users = sorted(set(history[:, 1]))
    items = sorted(set(history[:, 2]))
    need(users and items and max(len(users), len(items)) < 2**31, "RETAIL_AXIS")
    ui = {v: k for k, v in enumerate(users)}
    ii = {v: k for k, v in enumerate(items)}
    seen = [set() for _ in users]
    for _, u, i, _ in history:
        seen[ui[u]].add(ii[i])
    n = sum(map(len, seen))
    train = np.empty((n, 3), dtype="<i4")
    offset = 0
    for u, ids in enumerate(seen):
        end = offset + len(ids)
        train[offset:end, 0] = u
        train[offset:end, 1] = sorted(ids)
        train[offset:end, 2] = 1
        offset = end
    return dict(users=users, items=items, seen=seen, train=train.tobytes(), cut=cut)


def targets(view, events, end, expected):
    users = {v: k for k, v in enumerate(view["users"])}
    items = {v: k for k, v in enumerate(view["items"])}
    pairs = set()
    for t, u, i, p in events:
        need(view["cut"] <= t < end and p == 1, "TARGET_WINDOW")
        pairs.add((u, i))
    labels = defaultdict(set)
    excluded = dict(no_history=0, outside=0, seen=0)
    for u, i in sorted(pairs):
        if u not in users:
            excluded["no_history"] += 1
        elif i not in items:
            excluded["outside"] += 1
        elif items[i] in view["seen"][users[u]]:
            excluded["seen"] += 1
        else:
            labels[users[u]].add(items[i])
    coverage = dict(
        train_users=len(users),
        catalog=len(items),
        eligible_users=len(labels),
        eligible_targets=sum(map(len, labels.values())),
        events=len(events),
        pairs=len(pairs),
        excluded=excluded,
    )
    need(coverage == expected and labels, "POPULATION_CHANGED")
    return labels, dict(coverage, query_sha256=digest(sorted(labels)))
