"""MovieLens full-history evaluator with bounded numeric indices and all-rating exclusion."""

import numpy as np
from collections import defaultdict
from boot import need
from thesis import digest
from release_metrics import read_rows, check_ranks, evaluate, contrasts


def view(past, cut):
    history = past[past[:, 0] < cut, 1:].copy()
    need(len(history) and history[:, :2].min() > 0 and history[:, :2].max() < 1_000_000, "MOVIE_IDS")
    users = sorted(np.unique(history[history[:, 2] == 1, 0]).tolist(), key=str)
    items = sorted(np.unique(history[:, 1]).tolist(), key=str)
    need(users and items, "EMPTY_DOMAIN")
    for j, axis in enumerate((users, items)):
        ids = np.full(int(history[:, j].max()) + 1, -1, dtype="<i4")
        ids[axis] = np.arange(len(axis))
        history[:, j] = ids[history[:, j]]
    rows = history[history[:, 0] >= 0]
    del history
    # A packed set of coordinates avoids Python dictionaries per historical rating.
    pairs = rows[:, 0].astype(np.int64) * len(items) + rows[:, 1]
    pairs.sort()
    need(np.all(pairs[1:] != pairs[:-1]), "MOVIE_DUPLICATE")
    offsets = np.searchsorted(pairs, np.arange(len(users) + 1, dtype=np.int64) * len(items))
    indices = (pairs % len(items)).astype("<i4")
    seen = [indices[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    return dict(users=users, items=items, seen=seen, train=rows.tobytes(), cut=cut)


def targets(view, events, end, expected):
    users = {v: k for k, v in enumerate(view["users"])}
    items = {v: k for k, v in enumerate(view["items"])}
    labels = defaultdict(set)
    excluded = dict(no_history=0, outside=0, seen=0, nonpositive=0)
    pairs = set()
    for t, u, i, p in events.tolist():
        need(view["cut"] <= t < end and p in (0, 1), "MOVIE_WINDOW")
        if not p:
            excluded["nonpositive"] += 1
            continue
        need((u, i) not in pairs, "REPEATED_RATING")
        pairs.add((u, i))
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
        events=len(events),
        pairs=len(pairs),
        eligible_users=len(labels),
        eligible_targets=sum(map(len, labels.values())),
        excluded=excluded,
    )
    need(labels and coverage == expected, "POPULATION_CHANGED")
    return labels, dict(coverage, query_sha256=digest(sorted(labels)))
