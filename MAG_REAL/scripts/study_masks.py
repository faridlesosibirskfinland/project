"""Owner-approved partitions. Ties are never split. Input order is not random state."""

import math
import numpy as np
from boot import need


def temporal(values):
    times = np.asarray(values)
    need(
        times.ndim == 1 and len(times) >= 3 and times.dtype.kind in "iuf" and np.isfinite(times).all(),
        "TIME_REQUIRED",
    )
    ordered = np.sort(times)
    a, b = ordered[len(times) * 8 // 10], ordered[len(times) * 9 // 10]
    labels = np.searchsorted([a, b], times, side="right")
    need(set(labels) == {0, 1, 2}, "EMPTY_TIME_WINDOW")
    return labels, dict(cuts=[a.item(), b.item()], counts=np.bincount(labels).tolist())


def assignments(count, provider=False):
    """Permute canonical distinct keys once. Retain supplier test on KGAT."""
    need(type(count) is int and count >= 10, "INSUFFICIENT_LINKS")
    order = np.random.Generator(np.random.PCG64(17)).permutation(count)
    labels = np.zeros(count, dtype=np.uint8)
    if provider:
        labels[order[count * 8 // 9 :]] = 1
    else:
        labels[order[count * 8 // 10 :]] = 1
        labels[order[count * 9 // 10 :]] = 2
    return labels


def whole(keys):
    keys = list(keys)
    unique = sorted(set(keys))
    lookup = dict(zip(unique, assignments(len(unique)), strict=True))
    return np.array([lookup[k] for k in keys], dtype=np.uint8)


def basket(items, identity):
    from thesis import digest

    ordered = sorted(set(items))
    need(len(ordered) >= 2 and identity is not None, "BASKET_SIZE_OR_ID")
    seed = int(digest([17, identity])[:32], 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    hidden = {ordered[i] for i in rng.choice(len(ordered), len(ordered) // 2, replace=False)}
    return sorted(set(ordered) - hidden), sorted(hidden)


def next_groups(rows):
    """Return user, time, strictly earlier item groups and the simultaneous targets."""
    by_user = {}
    for user, item, t in rows:
        need(type(t) in (float, int) and math.isfinite(t), "TIME_REQUIRED")
        by_user.setdefault(user, {}).setdefault(t, set()).add(item)
    for user, groups in sorted(by_user.items()):
        history = []
        for t, items in sorted(groups.items()):
            group = tuple(sorted(items))
            if history:
                yield user, t, tuple(history), group
            history.append(group)
