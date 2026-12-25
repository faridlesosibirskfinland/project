"""Common lists, censored candidates, constraints and group aggregation."""

import math
import numpy as np
from boot import need
from graph_core import norm


def evaluate_list(order, catalog, truth, k, genres, tail):
    truth = set(truth)
    need(
        k > 0
        and truth.issubset(catalog)
        and len(set(order)) == len(order)
        and set(order).issubset(catalog),
        "LIST",
    )
    ids = np.asarray(order[:k], dtype=int)
    gain = sum(1 / math.log2(j + 2) for j, i in enumerate(ids) if i in truth)
    ideal = sum(1 / math.log2(j + 2) for j in range(min(k, len(truth))))
    z = norm(genres[ids])
    dist = 1 - z @ z.T
    return dict(
        ndcg=gain / ideal if ideal else None,
        diversity=float(dist[np.triu_indices(len(ids), 1)].mean())
        if len(ids) > 1
        else None,
        tail_count=int(tail[ids].sum()),
    )


def rerank(name, shortlist, score, genres, history, tail, k=10, weight=0.7):
    need(
        name in ("OriginalOrder", "LongTail-xQuAD", "MMR")
        and len(set(shortlist)) == len(shortlist)
        and k > 0
        and 0 <= weight <= 1,
        "PARAMS",
    )
    if name == "OriginalOrder" or not len(shortlist):
        return list(shortlist[:k])
    features = norm(genres)
    remaining = list(shortlist)
    chosen = []
    z = score / max(1.0e-12, score[remaining].max())
    share = (history @ tail + 1) / (history.sum() + 2)
    while remaining and len(chosen) < k:
        if name == "MMR":
            bonus = (
                -(features[remaining] @ features[chosen].T).max(1)
                if chosen
                else np.zeros(len(remaining))
            )
        else:
            bonus = [
                (share if tail[i] else 1 - share)
                * 0.5 ** sum(tail[i] == tail[j] for j in chosen)
                for i in remaining
            ]
        value = weight * z[remaining] + (1 - weight) * np.asarray(bonus)
        chosen.append(remaining.pop(int(value.argmax())))
    return chosen


def group(name, members, scores):
    need(
        np.isin(members, [0, 1]).all()
        and members.any(1).all()
        and np.isfinite(scores).all(),
        "GROUP",
    )
    if name == "MeanGroup":
        return (members @ scores) / members.sum(1, keepdims=True)
    need(name == "LeastMisery", "METHOD")
    return np.stack([scores[g > 0].min(0) for g in members])


def constraints(name, pop, cost, budget, k=10):
    need(name in ("MostPopular", "FeasiblePop", "RuleFilter") and k > 0, "RULES")
    valid = (cost[None, :] > 0) & (cost[None, :] <= budget[:, None])
    result = []
    for mask in valid:
        ids = np.arange(len(cost)) if name == "MostPopular" else np.flatnonzero(mask)
        if name != "RuleFilter":
            ids = ids[np.argsort(-pop[ids], kind="stable")]
        ids = ids[:k]
        result.append((ids, int((~mask[ids]).sum()) if mask.any() else None))
    return valid, result
