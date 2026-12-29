"""Independent R10 customer-level scores. Verify sealed predictions before requesting labels."""

import math

from boot import need
from thesis import digest


def evaluate(predictions, receipts, methods, history_id, seen, priority, read_targets):
    users = sorted(seen)
    catalog = set(priority)
    need(
        users
        and catalog
        and len(priority) == len(catalog)
        and all(type(i) is int and i >= 0 for i in priority)
        and all(type(u) is int and seen[u] and set(seen[u]) <= catalog for u in users),
        "R10_DOMAIN",
    )
    binding = digest([history_id, users, priority])
    need(
        methods and len(methods) == len(set(methods)) and set(predictions) == set(receipts) == set(methods),
        "R10_INCOMPLETE",
    )
    for m in methods:
        rows = predictions[m]
        need(
            receipts[m] == {"method": m, "binding": binding, "sha256": digest([binding, m, rows])}, "R10_SEAL"
        )
        need(
            [u for u, _ in rows] == users
            and all(
                type(u) is int
                and len(rank) == len(set(rank)) == min(10, len(catalog))
                and all(type(i) is int and i in catalog for i in rank)
                for u, rank in rows
            ),
            "R10_RANKS",
        )
    truth = read_targets()
    need(
        set(truth) == set(users)
        and all(
            type(u) is int and truth[u] and all(type(i) is int and i >= 0 for i in truth[u]) for u in truth
        ),
        "R10_TARGETS",
    )
    result = {m: [] for m in methods}

    def recall(group, hits):
        return len(group & hits) / len(group) if group else None

    def discount(i):
        return 1 / math.log2(i + 2)

    for position, u in enumerate(users):
        all_items = set(truth[u])
        possible = all_items & catalog
        repeat = all_items.intersection(seen[u])
        for method in methods:
            rank = predictions[method][position][1]
            hits = set(rank) & all_items
            dcg = math.fsum(discount(j) for j, i in enumerate(rank) if i in hits)
            ideal = math.fsum(discount(j) for j in range(min(10, len(all_items))))
            result[method].append(
                {
                    "size": len(all_items),
                    "unknown": len(all_items - possible),
                    "unknown_share": len(all_items - possible) / len(all_items),
                    "ndcg": dcg / ideal,
                    "recall": recall(all_items, hits),
                    "reachable_recall": recall(possible, hits),
                    "repeat_recall": recall(repeat, hits),
                    "new_recall": recall(all_items - repeat, hits),
                }
            )
    return result
