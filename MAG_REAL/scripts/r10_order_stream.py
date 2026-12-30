"""Absolute-time R10 controls. Trusted R11 order index -> anonymous past-only baskets."""

from itertools import groupby
from boot import need


def prefix(db, profile, fold, cuts, *, stop):
    need(profile in ("OR", "TF") and fold in (1, 2) and len(cuts) == 2 and cuts[0] < cuts[1], "R10_CLOCK")
    cut = cuts[fold - 1]
    # The input database stays on the trusted side. Ordinals use pre-cut records exclusively.
    need(
        db.execute(
            "SELECT COUNT(*) FROM orders WHERE (t<?)!=(fold<?) OR t IS NULL OR fold IS NULL", (cut, fold)
        ).fetchone()
        == (0,),
        "R10_FOLD",
    )

    def axis(query):
        return {key: i for i, (key,) in enumerate(db.execute(query, (cut,)))}

    users = axis("SELECT DISTINCT client FROM orders WHERE t<? ORDER BY client")
    items = axis("SELECT DISTINCT item FROM orders JOIN items ON oid=id WHERE t<? ORDER BY item")
    need(users and items, "R10_EMPTY")

    def rows():
        query = """SELECT o.t, o.client, o.name, i.item FROM orders o LEFT JOIN items i ON i.oid=o.id
                 WHERE o.t<? ORDER BY o.t,o.client,o.name,i.item"""
        for order, ((stamp, user, _), group) in enumerate(
            groupby(db.execute(query, (cut,)), key=lambda row: row[:3])
        ):
            if stop():
                raise InterruptedError
            basket = []
            for row in group:
                need(row[3] in items, "R10_INCOMPLETE_ORDER")
                basket.append(items[row[3]])
            yield stamp, users[user], order, basket

    return users, items, rows()


def item_knn(baskets, cut, *, k, budget, stop):
    """Cosine between product columns of the binary order matrix. No repeat exclusion."""
    from array import array
    import numpy as np
    from scipy import sparse
    from r10_history import fit
    from thesis import digest

    need(type(k) is int and k > 0 and type(budget) is int and 0 < budget <= 8 * 2**30, "R10_K")
    indices = array("i")
    offsets = array("q", [0])

    def consume():
        for row in baskets:
            yield row
            indices.extend(sorted(set(row[-1])))
            offsets.append(len(indices))

    history = fit(consume(), cut, budget=budget // 2, stop=stop)
    m = len(history.population)
    need(set(history.population) == set(range(m)), "R10_ORDINALS")
    need(128 * (len(indices) + len(offsets) + m) + 64 * m * min(k, m) <= budget // 2, "R10_GRAPH_BUDGET")
    x = sparse.csr_matrix(
        (np.ones(len(indices)), np.asarray(indices), np.asarray(offsets)), shape=(len(offsets) - 1, m)
    )
    matrix = x.T.tocsr()
    matrix.data *= np.repeat(1 / np.sqrt(np.diff(matrix.indptr)), np.diff(matrix.indptr))
    inverse = matrix.T.tocsr()
    neighbours = []
    for i in range(m):
        if stop():
            raise InterruptedError
        row = matrix[i] @ inverse
        order = np.lexsort((row.indices, -row.data))
        ids = order[row.indices[order] != i][:k]
        neighbours.append((row.indices[ids], row.data[ids]))

    def predict(users, priority):
        need(
            type(users) is list
            and users
            and users == sorted(set(users))
            and all(type(u) is int and u in history.histories for u in users)
            and type(priority) is list
            and len(priority) == m
            and all(type(i) is int for i in priority)
            and set(priority) == set(history.population),
            "R10_DOMAIN",
        )
        ids = np.asarray(priority)
        results = []
        for u in users:
            if stop():
                raise InterruptedError
            values = np.zeros(m)
            for item, freq in sorted(history.histories[u].items()):
                targets, weights = neighbours[item]
                values[targets] += freq * weights
            rank = ids[np.argsort(-values[ids], kind="stable")[:10]]
            results.append([u, rank.tolist()])
        binding = digest([history.identity, users, priority])
        return results, dict(method="ItemKNN", binding=binding, sha256=digest([binding, "ItemKNN", results]))

    return history, predict
