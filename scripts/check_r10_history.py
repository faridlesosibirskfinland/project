"""Synthetic comparisons only. The tie priority here is explicitly a fixture."""

from study_inventory import digest  # isort: skip
import math
from copy import deepcopy

from r10_evaluation import evaluate
from r10_history import METHODS, fit


def go():
    return False


def reject(fn, reason):
    try:
        fn()
    except RuntimeError as err:
        assert str(err) == reason
    else:
        raise AssertionError(reason)


def train(rows, budget=2**20):
    return fit(rows, 4, budget=budget, stop=go)


orders = [(1, 1, 1, [3, 2, 2]), (1, 2, 1, list(range(12))), (2, 1, 2, [2, 11]), (3, 3, 1, [5])]
priority = list(range(12))
users = [1, 2, 3]
seen = {1: {2, 3, 11}, 2: set(priority), 3: {5}}
past = train(orders)
assert past.identity == train([(1, 1, 1, [2, 3])] + orders[1:]).identity


def predict(history, m):
    return history.predict(m, users, priority, stop=go)


rows, receipts = {}, {}
for method in METHODS:
    rows[method], receipts[method] = predict(past, method)
    for user, rank in rows[method]:
        baskets = [set(v) for _, u, _, v in orders if user == u or method == "MostPopular"]
        if method == "LastBasket":
            baskets = baskets[-1:]
        oracle = sorted(priority, key=lambda i: -sum(i in b for b in baskets))[:10]
        assert oracle == rank
calls = []


def truth():
    calls.append(1)
    return {1: [2, 2, 10, 90], 2: [0], 3: [93, 94]}


def grade(pred, logs):
    return evaluate(pred, logs, METHODS, past.identity, seen, priority, truth)


bad = deepcopy(rows)
bad["PersonalFreq"][0][1].reverse()
reject(lambda: grade(bad, receipts), "R10_SEAL")
bad["PersonalFreq"][0][1][0] = 2
bad_logs = deepcopy(receipts)
bad_logs["PersonalFreq"]["sha256"] = digest(
    [receipts["PersonalFreq"]["binding"], "PersonalFreq", bad["PersonalFreq"]]
)
reject(lambda: grade(bad, bad_logs), "R10_RANKS")
reject(lambda: grade({}, receipts), "R10_INCOMPLETE")
assert calls == []
scores = grade(rows, receipts)
assert calls == [1]
a, b, c = scores["PersonalFreq"]
assert (
    a["size"] == 3
    and a["recall"] == 1 / 3
    and a["reachable_recall"] == 1 / 2
    and a["repeat_recall"] == 1
    and a["new_recall"] == 0
    and a["unknown_share"] == 1 / 3
)
assert math.isclose(a["ndcg"], 1 / (1 + 1 / math.log2(3) + 0.5))
assert b["new_recall"] is None and c["reachable_recall"] is None and c["repeat_recall"] is None
reject(lambda: train(orders + [(4, 1, 3, [4])]), "R10_PAST")
reject(lambda: train(orders + [(3, 3, 1, [4])]), "R10_ORDER")
reject(lambda: train(orders + [(3, 3, 2, [4]), (3, 4, 1, [5]), (3, 4, 1, [2])]), "R10_ORDER")
reject(lambda: train(orders + [(3, 3, 2, [4]), (3, 3, 3, [5])], 100), "R10_MEMORY")
reject(lambda: train(orders[:2] + [(2, 1, 1, [2])]), "R10_PARTIAL_ORDER")
reject(lambda: predict(train(orders + [(3, 3, 2, [1])]), "LastBasket"), "R10_SIMULTANEOUS_ORDERS")
reject(lambda: past.predict("MostPopular", users, priority[:-1], stop=go), "R10_PRIORITY")
print(
    "PASS R10 MostPopular, PersonalFreq, LastBasket vs full sort. Repeats, new items, unknowns, duplicates, zero denominators, ties, binding, tamper, early truth, allocation guard. Synthetic controls only."
)
