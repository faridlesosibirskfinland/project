"""R10 components for absolute-time histories. No future order, file path or target input."""

import hashlib
from collections import Counter

from boot import need
from thesis import digest

METHODS = ("MostPopular", "PersonalFreq", "LastBasket")


def fit(orders, cut, *, budget, stop):
    """Consume complete baskets sorted by (timestamp, customer, order). Keys are integer ordinals."""
    need(type(cut) is int and type(budget) is int and 0 < budget <= 8 * 2**30, "R10_LIMITS")
    population = Counter()
    histories, latest, visited = {}, {}, set()
    sha = hashlib.sha256()
    previous = None
    entries = 0
    for timestamp, user, order, items in orders:
        if stop():
            raise InterruptedError
        key = timestamp, user, order
        need(all(type(v) is int for v in key) and timestamp < cut and user >= 0 and order >= 0, "R10_PAST")
        need(previous is None or previous < key, "R10_ORDER")
        need((user, order) not in visited, "R10_PARTIAL_ORDER")
        need(
            type(items) in (tuple, list) and items and all(type(v) is int and v >= 0 for v in items),
            "R10_ITEMS",
        )
        # Count all item occurrences (including duplicate lines) for a conservative allocation guard.
        entries += 1 + len(items)
        need(entries * 1024 <= budget, "R10_MEMORY")
        previous = key
        visited.add((user, order))
        unique = sorted(set(items))
        sha.update(bytes.fromhex(digest([key, unique])))
        population.update(unique)
        histories.setdefault(user, Counter()).update(unique)
        tied = user in latest and latest[user][0] == timestamp
        latest[user] = (timestamp, None if tied else unique)
    need(population, "R10_EMPTY")
    return History(digest([cut, sha.hexdigest()]), population, histories, latest)


class History:
    def __init__(self, identity, population, histories, latest):
        self.identity, self.population, self.histories, self.latest = identity, population, histories, latest

    def predict(self, method, users, priority, *, stop):
        """Priority must be supplied by the coordinator. No inferred intra-order order or fallback."""
        need(method in METHODS, "R10_METHOD")
        need(
            type(users) is list
            and users
            and all(type(u) is int for u in users)
            and users == sorted(set(users))
            and set(users) <= self.histories.keys(),
            "R10_QUERIES",
        )
        need(
            type(priority) is list
            and all(type(i) is int for i in priority)
            and len(priority) == len(self.population)
            and set(priority) == self.population.keys(),
            "R10_PRIORITY",
        )
        axis = {item: idx for idx, item in enumerate(priority)}

        def rank(values):
            # All nonzero scores precede the remaining zero scores. Repeats remain eligible.
            head = sorted(values, key=lambda i: (-values[i], axis[i]))[:10]
            if len(head) < 10:
                for i in priority:
                    if i not in values:
                        head.append(i)
                        if len(head) == 10:
                            break
            return head

        common = rank(self.population) if method == "MostPopular" else None
        rows = []
        for u in users:
            if stop():
                raise InterruptedError
            if method == "MostPopular":
                items = common.copy()
            elif method == "PersonalFreq":
                items = rank(self.histories[u])
            else:
                last = self.latest[u][1]
                need(last is not None, "R10_SIMULTANEOUS_ORDERS")
                items = rank(Counter(last))
            rows.append([u, items])
        binding = digest([self.identity, users, priority])
        return rows, {"method": method, "binding": binding, "sha256": digest([binding, method, rows])}
