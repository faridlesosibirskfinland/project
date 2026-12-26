"""R01 validation block. No test inputs, thresholds or release approval here."""

import math, time
from collections import defaultdict
from pathlib import Path
from executor_core import predict_catalog, digest, need


def evaluate(predictions, past, truth, k, stop, *, collect=None):
    seen = defaultdict(set)
    users = set()
    items = set()
    for _, u, i, pos in past:
        items.add(i)
        seen[u].add(i)
        if pos:
            users.add(u)
    labels = defaultdict(set)
    for _, u, i, pos in truth:
        if pos and u in users and i in items and i not in seen[u]:
            labels[u].add(i)
    need(labels and [u for u, _ in predictions] == sorted(users), "R01_USERS")
    result = []
    for u, rank in predictions:
        if stop():
            raise InterruptedError()
        need(
            len(rank) == len(set(rank)) == min(k, len(items) - len(seen[u]))
            and set(rank) <= items
            and not seen[u].intersection(rank),
            "R01_CATALOG",
        )
        if u not in labels:
            continue
        relevant = labels[u]
        hits = [j for j, i in enumerate(rank, 2) if i in relevant]
        dcg = math.fsum(1 / math.log2(j) for j in hits)
        ideal = math.fsum(1 / math.log2(j + 2) for j in range(min(k, len(relevant))))
        result.append([u, dcg / ideal, len(hits) / len(relevant)])
    if collect is not None:
        collect.extend(result)
    return dict(
        ndcg=math.fsum(r[1] for r in result) / len(result),
        recall=math.fsum(r[2] for r in result) / len(result),
        eligible=len(result),
        excluded=len(users) - len(result),
        paired_sha=digest(result),
    )


class R01Validation:
    def __init__(self, root, events, cut, end, k, signature):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        need(cut < end and type(k) == int and k > 0, "WINDOW")
        self.k, self.cut, self.signature = k, cut, signature
        self.train, self.validation = [], []
        for row in events:
            need(row[0] < end and row[3] in [0, 1], "TEST_IN_VALIDATION")
            (self.train if row[0] < cut else self.validation).append(row)
        need(self.train and self.validation, "EMPTY_WINDOW")
        self.info = dict(
            split=digest([cut, end, self.train, self.validation]),
            queries=digest(self.validation),
            pool=digest(self.train),
            metric="nDCG@" + str(k),
            direction="max",
        )

    def prepare(self, rid, stop):
        if stop():
            raise InterruptedError()
        return dict(self.info)

    def validate_trial_set(self, rid, key, grid, split, stop):
        need(key[0] == "R01" and split == self.info and grid, "WRONG_BLOCK")
        trials = []
        for config, params in grid.items():
            if stop():
                raise InterruptedError()
            name = digest([rid, key, split, config, params, self.signature])
            start = time.monotonic()
            pred = predict_catalog(
                self.root / (name + ".sqlite"),
                self.train,
                self.cut,
                key[2],
                params,
                self.k,
                stop,
            )
            metrics = evaluate(pred, self.train, self.validation, self.k, stop)
            trials.append(
                dict(
                    config=config,
                    status="OK",
                    value=metrics["ndcg"],
                    seconds=time.monotonic() - start,
                    metrics=metrics,
                    params_sha=digest(params),
                )
            )
        return dict(
            key=key,
            phase="validation",
            code=self.signature,
            configs=list(grid),
            trials=trials,
            **split,
        )
