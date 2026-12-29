"""R01 validation block. No test inputs, thresholds or release approval here."""

import math, time
from collections import defaultdict
from pathlib import Path
from executor_core import predict_catalog, digest, need
from r01_event_store import EventRows, streaming_digest


def evaluate(predictions, past, truth, k, stop, *, collect=None, coverage=None, max_bytes=None):
    if isinstance(past, EventRows) or isinstance(truth, EventRows):
        need(isinstance(past, EventRows) and isinstance(truth, EventRows), "R01_MIXED_STORAGE")
        from r01_sql_metrics import evaluate as evaluate_sql
        return evaluate_sql(predictions, past, truth, k, stop,
                            collect=collect, coverage=coverage, max_bytes=max_bytes)
    seen = defaultdict(set)
    users = set()
    items = set()
    for _, u, i, pos in past:
        items.add(i)
        seen[u].add(i)
        if pos:
            users.add(u)
    labels = defaultdict(set)
    counts = dict(nonpositive=0, no_positive_history=0, outside_catalog=0, seen=0, eligible_events=0)
    for _, u, i, pos in truth:
        if not pos:
            counts["nonpositive"] += 1
        elif u not in users:
            counts["no_positive_history"] += 1
        elif i not in items:
            counts["outside_catalog"] += 1
        elif i in seen[u]:
            counts["seen"] += 1
        else:
            counts["eligible_events"] += 1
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
    if coverage is not None:
        coverage.update(counts, past_positive_users=len(users), eligible_users=len(labels),
                        catalog=len(items), eligible_targets=sum(map(len, labels.values())))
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
    def __init__(self, root, events, cut, end, k, signature, *, max_bytes=None, construction_stop=None, task='R01'):
        self.task=task
        construction_stop = (lambda: False) if construction_stop is None else construction_stop
        need(callable(construction_stop), "R01_STOP")
        if construction_stop():
            raise InterruptedError()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        need(cut < end and type(k) == int and k > 0, "WINDOW")
        self.k, self.cut, self.signature, self.max_bytes = k, cut, signature, max_bytes
        if isinstance(events, EventRows):
            need(type(max_bytes) is int and max_bytes > 0, "R01_MEMORY_BUDGET")
            events.validate_window(None, end, stop=construction_stop)
            self.train, self.validation = events.window(None, cut), events.window(cut, end)
            populated = (self.train.counts_for(construction_stop)["events"] > 0
                         and self.validation.counts_for(construction_stop)["events"] > 0)
        else:
            self.train, self.validation = [], []
            for row in events:
                if construction_stop():
                    raise InterruptedError()
                need(row[0] < end and row[3] in [0, 1], "TEST_IN_VALIDATION")
                (self.train if row[0] < cut else self.validation).append(row)
            populated = bool(self.train and self.validation)
        need(populated, "EMPTY_WINDOW")
        self.info = dict(
            split=streaming_digest([cut, end, self.train, self.validation], stop=construction_stop),
            queries=streaming_digest(self.validation, stop=construction_stop),
            pool=streaming_digest(self.train, stop=construction_stop),
            metric="nDCG@" + str(k),
            direction="max",
        )

    def prepare(self, rid, stop):
        if stop():
            raise InterruptedError()
        return dict(self.info)

    def validate_trial_set(self, rid, key, grid, split, stop):
        need(key[0] == self.task and split == self.info and grid, "WRONG_BLOCK")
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
                max_bytes=self.max_bytes, read_stop=stop,
            )
            coverage = {}
            metrics = evaluate(pred, self.train, self.validation, self.k, stop,
                               coverage=coverage, max_bytes=self.max_bytes)
            trials.append(
                dict(
                    config=config,
                    status="OK",
                    value=metrics["ndcg"],
                    seconds=time.monotonic() - start,
                    metrics=metrics, coverage=coverage,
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
