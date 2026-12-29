"""R19 dialogue cut and R23 query alignment and batch-one scoring costs."""

import math
import re
import time
from boot import need
from thesis import digest


def redial(row, catalog):
    """Map numeric ReDial IDs once. No title matching, no annotation used as a model feature."""
    previous = set()
    context = []
    titles = row["movieMentions"]
    recommender = row["respondentWorkerId"]
    need(recommender != row["initiatorWorkerId"], "RD_ROLE")
    for msg in row["messages"]:
        need(msg["senderWorkerId"] in (recommender, row["initiatorWorkerId"]), "RD_ROLE")
        refs = set(re.findall(r"(?<!\w)@(\d+)\b", msg["text"]))
        new = refs - previous
        if new and msg["senderWorkerId"] == recommender:
            # Keep all simultaneous new titles. Never slide forward to find easier mapped labels.
            if not all(k in titles and k in catalog for k in previous | new):
                return {"excluded": "unmapped"}
            if len({catalog[k] for k in previous | new}) != len(previous | new):
                return {"excluded": "ambiguous"}
            suggested = row.get("respondentQuestions") or {}
            feedback = row.get("initiatorQuestions") or {}
            need(isinstance(suggested, dict) and isinstance(feedback, dict), "RD_ANNOTATION")

            def marked(source, field, new=new):
                return sorted(catalog[k] for k in new if source.get(k, {}).get(field) == 1)

            return dict(
                inputs=dict(messages=context, items=sorted(catalog[k] for k in previous)),
                held=dict(
                    cut=msg["messageId"],
                    first_new=sorted(catalog[k] for k in new),
                    annotated_suggestion=marked(suggested, "suggested"),
                    explicit_like=marked(feedback, "liked"),
                ),
            )
        previous.update(refs)
        context.append(dict(recommender=msg["senderWorkerId"] == recommender, text=msg["text"]))
    return {"excluded": "no_new_title"}


def timed_catalog(queries, reference_sha, rank_one, stop, *, clock=time.perf_counter_ns):
    """One already trained model. The same ordered R01 query IDs and exclusions for every scorer."""
    need(
        queries and digest(queries) == reference_sha and len({u for u, _ in queries}) == len(queries),
        "R23_QUERY_SET",
    )

    def score(query):
        if stop():
            raise InterruptedError
        start = clock()
        rank = tuple(rank_one(query))
        elapsed = clock() - start
        need(
            elapsed >= 0
            and 0 < len(rank) <= 10
            and len(set(rank)) == len(rank)
            and not set(rank).intersection(query[1]),
            "R23_RANK",
        )
        return rank, elapsed

    for i in range(100):
        score(queries[i % len(queries)])
    timings = []
    predictions = []
    for run in range(5):
        for j, query in enumerate(queries):
            rank, ns = score(query)
            if run == 0:
                predictions.append([query[0], rank])
            else:
                need(predictions[j][1] == rank, "R23_UNSTABLE")
            timings.append(ns)
    return predictions, dict(
        warmups=100,
        passes=5,
        batch=1,
        n=len(timings),
        p95_ns=sorted(timings)[math.ceil(0.95 * len(timings)) - 1],
        query_sha=reference_sha,
    )
