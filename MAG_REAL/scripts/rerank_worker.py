"""Generate and rerank a common ItemKNN shortlist without labels."""

from array import array
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranking_core import fit, top
from worker_guard import restrict
from boot import need


def jaccard(a, b):
    if not a or not b:
        return None
    return len(a & b) / len(a | b)


def rerank(method, params, pool, scores, genres, tail, preferences):
    if method == "OriginalOrder":
        return pool[:10]
    weight = params["weight"]
    scale = max(max(scores, default=0.0), 1e-12)
    strength = {i: s / scale for i, s in zip(pool, scores, strict=True)}
    chosen = []
    remaining = set(pool)
    for _ in range(min(len(pool), 10)):

        def priority(i):
            if method == "MMR":
                # Missing metadata cannot earn a diversity bonus. Keep
                # similarity maximal if a selected pair is unknown.
                sim = [jaccard(genres[i], genres[j]) for j in chosen]
                novelty = -max((s if s is not None else 1.0 for s in sim), default=0.0)
            else:
                need(method == "LongTail-xQuAD", "R21_METHOD")
                # Binary category membership, xQuAD non-coverage product.
                novelty = (
                    (preferences if i in tail else 1 - preferences)
                    if all((j in tail) != (i in tail) for j in chosen)
                    else 0.0
                )
            return (-(weight * strength[i] + (1 - weight) * novelty), i)

        best = min(remaining, key=priority)
        chosen.append(best)
        remaining.remove(best)
    return chosen


def main():
    request = json.loads(sys.stdin.buffer.readline())
    print(json.dumps(dict(mode=restrict(request["deny"]))), flush=True)
    offsets = array("q", [0])
    items = array("i")
    method = request["method"]
    for raw in sys.stdin.buffer:
        row = json.loads(raw)
        if row["action"] == "batch":
            for ids in row["train"]:
                items.extend(ids)
                offsets.append(len(items))
            reply = len(offsets) - 1
        elif row["action"] == "fit":
            m = row["items"]
            need(
                48 * (len(items) + len(offsets)) + 128 * m * (1 + row["k"]) <= request["bytes"], "R21_MEMORY"
            )
            matrix = sparse.csr_matrix(
                (np.ones(len(items)), np.asarray(items), np.asarray(offsets)), shape=(len(offsets) - 1, m)
            )
            score = fit("ItemKNN", matrix, k=row["k"], max_bytes=request["bytes"])
            counts = matrix.sum(axis=0).A1
            tail = set(range(m)) - set(np.argsort(-counts, kind="stable")[: math.ceil(m / 5)].tolist())
            genres = list(map(set, row["genres"]))
            reply = sorted(tail)
        else:
            need(row["action"] == "predict", "R21_ACTION")
            reply = []
            for user, seen in row["queries"]:
                start = time.perf_counter_ns()
                values = score(user)
                pool = top(values, seen, 100).tolist()
                history = matrix.indices[matrix.indptr[user] : matrix.indptr[user + 1]]
                preference = sum(i in tail for i in history) / len(history)
                middle = time.perf_counter_ns()
                rank = rerank(method, request["params"], pool, values[pool], genres, tail, preference)
                end = time.perf_counter_ns()
                reply.append([pool, rank, end - middle, end - start])
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
