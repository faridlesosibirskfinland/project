"""Fit basket co-occurrence statistics on complete orders received through a pipe."""

from array import array
import json
from pathlib import Path
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boot import need
from worker_guard import restrict


def estimator(train, method, params, memory):
    from functools import lru_cache

    matrix = train.tocsc()
    counts = matrix.sum(axis=0).A1
    n, m = matrix.shape
    need(n and m and np.all(counts > 0) and np.all(matrix.data == 1), "BASKET_MATRIX")
    need(method in ("MostPopular", "ItemKNN", "Apriori-Lift", "CoVisit"), "BASKET_MODEL")
    need(set(params) == ({"k"} if method == "ItemKNN" else set()), "BASKET_PARAMS")
    if params:
        need(type(params["k"]) == int and params["k"] > 0, "BASKET_K")

    @lru_cache(maxsize=min(m, memory // (64 * m + 1024)))
    def weights(j):
        # Only one row of X'X at a time. Cache sparse non-zeros.
        row = (matrix[:, j].T @ matrix).toarray()[0]
        row[j] = 0
        if method == "Apriori-Lift":
            row *= n / (counts[j] * counts)
        if method == "ItemKNN":
            row /= np.sqrt(counts[j] * counts)
            idx = np.argsort(-row, kind="stable")[: params["k"]]
        else:
            idx = np.flatnonzero(row)
        return idx, row[idx]

    def predict(visible):
        need(
            len(visible) == len(set(visible)) and all(type(j) == int and 0 <= j < m for j in visible),
            "BASKET_QUERY",
        )
        if method == "MostPopular":
            result = counts.copy()
        else:
            result = np.zeros(m)
            for j in visible:
                idx, values = weights(j)
                result[idx] += values
        result[visible] = -np.inf
        k = min(10, m - len(visible))
        if not k:
            return []
        cutoff = np.partition(result, m - k)[m - k]
        above = np.flatnonzero(result > cutoff)
        tie = np.flatnonzero(result == cutoff)[: k - len(above)]
        ids = np.concatenate([above, tie])
        return ids[np.lexsort((ids, -result[ids]))].tolist()

    return predict


def main():
    request = json.loads(sys.stdin.buffer.readline())
    mode = restrict(request["deny"])
    print(json.dumps(dict(mode=mode)), flush=True)
    offsets = array("q", [0])
    items = array("i")
    m = request["items"]
    budget = request["bytes"]
    scorer = None
    for line in sys.stdin.buffer:
        row = json.loads(line)
        if row["action"] == "batch":
            need(scorer is None, "BASKET_PHASE")
            for ids in row["train"]:
                need(ids and len(set(ids)) == len(ids) and all(0 <= i < m for i in ids), "BASKET_TRAIN")
                items.extend(ids)
                offsets.append(len(items))
            need(48 * (len(items) + len(offsets)) + 128 * m <= budget // 2, "BASKET_MEMORY")
            reply = len(offsets) - 1
        elif row["action"] == "fit":
            need(scorer is None, "BASKET_REFIT")
            data = sparse.csr_matrix(
                (np.ones(len(items)), np.asarray(items), np.asarray(offsets)), shape=(len(offsets) - 1, m)
            )
            scorer = estimator(data, request["method"], request["params"], budget // 2)
            reply = len(items)
        else:
            need(scorer and row["action"] == "predict", "BASKET_PHASE")
            reply = [scorer(ids) for ids in row["queries"]]
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
