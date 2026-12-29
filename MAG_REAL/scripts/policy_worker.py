"""Fit frozen one-slot policies from training action totals only."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bandit_core import from_totals
from worker_guard import restrict
from boot import need


def main():
    request = json.loads(sys.stdin.buffer.readline())
    print(json.dumps({"mode": restrict(request["deny"])}), flush=True)
    for line in sys.stdin.buffer:
        row = json.loads(line)
        x = np.asarray(row["x"], dtype=float)
        method = request["method"]
        args = request["params"]
        need(
            set(args)
            == {
                "UniformPolicy": set(),
                "GreedyPolicy": set(),
                "SoftmaxPolicy": {"temperature"},
                "LinUCB": {"alpha"},
            }[method],
            "POLICY_CONFIG",
        )
        pi, mean = from_totals(method, x, np.asarray(row["counts"]), np.asarray(row["hits"]), **args)
        print(json.dumps(dict(pi=pi.tolist(), mean=mean.tolist()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
