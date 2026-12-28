#!/usr/bin/env python3
"""Focused EASE storage-layout regression using only small synthetic arrays.

Run from the project root: python scripts/check_ease_layout.py
Optional --isolated-site DIR selects a separately installed NumPy/SciPy pair.
This check changes no scientific parameter, dataset, queue or job budget.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import tracemalloc
from unittest.mock import patch
import uuid


ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def check(args):
    # Keep environment selection before the first NumPy/SciPy import.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if args.isolated_site is not None:
        require(args.isolated_site.is_dir(), "isolated site directory missing")
        sys.path.insert(0, str(args.isolated_site.resolve()))
    sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
    import numpy as np
    import scipy
    from scipy import sparse
    import ranking_core as ranking

    runtime = {"python": sys.version.split()[0], "numpy": np.__version__,
               "scipy": scipy.__version__, "platform": sys.platform,
               "threads_requested": 1}
    hashes = {p: sha(ROOT / p) for p in
              ("MAG_REAL/scripts/ranking_core.py", "scripts/pilot_workload.py")}
    rng = np.random.default_rng(20261228)
    dense = (rng.random((32, 36)) < 0.3).astype(float)
    dense[-1, :] = 0  # Empty history produces ties and deterministic Top-10.
    dense[:, 1] = dense[:, 0]  # Regularization must handle dependent columns.
    x = sparse.csr_matrix(dense)
    reg = 0.1

    # Independent Q6-style oracle: solve ridge separately for every target.
    columns = []
    for target in range(dense.shape[1]):
        design = np.delete(dense, target, axis=1)
        coef = np.linalg.lstsq(
            np.vstack([design, np.sqrt(reg) * np.eye(design.shape[1])]),
            np.r_[dense[:, target], np.zeros(design.shape[1])], rcond=None,
        )[0]
        columns.append(design @ coef)
    oracle = np.stack(columns, axis=1)

    def byte_equal(a, b):
        return (a.shape == b.shape and a.dtype == b.dtype
                and a.tobytes(order="C") == b.tobytes(order="C"))

    def fit_case(matrix, layout, reference=None):
        real_solve = ranking.solve
        capture = {}

        def controlled_solve(a, b, **kwargs):
            require(kwargs == {"assume_a": "pos"}, "EASE solver contract changed")
            result = real_solve(a, b, **kwargs)
            if layout in ("F", "C"):
                result = np.array(result, order=layout, copy=True)
            capture["returned"] = result
            capture["inverse"] = result.copy(order="K")
            capture["solver_C"] = bool(result.flags.c_contiguous)
            capture["solver_F"] = bool(result.flags.f_contiguous)
            return result

        original_data = matrix.toarray().tobytes()
        with patch.object(ranking, "solve", side_effect=controlled_solve) as mocked:
            score = ranking.fit("EASE", matrix, reg=reg, max_bytes=64 * 2**20)
        require(mocked.call_count == 1, "unexpected solver calls")
        require(matrix.toarray().tobytes() == original_data, "fit changed its input")
        closure = dict(zip(score.__code__.co_freevars,
                           (c.cell_contents for c in score.__closure__)))
        weights, fitted = closure["w"], closure["x"]
        require(weights.flags.c_contiguous, "EASE closure must retain C-order weights")
        require(np.shares_memory(weights, weights.ravel()), "request flatten copies weights")
        if layout == "C":
            require(np.shares_memory(weights, capture["returned"]),
                    "already-C solver output was copied unnecessarily")

        # Former formula, before the layout fix, on exactly the same inverse.
        old_weights = capture["inverse"]
        old_weights /= -np.diag(old_weights).copy()
        np.fill_diagonal(old_weights, 0)
        require(byte_equal(weights, old_weights), "layout changed weight bits")
        actual = []
        for user in range(matrix.shape[0]):
            before, after = (fitted[user] @ old_weights)[0], score(user)
            require(byte_equal(before, after), "layout changed score bits")
            require(byte_equal(ranking.top(before, matrix[user].indices, 10),
                               ranking.top(after, matrix[user].indices, 10)),
                    "layout changed Top-10")
            actual.append(after)
        actual = np.stack(actual)
        error = None
        if reference is not None:
            error = float(np.max(np.abs(actual - reference)))
            require(error < 1e-9, "independent ridge reference mismatch")
            require(np.array_equal(ranking.top(actual[-1], matrix[-1].indices, 10),
                                   np.arange(10)), "stable empty-history ties changed")
        summary = {"shape": list(matrix.shape), "solver_layout_requested": layout,
                   "solver_C": capture["solver_C"], "solver_F": capture["solver_F"],
                   "closure_C": True, "weights_bitwise_equal": True,
                   "all_users_scores_and_top10_bitwise_equal": True,
                   "score_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
                   "independent_ridge_max_abs_error": error}
        return summary, score, fitted, old_weights, weights

    cases = []
    for layout in ("native", "F", "C"):
        summary, *_ = fit_case(x, layout, oracle)
        cases.append(summary)
        print("LAYOUT_CASE: PASS", json.dumps(summary, sort_keys=True))

    # Force the old SciPy layout even when the host uses newer SciPy.
    m, n = 512, 32
    indices = np.concatenate([np.sort(rng.choice(m, 24, replace=False)) for _ in range(n)])
    allocation_matrix = sparse.csr_matrix(
        (np.ones(len(indices)), indices, np.arange(0, (n + 1) * 24, 24)), shape=(n, m))
    summary, score, fitted, old_weights, weights = fit_case(allocation_matrix, "F")
    cases.append(summary)
    peaks = {}
    for label, fn in (("old_F", lambda: (fitted[0] @ old_weights)[0]),
                      ("fixed_C", lambda: score(0))):
        fn()
        tracemalloc.start()
        try:
            fn()
            _, peaks[label] = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    require(peaks["fixed_C"] < weights.nbytes // 4,
            "single request allocated a substantial fraction of full weight matrix")
    allocation = {"weights_bytes": weights.nbytes,
                  "single_predict_traced_peak_bytes": peaks,
                  "C_ravel_shares_memory": True,
                  "F_ravel_shares_memory": bool(np.shares_memory(old_weights, old_weights.ravel())),
                  "scope": "temporary allocations, not whole-process RSS"}
    require(not allocation["F_ravel_shares_memory"], "forced-F fixture lost layout")
    print("REQUEST_ALLOCATION: PASS", json.dumps(allocation, sort_keys=True))
    require(hashes == {p: sha(ROOT / p) for p in hashes}, "production changed during check")
    return {"runtime": runtime, "implementation_sha256": hashes,
            "cases": cases, "allocation": allocation,
            "native_windows_acceptance": "PENDING"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-site", type=Path)
    args = parser.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    path = ROOT / "logs" / ("ease_layout_check_" + stamp + ".log")
    report_path = path.with_suffix(".json")
    report = {"purpose": "EASE storage layout, exact scores, ridge oracle and request allocations",
              "scope": "COMPONENT_ONLY_SYNTHETIC", "scientific_admission": "UNCHANGED_PENDING",
              "start_utc": datetime.now(timezone.utc).isoformat()}
    code = 1
    with path.open("x", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print("PURPOSE:", report["purpose"])
            print("START_UTC:", report["start_utc"])
            print("LOG:", path.relative_to(ROOT))
            try:
                report["checks"] = check(args)
                report["status"], code = "PASS", 0
            except Exception as exc:
                report["status"] = "FAIL"
                report["error"] = type(exc).__name__ + ": " + str(exc)
                traceback.print_exc()
            finally:
                report["finish_utc"] = datetime.now(timezone.utc).isoformat()
                report["exit_code"] = code
                with report_path.open("x", encoding="utf-8") as output:
                    json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
                    output.write("\n")
                print("FINISH_UTC:", report["finish_utc"])
                print("STATUS:", report["status"], "EXIT:", code)
                print("SEND_LOG:", path.relative_to(ROOT))
                print("REPORT:", report_path.relative_to(ROOT))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
