#!/usr/bin/env python3
"""Focused synthetic EASE storage-layout probe; does not edit production code."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
import uuid


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-site", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    ranking_path = root / "MAG_REAL/scripts/ranking_core.py"
    worker_path = root / "scripts/pilot_workload.py"
    original_hashes = {str(p.relative_to(root)): sha(p) for p in (ranking_path, worker_path)}
    started = utc()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "4"
    sys.path.insert(0, str(args.isolated_site.resolve()))
    sys.path.insert(0, str(root / "MAG_REAL/scripts"))
    import numpy as np
    import scipy
    from scipy import sparse
    import ranking_core as ranking

    assert np.__version__ == "2.2.6", np.__version__
    assert scipy.__version__ == "1.15.3", scipy.__version__
    csr_source = inspect.getsource(sparse.csr_matrix._matmul_multivector)
    assert "other.ravel()" in csr_source
    print("PURPOSE: EASE C/F layout copying and exact score equivalence")
    print("START_UTC:", started)
    print("NUMPY:", np.__version__, "SCIPY:", scipy.__version__, "PYTHON:", sys.version.split()[0])
    print("THREADS_REQUESTED: 4; synthetic Linux measurement, not Windows acceptance")
    print("CSR_MATMUL_SOURCE:")
    print(csr_source)

    def closure_weights(fn):
        cells = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))
        return cells["x"], cells["w"]

    rng = np.random.default_rng(20261228)
    small = sparse.csr_matrix(rng.random((32, 36)) < 0.3, dtype=float)
    score_small = ranking.fit("EASE", small, reg=0.1, max_bytes=8 * 2**20)
    fitted_small, w_small = closure_weights(score_small)
    c_small = np.ascontiguousarray(w_small)
    raw_small = small.toarray()
    reference_columns = []
    for j in range(raw_small.shape[1]):
        a = np.delete(raw_small, j, axis=1)
        coefficients = np.linalg.lstsq(
            np.vstack([a, np.sqrt(0.1) * np.eye(raw_small.shape[1] - 1)]),
            np.r_[raw_small[:, j], np.zeros(raw_small.shape[1] - 1)],
            rcond=None,
        )[0]
        reference_columns.append(a @ coefficients)
    reference = np.stack(reference_columns, axis=1)
    originals = np.stack([score_small(u) for u in range(small.shape[0])])
    candidates = np.stack([(fitted_small[u] @ c_small)[0] for u in range(small.shape[0])])
    exact = bool(np.array_equal(originals, candidates))
    rank_exact = all(np.array_equal(ranking.top(originals[u], small[u].indices, 10),
                                   ranking.top(candidates[u], small[u].indices, 10))
                     for u in range(small.shape[0]))
    error = float(np.max(np.abs(candidates - reference)))
    assert exact and rank_exact and error < 1e-9
    numerical = {
        "shape": list(small.shape), "nnz": small.nnz,
        "reg": 0.1, "score_array_equal": exact, "top10_array_equal": rank_exact,
        "independent_ridge_reference_max_abs_error": error,
        "reference_contract": "per-target ridge excluding target column, same as Q6 EASE contract",
        "score_sha256_before": hashlib.sha256(originals.astype("<f8").tobytes()).hexdigest(),
        "score_sha256_after": hashlib.sha256(candidates.astype("<f8").tobytes()).hexdigest(),
    }
    print("NUMERICAL:", json.dumps(numerical, sort_keys=True))

    cases = []
    for m in (512, 1024, 2048):
        n = 128
        indices = [np.sort(rng.choice(m, size=32, replace=False)) for _ in range(n)]
        x = sparse.csr_matrix((np.ones(n * 32), np.concatenate(indices),
                               np.arange(0, (n + 1) * 32, 32)), shape=(n, m))
        fitted_at = time.perf_counter()
        score = ranking.fit("EASE", x, reg=0.1, max_bytes=512 * 2**20)
        fit_seconds = time.perf_counter() - fitted_at
        fitted, weights = closure_weights(score)
        converted_at = time.perf_counter()
        row_major = np.ascontiguousarray(weights)
        conversion_seconds = time.perf_counter() - converted_at
        assert weights.flags.f_contiguous and not weights.flags.c_contiguous
        assert row_major.flags.c_contiguous
        assert np.array_equal(weights, row_major)
        for u in range(32):
            a, b = score(u), (fitted[u] @ row_major)[0]
            assert np.array_equal(a, b)
            assert np.array_equal(ranking.top(a, x[u].indices, 10),
                                  ranking.top(b, x[u].indices, 10))
        peaks = {}
        for label, w in (("original_F", weights), ("candidate_C", row_major)):
            row = fitted[0]
            tracemalloc.start()
            row @ w
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peaks[label] = peak
        timings = {"original_F": [], "candidate_C": []}
        for trial in range(6):
            order = [("original_F", weights), ("candidate_C", row_major)]
            if trial % 2:
                order.reverse()
            for label, w in order:
                start = time.perf_counter()
                for u in range(16):
                    (fitted[u] @ w)[0]
                timings[label].append((time.perf_counter() - start) / 16)
        median_f = statistics.median(timings["original_F"])
        median_c = statistics.median(timings["candidate_C"])
        assert peaks["original_F"] >= weights.nbytes
        assert peaks["candidate_C"] < weights.nbytes // 4
        result = {
            "shape": [n, m], "nnz_per_row": 32,
            "fit_seconds": fit_seconds,
            "weights_bytes": weights.nbytes,
            "original_F_contiguous": bool(weights.flags.f_contiguous),
            "original_C_contiguous": bool(weights.flags.c_contiguous),
            "original_ravel_shares_memory": bool(np.shares_memory(weights, weights.ravel())),
            "candidate_C_contiguous": bool(row_major.flags.c_contiguous),
            "candidate_ravel_shares_memory": bool(np.shares_memory(row_major, row_major.ravel())),
            "single_conversion_seconds": conversion_seconds,
            "score_and_top10_array_equal_all_checked_32_users": True,
            "single_multiply_tracemalloc_peak_bytes": peaks,
            "per_request_seconds_6_trials_16_requests": timings,
            "original_median_request_seconds": median_f,
            "candidate_median_request_seconds": median_c,
            "local_median_speed_ratio": median_f / median_c,
        }
        print("CASE:", json.dumps(result, sort_keys=True))
        cases.append(result)
        del weights, row_major, fitted, score
    final_hashes = {str(p.relative_to(root)): sha(p) for p in (ranking_path, worker_path)}
    assert original_hashes == final_hashes
    report = {
        "schema": "MAG_EASE_LAYOUT_PROBE_1", "status": "PASS", "exit": 0,
        "started_utc": started, "finished_utc": utc(),
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                    "scipy": scipy.__version__, "platform": sys.platform,
                    "threads_requested": 4},
        "production_sha256_before_after_unchanged": original_hashes,
        "source_excerpt_csr_matmul_multivector": csr_source,
        "source_file_csr_sha256": sha(inspect.getsourcefile(sparse.csr_matrix)),
        "numerical": numerical, "synthetic_performance": cases,
        "scope": "Focused Linux reproduction with student NumPy/SciPy versions; native Windows verification still required",
        "suggested_change": "w = np.ascontiguousarray(w) once after np.fill_diagonal(w, 0), before score closure",
        "semantics": "No formula, request count, split, regularization, tie order or job budget changes",
    }
    filename = f"ease_layout_probe_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}.json"
    output = root / "logs" / filename
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print("REPORT:", output.relative_to(root))
    print("FINISH_UTC:", report["finished_utc"])
    print("STATUS: PASS EXIT: 0")


if __name__ == "__main__":
    main()
