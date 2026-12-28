"""RecentPop for complete R01 histories with an explicit historical rule.

This implements the project's existing latest-contact quantile rule, not a
fixed-duration event-count window. Each positive user/item pair contributes
once; its timestamp is the latest contact in the supplied training history.
The caller must register the quantile and both rule names explicitly. There are
no time-window defaults, test-label reads or scientific admission changes.
"""
import math

import numpy as np
from scipy import sparse

from boot import need


METHODS = frozenset(("RecentPop",))
DEPENDENCIES = ("numpy", "scipy")
SOURCE_FILES = ("r01_temporal_adapters.py",)
PARAMETERS = {"RecentPop": frozenset(("quantile", "timestamp_rule", "quantile_rule", "max_bytes"))}
RECOVERY_STATUS = "DETERMINISTIC_FULL_FIT_RESTART"


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _stop(stop):
    if stop():
        raise InterruptedError()


def validate_parameters(method, params):
    need(method in METHODS and type(params) is dict, "R01_TEMPORAL_METHOD")
    need(set(params) == PARAMETERS[method], "R01_EXPLICIT_TEMPORAL_PARAMETERS")
    need(_number(params["quantile"]) and 0 <= params["quantile"] <= 1
         and params["timestamp_rule"] == "latest_contact"
         and params["quantile_rule"] == "linear"
         and type(params["max_bytes"]) is int and params["max_bytes"] > 0,
         "R01_TEMPORAL_PARAMETERS")


def _ids(values, expected):
    need(type(values) in (list, tuple) and len(values) == expected and expected > 0,
         "R01_TEMPORAL_IDS")
    need(all(type(v) in (str, int) and v != "" for v in values)
         and len({type(v) for v in values}) == 1
         and len(set(values)) == expected and list(values) == sorted(values),
         "R01_TEMPORAL_IDS")
    return {value: index for index, value in enumerate(values)}


def fit(method, matrix, *, events, users, items, cut, seed, stop, **params):
    """Return complete-catalog score(user), using only rows strictly before cut.

    The memory check estimates adapter workspace before allocation. The caller's
    event container, interpreter and operating-system memory are not a hard-cap
    guarantee. No dense users-by-items array is constructed.
    """
    validate_parameters(method, params)
    need(type(seed) is int and seed >= 0 and callable(stop) and _number(cut),
         "R01_TEMPORAL_SEED_CUT_STOP")
    _stop(stop)
    need(sparse.isspmatrix_csr(matrix) and min(matrix.shape) > 0 and matrix.nnz > 0,
         "R01_TEMPORAL_CSR")
    n, m = map(int, matrix.shape)
    count = int(matrix.nnz)
    csr_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    estimate = 4 * csr_bytes + 52 * count + 8 * (3 * m + n) + 256 * (n + m)
    need(estimate <= params["max_bytes"], "RECENTPOP_MEMORY")
    user_ids, item_ids = _ids(users, n), _ids(items, m)
    need(matrix.dtype.kind in "biuf" and np.isfinite(matrix.data).all()
         and (matrix.data == 1).all(), "R01_TEMPORAL_BINARY")
    x = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    x.sort_indices()
    need(x.has_canonical_format and np.isfinite(x.data).all() and (x.data == 1).all(),
         "R01_TEMPORAL_BINARY")
    times = np.full(count, -np.inf, dtype=np.float64)
    positive_seen = np.zeros(count, dtype=bool)
    catalog_seen = np.zeros(m, dtype=bool)
    records = 0
    for row in events:
        _stop(stop)
        need(type(row) in (list, tuple) and len(row) == 4, "R01_TEMPORAL_EVENT")
        when, user, item, positive = row
        need(_number(when) and when < cut and type(user) in (str, int)
             and type(item) in (str, int) and user != "" and item != ""
             and type(positive) in (bool, int) and positive in (0, 1),
             "R01_TEMPORAL_EVENT")
        need(type(user) is type(users[0]) and type(item) is type(items[0])
             and item in item_ids, "R01_TEMPORAL_CATALOG")
        catalog_seen[item_ids[item]] = True
        records += 1
        if user not in user_ids:
            need(not positive, "R01_TEMPORAL_MATRIX_MISMATCH")
            continue
        u, item_pos = user_ids[user], item_ids[item]
        start, end = int(x.indptr[u]), int(x.indptr[u + 1])
        column = x.indices[start:end]
        offset = int(np.searchsorted(column, item_pos))
        matched = offset < end - start and column[offset] == item_pos
        need(not positive or matched, "R01_TEMPORAL_MATRIX_MISMATCH")
        if matched:
            position = start + offset
            times[position] = max(times[position], float(when))
            positive_seen[position] |= bool(positive)
    need(records > 0 and positive_seen.all() and catalog_seen.all() and np.isfinite(times).all(),
         "R01_TEMPORAL_INCOMPLETE_HISTORY")
    _stop(stop)
    try:
        with np.errstate(over="raise", invalid="raise"):
            threshold = float(np.quantile(times, params["quantile"], method=params["quantile_rule"]))
    except FloatingPointError as error:
        raise RuntimeError("R01_TEMPORAL_NONFINITE_THRESHOLD") from error
    need(math.isfinite(threshold), "R01_TEMPORAL_NONFINITE_THRESHOLD")
    selected = times >= threshold
    popularity = np.bincount(x.indices[selected], minlength=m).astype(np.float64)
    need(np.isfinite(popularity).all(), "R01_TEMPORAL_NONFINITE")
    _stop(stop)

    def score(user):
        need(type(user) is int and 0 <= user < n, "R01_TEMPORAL_USER")
        _stop(stop)
        return popularity.copy()

    score.details = dict(rule="latest_contact_quantile_per_positive_pair", threshold=threshold,
                         source_records=records, positive_pairs=count,
                         selected_pairs=int(selected.sum()), workspace_estimate_bytes=estimate)
    return score
