"""R17 past-only ranking components. No new training budget or scientific admission."""

from dataclasses import dataclass
from itertools import groupby
import numpy as np
from scipy import sparse
from boot import need
from ctr_full_block import _check
from ranking_core import fit, top


@dataclass(frozen=True)
class Query:
    user: int
    population: str
    seen: tuple[int, ...]


def queries(db, stop):
    """Emit canonical user IDs only. Neither future activity nor future labels filter this stream."""
    rows = db.execute("""
        SELECT r.uid,e.domain,e.rating,c.iid
        FROM events e JOIN reviewers r USING(reviewer)
        LEFT JOIN catalogs c ON c.asin=e.asin AND c.domain='b'
        ORDER BY r.uid,c.iid""")
    for uid, group in groupby(rows, lambda row: row[0]):
        _check(stop)
        source = target = has_target = False
        seen = []
        for _, domain, rating, iid in group:
            has_target |= domain == "b"
            source |= domain == "a" and rating >= 4
            target |= domain == "b" and rating >= 4
            if iid is not None and (not seen or seen[-1] != iid):
                seen.append(iid)
        if source:
            name = "warm" if target else ("target_cold" if not has_target else "target_negative_only")
            yield Query(uid, name, tuple(seen))


def target_matrix(db, stop, max_bytes):
    """Build the target-only implicit matrix, sorted by reviewer and target ASIN."""
    items = db.execute("SELECT COUNT(*) FROM catalogs WHERE domain='b'").fetchone()[0]
    count = db.execute("SELECT count(*) FROM events WHERE domain='b' AND rating>=4").fetchone()[0]
    need(count and items and count * 80 + items * 16 <= max_bytes, "R17_MATRIX_MEMORY")
    rows = db.execute("""SELECT DISTINCT r.uid,c.iid FROM events e JOIN reviewers r USING(reviewer)
        JOIN catalogs c USING(domain,asin) WHERE e.domain='b' AND e.rating>=4 ORDER BY r.uid,c.iid""")
    buf = np.empty((count, 2), dtype=np.int64)
    for n, pair in enumerate(rows, 1):
        if n % 4096 == 1:
            _check(stop)
        buf[n - 1] = pair
    users, rows = np.unique(buf[:n, 0], return_inverse=True)
    matrix = sparse.csr_matrix((np.ones(n), (rows, buf[:n, 1])), shape=(len(users), items))
    return users, matrix


def control(db, method, *, params, seed, stop, max_bytes):
    """Never use a source-domain positive as a target-domain training example."""
    need(method in {"MostPopular", "BPR-MF"}, "R17_CONTROL")
    required = {"rank", "reg", "lr", "steps"} if method == "BPR-MF" else set()
    need(set(params) == required, "R17_GRID")
    users, x = target_matrix(db, stop, max_bytes)
    if method == "BPR-MF":
        need(
            0 < params["rank"] and 32 * sum(x.shape) * params["rank"] + 256 * x.nnz <= max_bytes,
            "R17_BPR_MEMORY",
        )
    score = fit(method, x, seed=seed, stop=stop, max_bytes=max_bytes, **params)

    def recommend(query):
        _check(stop)
        need(query.population in {"warm", "target_cold"}, "R17_POPULATION")
        if method == "MostPopular":
            values = score(0)
        else:
            idx = int(np.searchsorted(users, query.user))
            need(
                query.population == "warm" and idx < len(users) and users[idx] == query.user,
                "R17_NO_BPR_COLD",
            )
            values = score(idx)
        return top(values, list(query.seen), 10).tolist()

    return recommend


def conet_top(model, query, *, batch, max_bytes, stop):
    """Exact blockwise top ten, with ties by local catalog ID and bounded logits."""
    c = model.config
    need(query.population in {"warm", "target_cold"} and 0 <= query.user < c.users, "R17_QUERY")
    need(type(batch) is int and batch >= 1, "R17_BATCH")
    width = c.item_dim + c.user_dim + sum(c.hidden) + 2
    need(min(batch, c.items_b) * width * 128 + len(query.seen) * 16 <= max_bytes, "R17_PREDICT_MEMORY")
    best = []
    for start in range(0, c.items_b, batch):
        _check(stop)
        ids = np.arange(start, min(start + batch, c.items_b), dtype=np.int64)
        scores = model.predict("b", np.full_like(ids, query.user), ids)
        need(scores.shape == ids.shape and np.isfinite(scores).all(), "R17_SCORES")
        lo, hi = np.searchsorted(query.seen, [start, start + len(ids)])
        hidden = [v - start for v in query.seen[lo:hi]]
        best.extend((float(scores[j]), int(ids[j])) for j in top(scores, hidden, 10))
        best = sorted(best, key=lambda v: (-v[0], v[1]))[:10]
    return [i for _, i in best]


def align_predictions(db, streams, *, stop):
    """Match independently produced target rankings to the complete past-only query axis.

    Each method supplies an ordered iterator of (uid, top10). BPR is warm-only.
    The caller must exhaust this stream before accepting any output. No future
    labels or source rows are provided to the target-only controls.
    """
    required = {"MostPopular", "BPR-MF", "CoNet"}
    need(set(streams) == required, "R17_STREAMS")
    sources = {m: iter(streams[m]) for m in sorted(required)}
    size = db.execute("SELECT COUNT(*) FROM catalogs WHERE domain='b'").fetchone()[0]
    for q in queries(db, stop):
        if q.population == "target_negative_only":
            yield q, {}
            continue
        scores = {}
        for m, source in sources.items():
            if m == "BPR-MF" and q.population == "target_cold":
                continue
            row = next(source, None)
            need(
                isinstance(row, (tuple, list)) and len(row) == 2 and type(row[0]) is int and row[0] == q.user,
                "R17_UNPAIRED_USER",
            )
            ids = row[1]
            need(
                isinstance(ids, (tuple, list))
                and len(ids) == min(10, size - len(q.seen))
                and all(type(v) is int and 0 <= v < size for v in ids)
                and len(set(ids)) == len(ids)
                and not set(ids).intersection(q.seen),
                "R17_INVALID_TOP",
            )
            scores[m] = tuple(ids)
        yield q, scores
    end = object()
    need(all(next(iterator, end) is end for iterator in sources.values()), "R17_UNEXPECTED_USER")
