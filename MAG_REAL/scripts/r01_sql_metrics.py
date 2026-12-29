"""Disk-backed R01 evaluation with validation_core.evaluate's metric semantics.

History pairs, the catalog, relevance labels and staged rankings live in SQLite
TEMP tables. All source databases remain read-only. Only O(users) paired metric
rows are kept in Python; no Python collection of all events/pairs is built.
Exact EVENT_ID ordering preserves homogeneous string IDs and arbitrary-size
integer IDs. collect is extended only after both source integrity scopes close.

max_bytes reserves bounded SQLite page caches, scalar decoding/encoding work
and paired result rows. It is an allocation preflight, not an OS RSS limit.
Cancellation is cooperative in Python and through the source SQL progress
handler. There is no source truncation, metric change or scientific admission.
"""

import math
import sqlite3

from boot import need
from r01_event_store import EventRows, decode_scalar, encode_scalar, streaming_digest


SOURCE_FILES = ("r01_sql_metrics.py", "r01_event_store.py", "boot.py")
_CACHE_KIB = 1024
# Main/temp for each read context, plus the attached truth schema. The separate
# truth context protects its immutable-file lifetime even when SQL uses ATTACH.
_CACHE_ALLOWANCE = 5 * _CACHE_KIB * 1024
_OVERHEAD = 64 * 1024


def _stop(callback):
    if callback():
        raise InterruptedError()


def _memory(estimate, maximum):
    need(estimate <= maximum, "R01_SQL_METRICS_MEMORY")


def _scalar_estimate(value):
    if type(value) is str:
        return 16 * len(value) + 1024
    # log10(2) < 0.30103; include sign, quote/SQL binding and Python overhead.
    return 16 * ((abs(value).bit_length() * 30103 // 100000) + 3) + 1024


def _make_tables(db, past, truth, stop, max_bytes):
    where, params = past.sql_filter("e")
    truth_where, truth_params = truth.sql_filter("t")
    _stop(stop)
    db.execute("ATTACH DATABASE ? AS r01_truth", (truth.path.absolute().as_uri() + "?mode=ro",))
    db.execute("PRAGMA r01_truth.cache_size=-" + str(_CACHE_KIB))
    db.execute("PRAGMA r01_truth.mmap_size=0")
    # Reject an individually excessive SQLite record before Python receives it.
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,
                min(max_bytes - _CACHE_ALLOWANCE, 2**31 - 1))

    largest = 0
    for source, alias, predicate, values in (("main.events", "e", where, params),
                                            ("r01_truth.events", "t", truth_where, truth_params)):
        _stop(stop)
        row = db.execute(
            "SELECT coalesce(max(length(CAST(user_key AS BLOB))),0),"
            "coalesce(max(length(CAST(item_key AS BLOB))),0) FROM " + source + " " + alias
            + " WHERE " + predicate, values).fetchone()
        largest = max(largest, *row)
    scalar_reserve = 32 * largest + 4096
    _memory(_CACHE_ALLOWANCE + _OVERHEAD + scalar_reserve, max_bytes)

    db.execute("CREATE TEMP TABLE metric_users(token TEXT COLLATE EVENT_ID PRIMARY KEY) WITHOUT ROWID")
    db.execute("CREATE TEMP TABLE metric_items(token TEXT COLLATE EVENT_ID PRIMARY KEY) WITHOUT ROWID")
    db.execute("CREATE TEMP TABLE metric_seen(user_key TEXT COLLATE EVENT_ID, "
               "item_key TEXT COLLATE EVENT_ID, PRIMARY KEY(user_key,item_key)) WITHOUT ROWID")
    db.execute("CREATE TEMP TABLE metric_labels(user_key TEXT COLLATE EVENT_ID, "
               "item_key TEXT COLLATE EVENT_ID, PRIMARY KEY(user_key,item_key)) WITHOUT ROWID")
    db.execute("CREATE TEMP TABLE metric_predictions(user_key TEXT COLLATE EVENT_ID, "
               "position INTEGER NOT NULL, item_key TEXT COLLATE EVENT_ID NOT NULL, "
               "PRIMARY KEY(user_key,position)) WITHOUT ROWID")
    db.execute("INSERT OR IGNORE INTO metric_users SELECT user_key FROM events e WHERE ("
               + where + ") AND positive=1", params)
    db.execute("INSERT OR IGNORE INTO metric_items SELECT item_key FROM events e WHERE " + where, params)
    db.execute("INSERT OR IGNORE INTO metric_seen SELECT e.user_key,e.item_key FROM events e "
               "JOIN metric_users u ON u.token=e.user_key COLLATE EVENT_ID WHERE " + where, params)
    db.execute("INSERT OR IGNORE INTO metric_labels SELECT t.user_key,t.item_key "
               "FROM r01_truth.events t "
               "JOIN metric_users u ON u.token=t.user_key COLLATE EVENT_ID "
               "JOIN metric_items i ON i.token=t.item_key COLLATE EVENT_ID "
               "WHERE (" + truth_where + ") AND t.positive=1 AND NOT EXISTS "
               "(SELECT 1 FROM metric_seen s WHERE s.user_key=t.user_key COLLATE EVENT_ID "
               "AND s.item_key=t.item_key COLLATE EVENT_ID)", truth_params)
    _stop(stop)
    need(db.execute("SELECT 1 FROM metric_labels LIMIT 1").fetchone() is not None, "R01_USERS")
    user_count, user_bytes = db.execute(
        "SELECT count(*),coalesce(sum(length(CAST(token AS BLOB))),0) FROM metric_users").fetchone()
    item_count = db.execute("SELECT count(*) FROM metric_items").fetchone()[0]
    # Covers decoded IDs, metric floats/lists, append growth and collect refs.
    retained = _CACHE_ALLOWANCE + _OVERHEAD + 256 * user_count + 8 * user_bytes
    _memory(retained + scalar_reserve, max_bytes)
    return user_count, item_count, retained


def _stage_predictions(db, predictions, id_types, item_count, k, retained, max_bytes, stop):
    expected = db.execute(
        "SELECT u.token,(SELECT count(*) FROM metric_seen s WHERE s.user_key=u.token COLLATE EVENT_ID) "
        "FROM metric_users u ORDER BY u.token COLLATE EVENT_ID")
    user_type, item_type = id_types
    good_catalog = True
    iterator = iter(predictions)
    try:
        while True:
            _stop(stop)
            try:
                prediction = next(iterator)
            except StopIteration:
                break
            need(type(prediction) in (tuple, list) and len(prediction) == 2, "R01_USERS")
            user, rank = prediction
            row = expected.fetchone()
            need(row is not None and type(user) is user_type and user == decode_scalar(row[0]), "R01_USERS")
            # Defer catalog failure until every user has been checked, retaining
            # the legacy R01_USERS precedence for missing/extra/unordered users.
            if not good_catalog:
                continue
            if type(rank) not in (tuple, list) or len(rank) != min(k, item_count - row[1]):
                good_catalog = False
                continue
            for position, item in enumerate(rank):
                _stop(stop)
                if type(item) is not item_type:
                    good_catalog = False
                    break
                _memory(retained + _scalar_estimate(item), max_bytes)
                db.execute("INSERT INTO metric_predictions VALUES(?,?,?)", (row[0], position, encode_scalar(item)))
        need(expected.fetchone() is None, "R01_USERS")
    finally:
        if callable(getattr(iterator, "close", None)):
            iterator.close()
    need(good_catalog, "R01_CATALOG")
    duplicate = db.execute("SELECT 1 FROM metric_predictions GROUP BY user_key COLLATE EVENT_ID "
                           "HAVING count(*) != count(DISTINCT item_key COLLATE EVENT_ID) LIMIT 1").fetchone()
    unknown = db.execute("SELECT 1 FROM metric_predictions p LEFT JOIN metric_items i "
                         "ON i.token=p.item_key COLLATE EVENT_ID WHERE i.token IS NULL LIMIT 1").fetchone()
    seen = db.execute("SELECT 1 FROM metric_predictions p JOIN metric_seen s "
                      "ON s.user_key=p.user_key COLLATE EVENT_ID "
                      "AND s.item_key=p.item_key COLLATE EVENT_ID LIMIT 1").fetchone()
    need(duplicate is None and unknown is None and seen is None, "R01_CATALOG")


def _paired(db, k, stop):
    result = []
    users = db.execute("SELECT user_key,count(*) FROM metric_labels GROUP BY user_key COLLATE EVENT_ID "
                       "ORDER BY user_key COLLATE EVENT_ID")
    for token, relevant in users:
        _stop(stop)
        cursor = db.execute("SELECT p.position FROM metric_predictions p JOIN metric_labels l "
                            "ON l.user_key=p.user_key COLLATE EVENT_ID "
                            "AND l.item_key=p.item_key COLLATE EVENT_ID "
                            "WHERE p.user_key=? COLLATE EVENT_ID ORDER BY p.position", (token,))
        hits = 0

        def gains(cursor=cursor):
            nonlocal hits
            for (position,) in cursor:
                _stop(stop)
                hits += 1
                yield 1 / math.log2(position + 2)

        dcg = math.fsum(gains())

        def ideal_gains(relevant=relevant):
            for position in range(min(k, relevant)):
                _stop(stop)
                yield 1 / math.log2(position + 2)

        ideal = math.fsum(ideal_gains())
        result.append([decode_scalar(token), dcg / ideal, hits / relevant])
    return result


def _coverage(db, truth, users, items, eligible):
    # Assign a single reason in order, then distinguish repeat events from unique labels.
    where, params = truth.sql_filter("t")
    rows = db.execute("""
        SELECT CASE WHEN t.positive=0 THEN 'nonpositive'
                    WHEN u.token IS NULL THEN 'no_positive_history'
                    WHEN i.token IS NULL THEN 'outside_catalog'
                    WHEN s.item_key IS NOT NULL THEN 'seen'
                    ELSE 'eligible_events' END AS reason, count(*)
        FROM r01_truth.events t
        LEFT JOIN metric_users u ON u.token=t.user_key COLLATE EVENT_ID
        LEFT JOIN metric_items i ON i.token=t.item_key COLLATE EVENT_ID
        LEFT JOIN metric_seen s ON s.user_key=t.user_key COLLATE EVENT_ID
                              AND s.item_key=t.item_key COLLATE EVENT_ID
        WHERE """ + where + " GROUP BY reason", params)
    counts = dict(nonpositive=0, no_positive_history=0, outside_catalog=0, seen=0, eligible_events=0)
    counts.update(rows)
    return dict(counts, past_positive_users=users, eligible_users=eligible, catalog=items,
                eligible_targets=db.execute("SELECT count(*) FROM metric_labels").fetchone()[0])


def evaluate(predictions, past, truth, k, stop, *, collect=None, coverage=None, max_bytes):
    """Evaluate canonical rankings against two immutable EventRows/windows.

    Predictions may be a one-pass iterable of (user, rank-list/tuple) pairs.
    IDs must have the exact homogeneous str/int types of the source catalog.
    Every positive training user must appear exactly once in canonical order.
    Metric values, paired order/hash and collect rows match the existing list
    evaluator for these canonical inputs, including duplicate/negative events.
    """
    need(type(k) is int and k > 0 and callable(stop)
         and type(max_bytes) is int and max_bytes > 0, "R01_SQL_METRICS_PARAMETERS")
    _stop(stop)
    _memory(_CACHE_ALLOWANCE + _OVERHEAD, max_bytes)
    need(isinstance(past, EventRows) and isinstance(truth, EventRows), "R01_SQL_METRICS_SOURCE")
    id_types = past.id_types
    # Distinct homogeneous ID types have no eligible labels under Python set
    # membership. Avoid comparing str and int through the exact SQL collation.
    need(id_types == truth.id_types, "R01_USERS")
    # All SQL executes on the inner past connection. Its own progress handler
    # must translate SQLITE_INTERRUPT before the outer truth context sees it.
    with truth.read_connection(stop), past.read_connection(stop, temporary=True) as db:
        try:
            user_count, item_count, retained = _make_tables(db, past, truth, stop, max_bytes)
            _stage_predictions(db, predictions, id_types, item_count, k, retained, max_bytes, stop)
            result = _paired(db, k, stop)
            need(result, "R01_USERS")
            if coverage is not None:
                counts = _coverage(db, truth, user_count, item_count, len(result))
            metrics = dict(ndcg=math.fsum(row[1] for row in result) / len(result),
                           recall=math.fsum(row[2] for row in result) / len(result),
                           eligible=len(result), excluded=user_count - len(result),
                           paired_sha=streaming_digest(result, stop=stop))
            _stop(stop)
        except sqlite3.Error as error:
            if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_TOOBIG:
                raise RuntimeError("R01_SQL_METRICS_MEMORY") from error
            raise
    # Source guards can still reject corruption when their contexts close.
    # Do not publish even paired rows until both guards have succeeded.
    _stop(stop)
    if coverage is not None:
        coverage.update(counts)
    if collect is not None:
        collect.extend(result)
    return metrics
