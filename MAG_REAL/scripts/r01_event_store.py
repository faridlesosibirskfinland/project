"""Immutable, disk-backed R01 event rows; no source truncation or admission.

Import validates and consumes the entire explicit source. Rows retain source
order, duplicates, timestamp representation and ID types; only positive bool is
normalized to int, as R01Block._rows does. Numeric timestamps are JSON tokens
with an exact Python-number SQLite collation, never lossy SQL REAL values.

SQLite source connections are read-only. Temporary SQL work uses disk storage,
bounded page caches and no mmap. Catalog construction retains the required ID
lists and CSR arrays, not Python sets of all event pairs. max_bytes is a catalog
allocation preflight, not an operating-system RSS guarantee. Import batches are
bounded by row count and serialized bytes plus one row. A single unusually large
input row/ID still needs space for that row/ID.

The caller supplies the source identity; this module records it without opening
paths named inside it. Final-label isolation remains the caller's responsibility.
Reopening requires the trusted binding returned at creation, including file SHA.
No existing destination is overwritten, including on an interrupted import.
"""

from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import uuid

import numpy as np
from scipy import sparse


SCHEMA = 1
_CACHE_KIB = 1024
_BATCH = 512
_BATCH_BYTES = 256 * 1024
_HASH_CHUNK = 1024 * 1024
_NO_STOP = lambda: False
_ENCODER = json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True,
                           separators=(",", ":"))
_COUNT_KEYS = frozenset(("events", "users", "items", "positive_events"))
_META_KEYS = frozenset(("schema", "identity", "events_sha256", "counts", "id_types", "source_window"))
_BINDING_KEYS = _META_KEYS | {"file_sha256", "view_window"}


def _need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _check_stop(stop):
    if stop():
        raise InterruptedError()


def _window(start, end, *, empty=False):
    _need((start is None or _number(start)) and _number(end)
          and (start is None or start < end or empty), "EVENT_WINDOW")
    return start, end


def _encode(value):
    return _ENCODER.encode(value)


def _json_copy(value):
    return json.loads(_encode(value))


def _compare(left, right):
    # json.loads retains Python int precision, including values above 2**53.
    a, b = json.loads(left), json.loads(right)
    return (a > b) - (a < b)


def encode_scalar(value):
    """Canonical JSON scalar token used by event time/user/item columns."""
    _need(value is None or type(value) in (str, int, float, bool), "EVENT_SCALAR")
    return _encode(value)


def decode_scalar(token):
    value = json.loads(token)
    _need(value is None or type(value) in (str, int, float, bool), "EVENT_SCALAR")
    return value


compare_scalar = _compare


class _Progress:
    def __init__(self, stop):
        self.stop, self.error = stop, None

    def __call__(self):
        try:
            if self.stop():
                self.error = InterruptedError()
                return 1
        except BaseException as error:
            self.error = error
            return 1
        return 0

    def translate(self, error):
        if self.error is not None:
            raise self.error from error
        # A query on another connection can unwind through this context first.
        # Preserve its interrupt until the originating handler restores the
        # original InterruptedError/TimeoutError. Do not mask cancellation.
        if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise error
        raise RuntimeError("EVENT_STORE_SQLITE:" + type(error).__name__) from error


def configure_connection(db, *, stop=_NO_STOP):
    """Install the exact collations and bounded disk-temp SQL work settings.

    Returns the installed progress handler. Its translate(sqlite_error) method
    preserves a requested stop/timeout when a coordinator catches sqlite.Error.
    This does not change the connection's read/write permissions or transaction.
    """
    _need(callable(stop), "EVENT_STOP")
    _check_stop(stop)
    progress = _Progress(stop)
    db.create_collation("EVENT_NUMBER", compare_scalar)
    db.create_collation("EVENT_ID", compare_scalar)
    db.set_progress_handler(progress, 2048)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-" + str(_CACHE_KIB))
    db.execute("PRAGMA temp.cache_size=-" + str(_CACHE_KIB))
    db.execute("PRAGMA cache_spill=ON")
    db.execute("PRAGMA mmap_size=0")
    db.execute("PRAGMA threads=0")
    return progress


@contextmanager
def _database(path, *, readonly, stop, temporary=False):
    _check_stop(stop)
    progress = _Progress(stop)
    db = None
    try:
        target = Path(path).absolute().as_uri() + "?mode=ro" if readonly else str(path)
        db = sqlite3.connect(target, uri=readonly, isolation_level=None, timeout=5.0)
        progress = configure_connection(db, stop=stop)
        if readonly:
            # mode=ro protects the source even when a caller needs TEMP tables.
            db.execute("PRAGMA query_only=" + ("OFF" if temporary else "ON"))
            db.execute("BEGIN")
        else:
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=FULL")
        yield db
    except sqlite3.Error as error:
        progress.translate(error)
    finally:
        if db is not None:
            db.set_progress_handler(None, 0)
            db.close()


def _file_identity(path):
    path = Path(path)
    _need(not path.is_symlink(), "EVENT_STORE_SYMLINK")
    try:
        item = path.stat()
    except OSError as error:
        raise RuntimeError("EVENT_STORE_MISSING") from error
    _need(stat.S_ISREG(item.st_mode), "EVENT_STORE_NOT_FILE")
    return (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)


def _file_hash(path, stop):
    before = _file_identity(path)
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            _check_stop(stop)
            block = stream.read(_HASH_CHUNK)
            if not block:
                break
            checksum.update(block)
    _need(_file_identity(path) == before, "EVENT_STORE_CHANGED")
    return checksum.hexdigest(), before


def _valid_sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate_binding(binding):
    _need(type(binding) is dict and set(binding) == _BINDING_KEYS, "EVENT_STORE_BINDING")
    _need(type(binding["schema"]) is int and binding["schema"] == SCHEMA
          and _valid_sha(binding["file_sha256"]) and _valid_sha(binding["events_sha256"]),
          "EVENT_STORE_BINDING")
    counts = binding["counts"]
    _need(type(counts) is dict and set(counts) == _COUNT_KEYS
          and all(type(value) is int and value >= 0 for value in counts.values())
          and counts["events"] > 0 and counts["users"] > 0 and counts["items"] > 0
          and counts["positive_events"] <= counts["events"], "EVENT_STORE_BINDING")
    _need(type(binding["id_types"]) is list and len(binding["id_types"]) == 2
          and all(value in ("str", "int") for value in binding["id_types"]), "EVENT_STORE_BINDING")
    for key in ("source_window", "view_window"):
        window = binding[key]
        _need(type(window) is dict and set(window) == {"start", "end"}, "EVENT_STORE_BINDING")
        _window(window["start"], window["end"], empty=key == "view_window")
    _encode(binding)


def _tokens(value, active, stop):
    _check_stop(stop)
    if isinstance(value, EventRows):
        yield "["
        for index, row in enumerate(value.iter_rows(stop)):
            if index:
                yield ","
            yield from _tokens(row, active, stop)
        yield "]"
    elif isinstance(value, (list, tuple, dict)):
        marker = id(value)
        if marker in active:
            raise ValueError("Circular reference detected")
        active.add(marker)
        try:
            if isinstance(value, dict):
                yield "{"
                for index, (key, item) in enumerate(sorted(value.items())):
                    if index:
                        yield ","
                    # The normal JSON encoder implements exactly its own key
                    # coercion and escaping, including int/bool/None keys.
                    encoded_key = _encode({key: 0})[1:-3]
                    yield encoded_key
                    yield ":"
                    yield from _tokens(item, active, stop)
                yield "}"
            else:
                yield "["
                for index, item in enumerate(value):
                    if index:
                        yield ","
                    yield from _tokens(item, active, stop)
                yield "]"
        finally:
            active.remove(marker)
    else:
        yield _encode(value)


def streaming_digest(value, *, stop=_NO_STOP):
    """Byte-for-byte thesis.digest semantics, extended to nested EventRows.

    No complete encoded JSON is materialized. Scalar encoding and the output
    buffer are bounded by a scalar's size; dict key sorting requires O(keys)
    references and follows the same Python key-order/type rules as json.dumps.
    """
    _need(callable(stop), "EVENT_STOP")
    checksum = hashlib.sha256()
    pending = bytearray()
    for token in _tokens(value, set(), stop):
        data = token.encode("utf-8")
        if len(pending) + len(data) >= 64 * 1024:
            checksum.update(pending)
            pending.clear()
            if len(data) >= 64 * 1024:
                checksum.update(data)
                continue
        pending.extend(data)
    checksum.update(pending)
    _check_stop(stop)
    return checksum.hexdigest()


def create(path, records, *, stop, max_events, max_users, max_items, start=None, end, identity):
    """Atomically import all records; return a pinned, read-only EventRows.

    Publication uses an exclusive hard link in the destination directory. A
    filesystem lacking that atomic operation fails instead of replacing a file.
    The returned binding must be saved by the caller for later trusted reopen.
    """
    _need(callable(stop) and all(type(v) is int and v > 0
                               for v in (max_events, max_users, max_items)), "EVENT_LIMITS")
    _window(start, end)
    source_identity = _json_copy(identity)
    _check_stop(stop)
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError("EVENT_STORE_EXISTS")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".import-" + uuid.uuid4().hex + ".sqlite")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(descriptor)
    source = None
    try:
        counts = dict(events=0, users=0, items=0, positive_events=0)
        kinds = None
        checksum = hashlib.sha256(b"[")
        with _database(temporary, readonly=False, stop=stop) as db:
            db.execute("CREATE TABLE events(seq INTEGER PRIMARY KEY, "
                       "time_key TEXT NOT NULL COLLATE EVENT_NUMBER, "
                       "user_key TEXT NOT NULL COLLATE EVENT_ID, "
                       "item_key TEXT NOT NULL COLLATE EVENT_ID, "
                       "positive INTEGER NOT NULL CHECK(positive IN (0,1)), payload TEXT NOT NULL)")
            db.execute("CREATE TABLE known_users(token TEXT PRIMARY KEY COLLATE EVENT_ID) WITHOUT ROWID")
            db.execute("CREATE TABLE known_items(token TEXT PRIMARY KEY COLLATE EVENT_ID) WITHOUT ROWID")
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID")
            db.execute("BEGIN IMMEDIATE")
            batch, batch_bytes = [], 0

            def flush():
                nonlocal batch_bytes
                if not batch:
                    return
                _check_stop(stop)
                db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?)", batch)
                before = db.total_changes
                db.executemany("INSERT OR IGNORE INTO known_users VALUES(?)", ((row[2],) for row in batch))
                counts["users"] += db.total_changes - before
                _need(counts["users"] <= max_users, "EVENT_USERS_LIMIT")
                before = db.total_changes
                db.executemany("INSERT OR IGNORE INTO known_items VALUES(?)", ((row[3],) for row in batch))
                counts["items"] += db.total_changes - before
                _need(counts["items"] <= max_items, "EVENT_ITEMS_LIMIT")
                batch.clear()
                batch_bytes = 0
                _check_stop(stop)

            _check_stop(stop)
            source = iter(records)
            while True:
                _check_stop(stop)  # Do not consume the next source row after stop.
                try:
                    row = next(source)
                except StopIteration:
                    break
                _need(type(row) in (tuple, list) and len(row) == 4, "EVENT_ROW")
                when, user, item, positive = row
                _need(_number(when) and when < end and (start is None or when >= start)
                      and type(user) in (str, int) and type(item) in (str, int)
                      and user != "" and item != ""
                      and type(positive) in (bool, int) and positive in (0, 1), "EVENT_ROW_WINDOW")
                current = (type(user).__name__, type(item).__name__)
                if kinds is None:
                    kinds = current
                _need(current == kinds, "EVENT_ID_TYPES")
                normalized = (when, user, item, int(positive))
                payload = _encode(normalized)
                if counts["events"]:
                    checksum.update(b",")
                payload_bytes = payload.encode("utf-8")
                checksum.update(payload_bytes)
                counts["events"] += 1
                counts["positive_events"] += int(positive)
                _need(counts["events"] <= max_events, "EVENT_EVENTS_LIMIT")
                batch.append((counts["events"] - 1, _encode(when), _encode(user),
                              _encode(item), int(positive), payload))
                batch_bytes += len(payload_bytes)
                if len(batch) >= _BATCH or batch_bytes >= _BATCH_BYTES:
                    flush()
            consumed, source = source, None
            if callable(getattr(consumed, "close", None)):
                consumed.close()
            flush()
            _need(counts["events"] > 0, "EVENT_EMPTY_INPUT")
            checksum.update(b"]")
            _check_stop(stop)
            db.execute("CREATE INDEX event_tuple ON events(time_key COLLATE EVENT_NUMBER, "
                       "user_key COLLATE EVENT_ID,item_key COLLATE EVENT_ID,positive)")
            db.execute("CREATE INDEX event_pair ON events(user_key COLLATE EVENT_ID, "
                       "item_key COLLATE EVENT_ID,time_key COLLATE EVENT_NUMBER,positive)")
            metadata = dict(schema=SCHEMA, identity=source_identity, events_sha256=checksum.hexdigest(),
                            counts=counts, id_types=list(kinds), source_window=dict(start=start, end=end))
            db.execute("INSERT INTO metadata VALUES('state',?)", (_encode(metadata),))
            _check_stop(stop)
            db.execute("COMMIT")
            _need(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "EVENT_STORE_INTEGRITY")
        _check_stop(stop)
        # Windows flush requires a descriptor opened for writing. This is only
        # the newly created owned temporary file, never an immutable source.
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        file_sha, _ = _file_hash(temporary, stop)
        binding = dict(metadata, file_sha256=file_sha, view_window=dict(start=start, end=end))
        _check_stop(stop)
        # link() fails if destination appeared meanwhile. No replace/unlink of
        # another process's file is permitted. No stop is consulted after publish.
        os.link(temporary, path)
        temporary.unlink()
        return EventRows._bound(path, binding, _file_identity(path))
    finally:
        if source is not None and callable(getattr(source, "close", None)):
            source.close()
        for owned in (temporary, Path(str(temporary) + "-journal"),
                      Path(str(temporary) + "-wal"), Path(str(temporary) + "-shm")):
            try:
                owned.unlink()
            except FileNotFoundError:
                pass


class EventRows:
    """Read-only full event source or an intersected window of that source."""

    create = staticmethod(create)

    @classmethod
    def _bound(cls, path, binding, file_identity):
        obj = object.__new__(cls)
        obj._path, obj._binding, obj._file_stamp = Path(path), copy.deepcopy(binding), file_identity
        obj._counts_cache, obj._len_cache = None, None
        return obj

    def __init__(self, *args, **kwargs):
        raise TypeError("Use EventRows.create(...) or EventRows.open(..., binding=...)")

    @classmethod
    def open(cls, path, *, binding, stop=_NO_STOP):
        _need(callable(stop), "EVENT_STOP")
        _validate_binding(binding)
        path = Path(path).absolute()
        actual, stamp = _file_hash(path, stop)
        _need(actual == binding["file_sha256"], "EVENT_STORE_SHA256")
        with _database(path, readonly=True, stop=stop) as db:
            row = db.execute("SELECT value FROM metadata WHERE key='state'").fetchone()
            _need(row is not None and row[0] == _encode({key: binding[key] for key in _META_KEYS}),
                  "EVENT_STORE_METADATA")
            _need(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "EVENT_STORE_INTEGRITY")
        _need(_file_identity(path) == stamp, "EVENT_STORE_CHANGED")
        return cls._bound(path, binding, stamp)

    @property
    def path(self):
        return self._path

    @property
    def binding(self):
        self._check_file()
        return copy.deepcopy(self._binding)

    @property
    def identity(self):
        self._check_file()
        return copy.deepcopy(self._binding["identity"])

    @property
    def id_types(self):
        self._check_file()
        types = {"str": str, "int": int}
        return tuple(types[name] for name in self._binding["id_types"])

    def _check_file(self):
        _need(_file_identity(self._path) == self._file_stamp, "EVENT_STORE_CHANGED")

    def verify(self, *, stop=_NO_STOP):
        """Explicit fresh file-SHA check; ordinary reads also guard file identity."""
        self._check_file()
        actual, stamp = _file_hash(self._path, stop)
        _need(actual == self._binding["file_sha256"] and stamp == self._file_stamp,
              "EVENT_STORE_SHA256")
        return True

    @contextmanager
    def read_connection(self, stop=_NO_STOP, *, temporary=False):
        """Expose a source mode=ro connection with registered exact collations.

        temporary=True allows TEMP work only; the source remains mode=ro.
        sql_filter supplies the current view predicate for external evaluators.
        """
        _need(callable(stop) and type(temporary) is bool, "EVENT_STOP")
        _check_stop(stop)
        self._check_file()
        try:
            with _database(self._path, readonly=True, stop=stop, temporary=temporary) as db:
                yield db
        finally:
            self._check_file()

    def sql_filter(self, alias="events", cut=None):
        _need(type(alias) is str and re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", alias) is not None,
              "EVENT_SQL_ALIAS")
        window = self._binding["view_window"]
        start, end = window["start"], window["end"]
        if cut is not None:
            _need(_number(cut), "EVENT_CUT")
            end = min(end, cut)
        if start is not None and start >= end:
            return "0", ()
        clauses, params = [], []
        if start is not None:
            clauses.append(alias + ".time_key COLLATE EVENT_NUMBER >= ?")
            params.append(_encode(start))
        clauses.append(alias + ".time_key COLLATE EVENT_NUMBER < ?")
        params.append(_encode(end))
        return " AND ".join(clauses), tuple(params)

    def iter_rows(self, stop=_NO_STOP):
        with self.read_connection(stop) as db:
            where, params = self.sql_filter("e")
            cursor = db.execute("SELECT payload FROM events e WHERE " + where + " ORDER BY seq", params)
            while True:
                _check_stop(stop)
                item = cursor.fetchone()
                if item is None:
                    break
                row = json.loads(item[0])
                _need(type(row) is list and len(row) == 4, "EVENT_STORE_ROW")
                yield tuple(row)

    def __iter__(self):
        return self.iter_rows()

    def _length(self, stop=_NO_STOP):
        _check_stop(stop)
        self._check_file()
        if self._len_cache is None:
            if self._binding["source_window"] == self._binding["view_window"]:
                self._len_cache = self._binding["counts"]["events"]
            else:
                with self.read_connection(stop) as db:
                    where, params = self.sql_filter("e")
                    self._len_cache = db.execute("SELECT count(*) FROM events e WHERE " + where,
                                                params).fetchone()[0]
        _check_stop(stop)
        return self._len_cache

    def __len__(self):
        return self._length()

    def __getitem__(self, index):
        if type(index) is not int:
            raise TypeError("EventRows index must be an integer")
        if index < 0:
            index += len(self)
        if index < 0:
            raise IndexError(index)
        with self.read_connection() as db:
            where, params = self.sql_filter("e")
            row = db.execute("SELECT payload FROM events e WHERE " + where
                             + " ORDER BY seq LIMIT 1 OFFSET ?", params + (index,)).fetchone()
        if row is None:
            raise IndexError(index)
        return tuple(json.loads(row[0]))

    @property
    def counts(self):
        return self.counts_for()

    def counts_for(self, stop=_NO_STOP):
        """View counts with cooperative SQL cancellation and guarded caching."""
        _need(callable(stop), "EVENT_STOP")
        _check_stop(stop)
        self._check_file()
        if self._counts_cache is None:
            if self._binding["source_window"] == self._binding["view_window"]:
                self._counts_cache = dict(self._binding["counts"])
            else:
                with self.read_connection(stop) as db:
                    where, params = self.sql_filter("e")
                    row = db.execute("SELECT count(*),coalesce(sum(positive),0) FROM events e WHERE "
                                     + where, params).fetchone()
                    users = db.execute("SELECT count(*) FROM (SELECT user_key FROM events e WHERE "
                                       + where + " GROUP BY user_key COLLATE EVENT_ID)", params).fetchone()[0]
                    items = db.execute("SELECT count(*) FROM (SELECT item_key FROM events e WHERE "
                                       + where + " GROUP BY item_key COLLATE EVENT_ID)", params).fetchone()[0]
                    self._counts_cache = dict(events=row[0], users=users, items=items, positive_events=row[1])
        _check_stop(stop)
        return dict(self._counts_cache)

    def window(self, start, end):
        _window(start, end)
        self._check_file()
        previous = self._binding["view_window"]
        if previous["start"] is not None:
            start = previous["start"] if start is None else max(start, previous["start"])
        end = min(end, previous["end"])
        binding = copy.deepcopy(self._binding)
        binding["view_window"] = dict(start=start, end=end)
        return type(self)._bound(self._path, binding, self._file_stamp)

    def validate_window(self, start, end, *, stop=_NO_STOP):
        _window(start, end)
        _need(callable(stop), "EVENT_STOP")
        with self.read_connection(stop) as db:
            where, params = self.sql_filter("e")
            invalid = ["e.time_key COLLATE EVENT_NUMBER >= ?"]
            values = [_encode(end)]
            if start is not None:
                invalid.append("e.time_key COLLATE EVENT_NUMBER < ?")
                values.append(_encode(start))
            row = db.execute("SELECT 1 FROM events e WHERE (" + where + ") AND ("
                             + " OR ".join(invalid) + ") LIMIT 1", params + tuple(values)).fetchone()
        _check_stop(stop)
        _need(row is None, "EVENT_ROW_WINDOW")
        return True

    def same_multiset(self, other, *, stop=_NO_STOP):
        """Compare duplicate counts with Python tuple equality, without Counter."""
        _need(isinstance(other, EventRows) and callable(stop), "EVENT_MULTISET_SOURCE")
        _check_stop(stop)
        length = self._length(stop)
        if length != other._length(stop):
            return False
        if length == 0:
            return True
        if self.id_types != other.id_types:
            return False
        with self.read_connection(stop) as left, other.read_connection(stop) as right:
            columns = ("time_key COLLATE EVENT_NUMBER,user_key COLLATE EVENT_ID,"
                       "item_key COLLATE EVENT_ID,positive")

            def cursor(db, rows):
                where, params = rows.sql_filter("e")
                return db.execute("SELECT time_key,user_key,item_key,positive,count(*) FROM events e WHERE "
                                  + where + " GROUP BY " + columns + " ORDER BY " + columns, params)

            a, b = cursor(left, self), cursor(right, other)
            while True:
                _check_stop(stop)
                first, second = a.fetchone(), b.fetchone()
                if first is None or second is None:
                    return first is second
                first = tuple(json.loads(x) for x in first[:3]) + first[3:]
                second = tuple(json.loads(x) for x in second[:3]) + second[3:]
                if first != second:
                    return False

    def catalog(self, cut, stop, max_bytes):
        """Return canonical users/items lists, positive CSR and history CSR.

        All historical items remain in the catalog. Only users with a positive
        pre-cut contact receive matrix rows, exactly as ranking_core.prepare.
        Duplicate events become one binary pair. ID maps and pair aggregation
        remain in TEMP SQL tables; Python retains no full set/list of pairs.
        """
        _need(_number(cut) and callable(stop) and type(max_bytes) is int and max_bytes > 0,
              "EVENT_CATALOG_PARAMETERS")
        _check_stop(stop)
        cache_allowance = 2 * _CACHE_KIB * 1024
        _need(max_bytes >= cache_allowance, "EVENT_CATALOG_MEMORY")
        with self.read_connection(stop, temporary=True) as db:
            where, params = self.sql_filter("e", cut)
            db.execute("CREATE TEMP TABLE catalog_users(token TEXT COLLATE EVENT_ID PRIMARY KEY, "
                       "pos INTEGER UNIQUE NOT NULL) WITHOUT ROWID")
            db.execute("CREATE TEMP TABLE catalog_items(token TEXT COLLATE EVENT_ID PRIMARY KEY, "
                       "pos INTEGER UNIQUE NOT NULL) WITHOUT ROWID")
            db.execute("INSERT INTO catalog_users SELECT user_key,row_number() OVER "
                       "(ORDER BY user_key COLLATE EVENT_ID)-1 FROM events e WHERE (" + where
                       + ") AND positive=1 GROUP BY user_key COLLATE EVENT_ID", params)
            db.execute("INSERT INTO catalog_items SELECT item_key,row_number() OVER "
                       "(ORDER BY item_key COLLATE EVENT_ID)-1 FROM events e WHERE " + where
                       + " GROUP BY item_key COLLATE EVENT_ID", params)
            n, user_text = db.execute("SELECT count(*),coalesce(sum(length(CAST(token AS BLOB))),0) "
                                      "FROM catalog_users").fetchone()
            m, item_text = db.execute("SELECT count(*),coalesce(sum(length(CAST(token AS BLOB))),0) "
                                      "FROM catalog_items").fetchone()
            _need(n > 0 and m > 0, "EMPTY_TRAIN")
            pairs = ("SELECT u.pos AS u,i.pos AS i,max(e.positive) AS positive FROM events e "
                     "JOIN catalog_users u ON u.token=e.user_key COLLATE EVENT_ID "
                     "JOIN catalog_items i ON i.token=e.item_key COLLATE EVENT_ID WHERE (" + where
                     + ") GROUP BY u.pos,i.pos")
            history_count, positive_count = db.execute(
                "SELECT count(*),coalesce(sum(positive),0) FROM (" + pairs + ")", params).fetchone()
            index_bytes = 4 if max(n, m, history_count, positive_count) <= np.iinfo(np.int32).max else 8
            csr_bytes = ((history_count + positive_count) * (8 + index_bytes)
                         + 2 * (n + 1) * index_bytes)
            # Extra copy allowance covers SciPy constructor/conversion work.
            # The string allowance also covers decoded Unicode and Python IDs.
            estimate = (cache_allowance + 2 * csr_bytes + 256 * (n + m)
                        + 8 * (user_text + item_text) + 32 * (n + m + 1))
            _need(estimate <= max_bytes, "EVENT_CATALOG_MEMORY")
            _check_stop(stop)
            users, items = [], []
            for table, target in (("catalog_users", users), ("catalog_items", items)):
                for (token,) in db.execute("SELECT token FROM " + table + " ORDER BY pos"):
                    _check_stop(stop)
                    target.append(json.loads(token))
            dtype = np.int32 if index_bytes == 4 else np.int64
            history_indices = np.empty(history_count, dtype=dtype)
            positive_indices = np.empty(positive_count, dtype=dtype)
            history_ptr = np.zeros(n + 1, dtype=dtype)
            positive_ptr = np.zeros(n + 1, dtype=dtype)
            h = p = 0
            for user, item, positive in db.execute(pairs + " ORDER BY u.pos,i.pos", params):
                _check_stop(stop)
                _need(0 <= user < n and 0 <= item < m and positive in (0, 1), "EVENT_CATALOG_PAIR")
                history_indices[h] = item
                history_ptr[user + 1] += 1
                h += 1
                if positive:
                    positive_indices[p] = item
                    positive_ptr[user + 1] += 1
                    p += 1
            _need(h == history_count and p == positive_count, "EVENT_CATALOG_COUNT")
            np.cumsum(history_ptr, out=history_ptr)
            np.cumsum(positive_ptr, out=positive_ptr)
            history = sparse.csr_matrix((np.ones(h), history_indices, history_ptr), shape=(n, m), copy=False)
            positive = sparse.csr_matrix((np.ones(p), positive_indices, positive_ptr), shape=(n, m), copy=False)
            _need(history.has_canonical_format and positive.has_canonical_format, "EVENT_CATALOG_CSR")
            _check_stop(stop)
            return users, items, positive, history


# Windows return another immutable EventRows object; this alias is convenient for
# callers that name the type of the view explicitly.
EventView = EventRows
