"""Full-stream X05 input materialization. No models or scientific admission.

Indices address the rows emitted by full_core.full_rows: label is column zero;
Avazu's original id has already been removed. Every scientific preprocessing
choice is explicit. Only vocabulary encoding (no hashing) is implemented.

prepare_full implements the executor's stream interface. Its archive SHA must
be verified by that caller (FullInputs.rows does this). prepare_archive performs
that verification itself. Compressed streams are replayed from the beginning
on resume; committed prefixes are checked, never silently skipped. A completed
source and completed materialization are separate states. Derived scratch work
is rebuilt after interruption; committed raw shards are reused.

Artifacts are immutable within this API and digest checked, with advisory
read-only file attributes. Separate label files are NOT operating-system
isolation. This module does not claim any model, metric or release readiness.
"""

from __future__ import annotations

import contextlib
from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import uuid


SCHEMA = "ctr-full-inputs-v1"
PARTS = ("train", "validation", "test", "excluded")


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _check(stop):
    if stop():
        raise InterruptedError("CTR_PREPARATION_INTERRUPTED")


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _file_sha(path, stop):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            _check(stop)
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path, value):
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(_json(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextlib.contextmanager
def _lock(path):
    """Native advisory lock; released by the OS after a process crash."""
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class SourceSpec:
    profile: str
    archive_sha256: str
    expected_records: int

    def __post_init__(self):
        _need(self.profile in {"AV", "CR"}, "PROFILE")
        _need(isinstance(self.archive_sha256, str) and
              re.fullmatch(r"[0-9a-f]{64}", self.archive_sha256), "SOURCE_SHA256")
        _need(type(self.expected_records) is int and self.expected_records > 0,
              "SOURCE_COUNT")


@dataclass(frozen=True)
class SplitSpec:
    """Half-open intervals [train_start, validation_start, test_start, test_stop).

    axis='row' uses zero-based source row indices. axis='column' uses an
    explicitly selected integer-valued field (e.g. Avazu hour). No chronological
    meaning is inferred for row indices or for Criteo. Groups are kept intact
    across all four partitions, including excluded rows, by rejecting conflicts.
    """

    axis: str
    column: int | None
    train_start: int
    validation_start: int
    test_start: int
    test_stop: int
    out_of_range: str
    require_monotone: bool
    group_columns: tuple[int, ...]
    group_policy: str

    def validate(self, width):
        _need(self.axis in {"row", "column"}, "SPLIT_AXIS")
        _need((self.axis == "row" and self.column is None) or
              (self.axis == "column" and type(self.column) is int and
               0 < self.column < width), "SPLIT_COLUMN")
        bounds = (self.train_start, self.validation_start,
                  self.test_start, self.test_stop)
        _need(all(type(n) is int for n in bounds) and
              all(a < b for a, b in zip(bounds, bounds[1:])), "SPLIT_BOUNDS")
        _need(self.out_of_range in {"reject", "exclude"}, "OUT_OF_RANGE")
        _need(type(self.require_monotone) is bool, "MONOTONE_POLICY")
        _columns(self.group_columns, width, "GROUP_COLUMNS")
        _need(self.group_policy == "reject_cross_partition", "GROUP_POLICY")


@dataclass(frozen=True)
class FeatureSpec:
    """Explicit supported transformations; no inferred hashing or thresholds.

    Category IDs are per-field, sorted by Unicode code point; zero is reserved.
    Rare training values map to zero. Unknown values follow unknown_category.
    Numeric mean and population variance use only observed training values.
    Imputation precedes optional standardization. Missingness indicators are
    separate features when explicitly enabled. No label enters feature fitting.
    """

    categorical_columns: tuple[int, ...]
    numeric_columns: tuple[int, ...]
    ignored_columns: tuple[int, ...]
    min_category_count: int
    rare_category: str
    categorical_missing: str
    unknown_category: str
    hashing: str
    numeric_missing: str
    numeric_transform: str
    zero_variance: str
    missing_indicators: bool

    def validate(self, width):
        groups = (self.categorical_columns, self.numeric_columns,
                  self.ignored_columns)
        for columns in groups:
            _columns(columns, width, "FEATURE_COLUMNS")
        columns = sum(groups, ())
        _need(len(columns) == len(set(columns)) and
              set(columns) == set(range(1, width)), "FEATURE_COVERAGE")
        _need(self.categorical_columns or self.numeric_columns, "NO_FEATURES")
        _need(type(self.min_category_count) is int and self.min_category_count > 0,
              "MIN_CATEGORY_COUNT")
        _need(self.rare_category == "zero", "RARE_POLICY")
        _need(self.categorical_missing in {"category", "reject"}, "CATEGORY_MISSING")
        _need(self.unknown_category in {"zero", "reject"}, "UNKNOWN_CATEGORY")
        _need(self.hashing == "none", "HASHING_NOT_IMPLEMENTED")
        _need(self.numeric_missing in {"mean", "zero", "reject"}, "NUMERIC_MISSING")
        _need(self.numeric_transform in {"none", "standardize"}, "NUMERIC_TRANSFORM")
        _need(self.zero_variance in {"unit", "reject"}, "ZERO_VARIANCE")
        _need(type(self.missing_indicators) is bool, "MISSING_INDICATORS")


def _columns(columns, width, reason):
    _need(isinstance(columns, tuple) and len(columns) == len(set(columns)) and
          all(type(c) is int and 0 < c < width for c in columns), reason)


class CTRFullBlock:
    """Disk-backed full input layer, intentionally not a qualified model block."""

    def __init__(self, root, source: SourceSpec, split: SplitSpec,
                 features: FeatureSpec, *, shard_rows=65536, cache_entries=16384):
        self.root = Path(root)
        self.source = source
        self.split = split
        self.features = features
        self.width = 23 if source.profile == "AV" else 40
        split.validate(self.width)
        features.validate(self.width)
        _need(type(shard_rows) is int and shard_rows > 0, "SHARD_ROWS")
        _need(type(cache_entries) is int and 0 <= cache_entries <= 1000000, "CACHE_ENTRIES")
        self.shard_rows = shard_rows
        # Pure lookup acceleration, excluded from scientific/preprocessing spec.
        # A caller may change this memory bound on resume without changing IDs.
        self.cache_entries = cache_entries
        self.spec = dict(schema=SCHEMA, source=asdict(source), split=asdict(split),
                         features=asdict(features), shard_rows=shard_rows,
                         implementation_sha256=hashlib.sha256(
                             Path(__file__).read_bytes()).hexdigest())
        self.spec_sha = _digest(self.spec)

    def prepare_archive(self, rid, path, stop):
        """Verify before and after the existing path-based full_core reader.

        The final verification is inside the iterator, before it reports
        exhaustion. A replaced or modified archive cannot publish artifacts.
        This adds a second archive read and is not an OS isolation mechanism.
        """
        from full_core import full_rows
        path = Path(path)

        def identity():
            stat = path.stat()
            return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

        initial = identity()

        def verify():
            _need(identity() == initial and
                  _file_sha(path, stop) == self.source.archive_sha256 and
                  identity() == initial, "SOURCE_CHANGED")

        verify()

        def verified_rows():
            with contextlib.closing(full_rows(path, self.source.profile, stop)) as rows:
                yield from rows
            verify()

        with contextlib.closing(verified_rows()) as rows:
            return self.prepare_full(rid, rows, stop)

    def prepare_full(self, rid, records, stop):
        """Consume the complete verified raw stream, including during resume.

        Caller verifies archive bytes against SourceSpec.archive_sha256 before
        supplying records. Execution.split_full/FullInputs.rows already do so.
        No models, metrics, tuning, evaluation, or gate updates happen here.
        """
        _need(isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,119}", rid),
              "RUN_ID")
        _check(stop)
        job = self.root / rid
        job.mkdir(parents=True, exist_ok=True)
        _need(not job.is_symlink() and job.resolve().parent == self.root.resolve(), "RUN_PATH")
        with _lock(job / "lock"):
            for temporary in job.glob("raw-write-*.tmp"):
                _need(re.fullmatch(r"raw-write-[0-9a-f]{32}\.tmp", temporary.name) and
                      not temporary.is_symlink() and temporary.is_file(), "RAW_TEMP_PATH")
                temporary.unlink()
            checkpoint = job / "checkpoint.json"
            if checkpoint.exists():
                state = json.loads(checkpoint.read_text(encoding="utf-8"))
                _need(state.get("spec_sha256") == self.spec_sha, "RESUME_SPEC_CHANGED")
                self._verify_raw(job, state, stop)
            else:
                state = dict(spec_sha256=self.spec_sha, consumed=0,
                             stream_sha256=hashlib.sha256().hexdigest(),
                             source_complete=False, materialized=False,
                             counts={p: 0 for p in PARTS}, raw=[])
                _atomic_json(checkpoint, state)
            self._ingest(job, checkpoint, state, records, stop)
            _need(state["source_complete"], "SOURCE_NOT_EXHAUSTED")
            published = job / "artifacts"
            if published.exists():
                manifest = self._verify_artifacts(published, stop)
                _need(manifest["spec_sha256"] == self.spec_sha and
                      manifest["source_stream_sha256"] == state["stream_sha256"],
                      "MATERIALIZATION_BINDING")
                if state["materialized"]:
                    _need(_digest(manifest) == state["manifest_sha256"], "MANIFEST_CHANGED")
            else:
                manifest = self._materialize(job, state, stop)
            state["materialized"] = True
            state["manifest_sha256"] = _digest(manifest)
            _atomic_json(checkpoint, state)
            return dict(schema=SCHEMA, directory=str(published.resolve()),
                        manifest_sha256=_digest(manifest),
                        source_sha256=self.source.archive_sha256,
                        source_stream_sha256=state["stream_sha256"],
                        source_records=state["consumed"], counts=state["counts"],
                        feature_state_sha256=manifest["feature_state_sha256"],
                        training_fingerprint=manifest["training_fingerprint"],
                        source_complete=True, materialized=True,
                        model_admission=False, os_label_isolation=False)

    def _partition(self, row, index, previous):
        spec = self.split
        if spec.axis == "row":
            value = index
        else:
            text = row[spec.column]
            _need(re.fullmatch(r"-?\d+", text), "SPLIT_VALUE")
            value = int(text)
        _need(not spec.require_monotone or previous is None or value >= previous,
              "NONMONOTONE_SOURCE")
        if spec.train_start <= value < spec.validation_start:
            part = "train"
        elif spec.validation_start <= value < spec.test_start:
            part = "validation"
        elif spec.test_start <= value < spec.test_stop:
            part = "test"
        else:
            _need(spec.out_of_range == "exclude", "ROW_OUTSIDE_SPLIT")
            part = "excluded"
        return part, value

    def _verify_raw(self, job, state, stop):
        _need(type(state.get("consumed")) is int and
              0 <= state["consumed"] <= self.source.expected_records, "CHECKPOINT_COUNT")
        counts = {p: 0 for p in PARTS}
        for item in state["raw"]:
            path = job / item["file"]
            _need(path.parent == job and not path.is_symlink(), "RAW_PATH")
            _need(_file_sha(path, stop) == item["sha256"], "RAW_CHANGED")
            _need(item["partition"] in PARTS and item["rows"] > 0, "RAW_METADATA")
            counts[item["partition"]] += item["rows"]
        _need(counts == state["counts"] and sum(counts.values()) == state["consumed"],
              "CHECKPOINT_COUNTS")

    def _ingest(self, job, checkpoint, state, records, stop):
        prefix = state["consumed"]
        prefix_sha = state["stream_sha256"]
        digest = hashlib.sha256()
        pending = {p: [] for p in PARTS}
        previous = None
        count = 0
        for member, row in records:
            _check(stop)
            _need(member == ("train" if self.source.profile == "AV" else "train.txt"),
                  "CTR_MEMBER")
            _need(isinstance(row, (list, tuple)) and len(row) == self.width and
                  all(isinstance(value, str) for value in row) and row[0] in {"0", "1"},
                  "CTR_ROW")
            _need(count < self.source.expected_records, "SOURCE_TOO_LONG")
            part, previous = self._partition(row, count, previous)
            digest.update(_json([member, list(row)]) + b"\n")
            count += 1
            if count <= prefix:
                if count == prefix:
                    _need(digest.hexdigest() == prefix_sha, "RESUME_SOURCE_CHANGED")
                continue
            pending[part].append(_json(dict(index=count - 1, fields=list(row))) + b"\n")
            if count % self.shard_rows == 0:
                self._commit_raw(job, checkpoint, state, pending, count, digest.hexdigest())
        _check(stop)
        _need(count == self.source.expected_records, "SOURCE_TRUNCATED")
        _need(count >= prefix, "RESUME_SOURCE_TRUNCATED")
        if count == prefix:
            _need(digest.hexdigest() == prefix_sha, "RESUME_SOURCE_CHANGED")
        if any(pending.values()):
            self._commit_raw(job, checkpoint, state, pending, count, digest.hexdigest())
        state["source_complete"] = True
        _atomic_json(checkpoint, state)

    def _commit_raw(self, job, checkpoint, state, pending, count, stream_sha):
        for part in PARTS:
            lines = pending[part]
            if not lines:
                continue
            content = b"".join(lines)
            sha = hashlib.sha256(content).hexdigest()
            name = f"raw-{state['consumed']:012d}-{part}-{sha}.jsonl"
            path = job / name
            if path.exists():
                _need(_file_sha(path, lambda: False) == sha, "ORPHAN_RAW_CHANGED")
            else:
                temporary = job / ("raw-write-" + uuid.uuid4().hex + ".tmp")
                try:
                    with temporary.open("xb") as stream:
                        stream.write(content)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
            state["raw"].append(dict(file=name, sha256=sha, rows=len(lines), partition=part))
            state["counts"][part] += len(lines)
            pending[part] = []
        state["consumed"] = count
        state["stream_sha256"] = stream_sha
        _atomic_json(checkpoint, state)

    def _rows(self, job, item, stop):
        count = 0
        with (job / item["file"]).open("rb") as stream:
            for line in stream:
                _check(stop)
                count += 1
                yield json.loads(line)
        _need(count == item["rows"], "SHARD_COUNT")

    def _numeric(self, value):
        if value == "":
            _need(self.features.numeric_missing != "reject", "NUMERIC_MISSING_REJECTED")
            return None
        try:
            number = float(value)
        except ValueError:
            raise ValueError("NUMERIC_VALUE") from None
        _need(math.isfinite(number), "NONFINITE_NUMERIC")
        return number

    def _category(self, value):
        _need(value != "" or self.features.categorical_missing == "category",
              "CATEGORY_MISSING_REJECTED")
        return value

    def _materialize(self, job, state, stop):
        _need(all(state["counts"][p] > 0 for p in PARTS[:3]), "EMPTY_SCIENTIFIC_SPLIT")
        # A partial derived database is scratch, never a resumed fit or result.
        for old in job.glob("build-*"):
            _need(old.is_dir() and not old.is_symlink(), "BUILD_PATH")
            shutil.rmtree(old)
        stage = job / ("build-" + uuid.uuid4().hex)
        stage.mkdir()
        db = sqlite3.connect(stage / "vocabulary.sqlite")
        groups = sqlite3.connect(stage / "groups.sqlite")
        try:
            # Scratch databases can be rebuilt from durable raw checkpoints.
            for connection in (db, groups):
                connection.execute("PRAGMA journal_mode=MEMORY")
                connection.execute("PRAGMA synchronous=OFF")
            db.execute("CREATE TABLE counts(field INTEGER,value TEXT,n INTEGER,"
                       "PRIMARY KEY(field,value)) WITHOUT ROWID")
            db.execute("CREATE TABLE vocabulary(field INTEGER,value TEXT,id INTEGER,"
                       "PRIMARY KEY(field,value)) WITHOUT ROWID")
            groups.execute("CREATE TABLE groups_seen(value TEXT PRIMARY KEY,partition TEXT) WITHOUT ROWID")
            stats = {c: dict(n=0, mean=0.0, m2=0.0, missing=0)
                     for c in self.features.numeric_columns}
            group_count = self._fit(job, state, db, groups, stats, stop)
            numeric = self._numeric_state(stats)
            cursor = db.execute("SELECT field,value,n FROM counts WHERE n>=? ORDER BY field,value",
                                (self.features.min_category_count,))
            field = None
            category_id = 0
            for column, value, _ in cursor:
                _check(stop)
                category_id = category_id + 1 if field == column else 1
                field = column
                db.execute("INSERT INTO vocabulary VALUES(?,?,?)", (column, value, category_id))
            db.commit()
            semantic = hashlib.sha256()
            for row in db.execute("SELECT c.field,c.value,c.n,v.id FROM counts c LEFT JOIN vocabulary v "
                                  "ON c.field=v.field AND c.value=v.value ORDER BY c.field,c.value"):
                _check(stop)
                semantic.update(_json(list(row)) + b"\n")
            feature_state = dict(spec=asdict(self.features), numeric=numeric,
                                 category_counts_sha256=semantic.hexdigest(),
                                 training_records=state["counts"]["train"])
            feature_sha = _digest(feature_state)
            _atomic_json(stage / "feature_state.json", feature_state)
            outputs = self._encode(job, state, stage, db, numeric, stop)
        finally:
            db.close()
            groups.close()
        (stage / "groups.sqlite").unlink()
        files = {}
        for path in sorted(stage.iterdir()):
            _check(stop)
            files[path.name] = _file_sha(path, stop)
            # Windows FlushFileBuffers requires a handle opened for writing.
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
        manifest = dict(schema=SCHEMA, spec=self.spec, spec_sha256=self.spec_sha,
                        source_stream_sha256=state["stream_sha256"],
                        source_complete=True, counts=state["counts"],
                        group_count=group_count, group_policy=self.split.group_policy,
                        feature_state_sha256=feature_sha, outputs=outputs, files=files,
                        training_fingerprint=_digest([feature_sha, outputs["train"]]),
                        model_admission=False, os_label_isolation=False)
        _atomic_json(stage / "manifest.json", manifest)
        _check(stop)
        os.replace(stage, job / "artifacts")
        for path in (job / "artifacts").iterdir():
            path.chmod(0o444)
        return manifest

    def _fit(self, job, state, db, groups, stats, stop):
        for item in state["raw"]:
            part = item["partition"]
            for record in self._rows(job, item, stop):
                row = record["fields"]
                if self.split.group_columns:
                    identity = _json([row[c] for c in self.split.group_columns]).decode("utf-8")
                    previous = groups.execute("SELECT partition FROM groups_seen WHERE value=?",
                                              (identity,)).fetchone()
                    _need(previous is None or previous[0] == part, "GROUP_CROSSES_PARTITION")
                    if previous is None:
                        groups.execute("INSERT INTO groups_seen VALUES(?,?)", (identity, part))
                if part != "train":
                    continue
                db.executemany("INSERT INTO counts VALUES(?,?,1) ON CONFLICT(field,value) "
                               "DO UPDATE SET n=n+1",
                               ((c, self._category(row[c])) for c in self.features.categorical_columns))
                for c in self.features.numeric_columns:
                    value = self._numeric(row[c])
                    s = stats[c]
                    if value is None:
                        s["missing"] += 1
                    else:
                        s["n"] += 1
                        delta = value - s["mean"]
                        s["mean"] += delta / s["n"]
                        s["m2"] += delta * (value - s["mean"])
            db.commit()
            groups.commit()
        return groups.execute("SELECT count(*) FROM groups_seen").fetchone()[0]

    def _numeric_state(self, stats):
        result = {}
        for c, s in stats.items():
            _need(s["n"] > 0 or self.features.numeric_missing == "zero", "NO_TRAIN_NUMERIC")
            variance = max(0.0, s["m2"] / s["n"]) if s["n"] else 0.0
            _need(all(math.isfinite(v) for v in (s["mean"], s["m2"], variance)),
                  "NUMERIC_STAT_OVERFLOW")
            scale = math.sqrt(variance)
            if self.features.numeric_transform == "standardize" and scale == 0:
                _need(self.features.zero_variance == "unit", "ZERO_TRAIN_VARIANCE")
                scale = 1.0
            result[str(c)] = dict(s, population_variance=variance, scale=scale)
        return result

    def _encode(self, job, state, stage, db, numeric, stop):
        outputs = {p: [] for p in PARTS[:3]}
        cache = OrderedDict()

        def category_id(column, value):
            key = (column, value)
            if self.cache_entries and key in cache:
                cache.move_to_end(key)
                return cache[key]
            found = db.execute("SELECT id FROM vocabulary WHERE field=? AND value=?", key).fetchone()
            if found is None and self.features.unknown_category == "reject":
                rare = db.execute("SELECT n FROM counts WHERE field=? AND value=?", key).fetchone()
                _need(rare is not None, "UNKNOWN_CATEGORY_REJECTED")
            answer = found[0] if found else 0
            if self.cache_entries:
                cache[key] = answer
                if len(cache) > self.cache_entries:
                    cache.popitem(last=False)
            return answer

        for item in state["raw"]:
            part = item["partition"]
            if part == "excluded":
                continue
            number = len(outputs[part])
            feature_path = stage / f"{part}-{number:08d}-features.jsonl"
            label_path = stage / f"{part}-{number:08d}-labels.jsonl"
            x_sha, y_sha = hashlib.sha256(), hashlib.sha256()
            with feature_path.open("xb") as fx, label_path.open("xb") as fy:
                for record in self._rows(job, item, stop):
                    row = record["fields"]
                    categories, numbers, missing = [], [], []
                    for c in self.features.categorical_columns:
                        value = self._category(row[c])
                        categories.append(category_id(c, value))
                    for c in self.features.numeric_columns:
                        value = self._numeric(row[c])
                        missing.append(int(value is None))
                        s = numeric[str(c)]
                        if value is None:
                            value = s["mean"] if self.features.numeric_missing == "mean" else 0.0
                        if self.features.numeric_transform == "standardize":
                            value = (value - s["mean"]) / s["scale"]
                        _need(math.isfinite(value), "NONFINITE_FEATURE")
                        numbers.append(value)
                    features = dict(index=record["index"], categorical=categories, numeric=numbers)
                    if self.features.missing_indicators:
                        features["missing"] = missing
                    x = _json(features) + b"\n"
                    y = _json(dict(index=record["index"], label=int(row[0]))) + b"\n"
                    fx.write(x)
                    fy.write(y)
                    x_sha.update(x)
                    y_sha.update(y)
            outputs[part].append(dict(rows=item["rows"], features=feature_path.name,
                                      labels=label_path.name, feature_sha256=x_sha.hexdigest(),
                                      label_sha256=y_sha.hexdigest()))
        return outputs

    def _verify_artifacts(self, directory, stop):
        _need(not directory.is_symlink(), "ARTIFACT_PATH")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        _need(manifest.get("schema") == SCHEMA, "ARTIFACT_SCHEMA")
        _need(set(p.name for p in directory.iterdir()) == set(manifest["files"]) | {"manifest.json"},
              "ARTIFACT_FILE_SET")
        for name, sha in manifest["files"].items():
            path = directory / name
            _need(path.parent == directory and not path.is_symlink(), "ARTIFACT_PATH")
            _need(_file_sha(path, stop) == sha, "ARTIFACT_CHANGED")
        return manifest
