"""Production study dispatch with cell-specific grids and reviewed evidence.

This module supplies no scientific defaults and grants no method qualification.
The legacy all-plan executor and selected releases use distinct approvals. CTR input materializers and model-only components
do not satisfy the scientific block contract by themselves.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sqlite3

from boot import need
from executor_core import Execution, freeze
from thesis import digest, encode


EVIDENCE_KINDS = frozenset(("protocol", "source", "license", "split", "reference", "implementation",
                           "leakage", "metrics", "budget", "isolation", "recovery"))
R01_SPEC_FIELDS = frozenset(("profile", "validation_cut", "validation_end", "final_cut", "final_end", "k",
                           "expected_truth_sha", "grids", "validation_seeds", "final_seeds", "analysis", "resources"))


def sha256_string(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def build_r01_block(root, spec, *, validation_events, final_training, signature, plan_sha,
                    read_freeze, read_truth):
    """Construct the real block from complete explicit settings and supplied rows.

    No source file, positive threshold, window, seed, grid, budget or sampling
    rule is inferred here. The data supplier and reviewed package own them.
    """
    from r01_block import R01Block
    need(type(spec) is dict and set(spec) == R01_SPEC_FIELDS, "FULL_R01_EXPLICIT_SPEC_REQUIRED")
    encode(spec)
    return R01Block(root, **deepcopy(spec), validation_events=validation_events,
                    final_training=final_training, signature=signature, plan_sha=plan_sha,
                    read_freeze=read_freeze, read_truth=read_truth)


def validate_registered_event_pin(pin):
    """Validate declared metadata without touching its source, including truth."""
    need(type(pin) is dict and set(pin) == {"path", "sha256", "rows"}
         and sha256_string(pin["sha256"]) and type(pin["rows"]) is int and pin["rows"] > 0,
         "FULL_EVENT_PIN")
    relative = pin["path"]
    need(type(relative) is str and bool(relative) and "\\" not in relative and ":" not in relative,
         "FULL_EVENT_PATH")
    parts = PurePosixPath(relative)
    need(not parts.is_absolute() and str(parts) == relative
         and all(part not in ("", ".", "..") for part in parts.parts), "FULL_EVENT_PATH")
    return deepcopy(pin)


def registered_event_path(root, pin):
    pin = validate_registered_event_pin(pin)
    parts = PurePosixPath(pin["path"])
    root = Path(root).resolve()
    path = root
    for part in parts.parts:
        path /= part
        need(not path.is_symlink(), "FULL_EVENT_SYMLINK")
    need(path.is_file() and path.resolve().is_relative_to(root), "FULL_EVENT_MISSING")

    return path


def registered_event_identity(path):
    stat = Path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def verify_registered_event_source(root, pin, *, stop=None, max_bytes=None):
    """Verify the complete source SHA cooperatively, without retaining its rows."""
    need(stop is None or callable(stop), "FULL_EVENT_STOP")
    need(max_bytes is None or type(max_bytes) is int and max_bytes > 0, "FULL_EVENT_MEMORY")
    path = registered_event_path(root, pin)
    initial = registered_event_identity(path)
    checksum = hashlib.sha256()
    chunk = 1024 * 1024 if max_bytes is None else min(1024 * 1024, max_bytes)
    with path.open("rb") as stream:
        while True:
            if stop is not None and stop():
                raise InterruptedError()
            value = stream.read(chunk)
            if not value:
                break
            checksum.update(value)
    need(checksum.hexdigest() == pin["sha256"], "FULL_EVENT_SHA256")
    need(registered_event_identity(path) == initial, "FULL_EVENT_CHANGED")
    return path, initial


def registered_event_rows(root, pin, *, stop=None, max_bytes=None):
    """Consume every registered JSONL row, with SHA/count checks before/after.

    max_bytes bounds one raw input line and the hashing buffer when supplied.
    It is not a hard RSS bound for a Python object or the consuming adapter.
    """
    pin = validate_registered_event_pin(pin)
    path, initial = verify_registered_event_source(root, pin, stop=stop, max_bytes=max_bytes)

    def verify():
        need(registered_event_identity(path) == initial, "FULL_EVENT_CHANGED")
        _, current = verify_registered_event_source(root, pin, stop=stop, max_bytes=max_bytes)
        need(current == initial, "FULL_EVENT_CHANGED")

    count = 0
    with path.open("rb") as stream:
        while True:
            if stop is not None and stop():
                raise InterruptedError()
            line = stream.readline() if max_bytes is None else stream.readline(max_bytes + 1)
            if not line:
                break
            need(max_bytes is None or len(line) <= max_bytes, "FULL_EVENT_MEMORY")
            value = json.loads(line)
            need(type(value) is list and len(value) == 4, "FULL_EVENT_ROW")
            count += 1
            need(count <= pin["rows"], "FULL_EVENT_COUNT")
            yield value
    need(count == pin["rows"], "FULL_EVENT_COUNT")
    verify()


def build_registered_r01(root, state, spec, *, plan, signature, history_path, task="R01"):
    """Static release-registry factory; never imports a module named in JSON."""
    need(type(spec) is dict and set(spec) == {"settings", "validation_events", "final_training", "truth"},
         "FULL_REGISTERED_R01_SPEC")
    settings = spec["settings"]
    need(type(settings) is dict and set(settings) == R01_SPEC_FIELDS, "FULL_R01_EXPLICIT_SPEC_REQUIRED")
    profile = settings["profile"]
    need(type(profile) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", profile), "FULL_R01_PROFILE")
    expected_methods = {job[3] for job in plan if job[0] == "validation" and job[1:3] == [task, profile]}
    need(expected_methods and set(settings["grids"]) == expected_methods, "FULL_R01_PROFILE_GRID_SCOPE")
    from r01_registered_block import RegisteredR01Block
    # Stable methods are bound at startup. No event/truth file or cache is opened
    # here; the first real operation supplies its cooperative stop callback.
    return RegisteredR01Block(root, state, spec, task=task, signature=signature, plan_sha=digest(plan),
        read_freeze=StudyFreezeReader(history_path, plan, signature))


class StudyFreezeReader:
    """Read the actual global freeze from Study's existing committed SQLite rows.

    This reader is suitable for R01Block.read_freeze. It reads no hidden labels.
    The complete 68 splits and 538 validation receipts must precede the freeze.
    A caller still needs the separately reviewed evaluation isolation service.
    """
    def __init__(self, path, plan, signature):
        self.path, self.plan, self.signature = Path(path), deepcopy(plan), signature
        self.position = self.plan.index(["freeze"])
        need(self.position == 606 and len(self.plan) == 1214, "FULL_FREEZE_PLAN")

    def __call__(self, rid):
        need(self.path.is_file() and not self.path.is_symlink(), "FULL_STUDY_HISTORY_MISSING")
        uri = self.path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            progress = db.execute("select completed from progress where id=?", (rid,)).fetchone()
            need(progress is not None and type(progress[0]) is int and self.position < progress[0] <= len(self.plan),
                 "FULL_FREEZE_NOT_COMMITTED")
            rows = db.execute("select pos,payload,checksum from results where id=? and pos<=? order by pos",
                              (rid, self.position)).fetchall()
        need(len(rows) == self.position + 1, "FULL_FREEZE_HISTORY_INCOMPLETE")
        history = []
        for expected, (position, payload, checksum) in enumerate(rows):
            job = self.plan[expected]
            need(position == expected and digest([rid, position, job, payload]) == checksum,
                 "FULL_FREEZE_RECEIPT_CORRUPT")
            value = json.loads(payload)
            need(type(value) is dict and set(value) == {"job", "run", "body", "sha"}
                 and value["job"] == job and value["run"] == rid
                 and type(value["body"]) is dict and digest(value["body"]) == value["sha"],
                 "FULL_FREEZE_RESULT_CORRUPT")
            history.append(value)
        expected = freeze(self.plan, [item["body"] for item in history if item["job"][0] == "validation"],
                          self.signature)
        need(history[-1]["body"] == expected, "FULL_FREEZE_SELECTION_CHANGED")
        return deepcopy(expected)


class FullStudyExecutor(Execution):
    """Study-compatible execution of one complete registered scientific package.

    ``blocks[(task, profile)]`` implements prepare, validate_trial_set and analyze.
    For the five FullInputs source profiles, prepare_full replaces prepare.
    ``cell_grids[(task, profile, method)]`` is an ordered configuration dictionary.
    ``isolated.evaluate(rid, key, config, freeze_sha, stop)`` is a separately
    reviewed evaluator; this dispatcher does not create an OS isolation boundary.
    ``report(analysis_bodies, stop)`` receives all 68 analyses in plan order.

    Each evidence record uses artifact=<relative file path>, sha256=<file SHA>.
    The protocol evidence additionally binds protocol_sha256 to the registered
    protocol. reviewed is supplied only by the reviewed release loader, never by
    an HTTP request. The Study 122/122 gate remains authoritative.
    """
    def __init__(self, plan, signature, blocks, cell_grids, evidence, isolated, report, *,
                 root, code_pins, protocol_sha256, reviewed=False, full_inputs=None):
        need(sha256_string(signature) and sha256_string(protocol_sha256), "FULL_RELEASE_SIGNATURE")
        need(type(reviewed) is bool, "FULL_REVIEW_STATUS")
        plan = deepcopy(plan)
        self.keys = [tuple(job[1:]) for job in plan if job[0] == "test"]
        self.block_keys = [tuple(job[1:]) for job in plan if job[0] == "split"]
        methods = {key[2] for key in self.keys}
        need(len(plan) == 1214 and len(self.keys) == len(set(self.keys)) == 538
             and len(methods) == 122 and len(self.block_keys) == len(set(self.block_keys)) == 68,
             "FULL_STUDY_SCOPE")
        canonical_plan = ([["split", *key] for key in self.block_keys]
            + [["validation", *key] for key in self.keys] + [["freeze"]]
            + [["test", *key] for key in self.keys]
            + [["analysis", *key] for key in self.block_keys] + [["report"]])
        need(plan == canonical_plan and set(self.block_keys) == {key[:2] for key in self.keys}, "FULL_STUDY_ORDER")
        need(type(blocks) is dict and set(blocks) <= set(self.block_keys), "FULL_BLOCK_SCOPE")
        need(type(cell_grids) is dict and set(cell_grids) <= set(self.keys), "FULL_GRID_SCOPE")
        need(type(evidence) is dict and set(evidence) <= set(self.keys), "FULL_EVIDENCE_SCOPE")
        self.cell_grids = deepcopy(cell_grids)
        for grid in self.cell_grids.values():
            need(type(grid) is dict and grid and all(type(name) is str and bool(name) and type(params) is dict
                 for name, params in grid.items()), "FULL_EXPLICIT_ORDERED_GRID")
            encode(grid)
        adapters = defaultdict(dict)
        for key, grid in self.cell_grids.items():
            adapters[key[2]][key[:2]] = deepcopy(grid)
        self.root, self.code_pins = Path(root).resolve(), deepcopy(code_pins)
        need(type(code_pins) is dict and code_pins and all(sha256_string(value) for value in code_pins.values()),
             "FULL_CODE_PINS_REQUIRED")
        self.protocol_sha256, self.reviewed = protocol_sha256, reviewed
        self._file_cache = {}
        super().__init__(plan, signature, dict(blocks), dict(adapters), deepcopy(evidence), isolated, report, full_inputs)
        self._runtime_block_keys = tuple(sorted(self.blocks))
        # Keep strong references as well as identity comparisons. Mutable model
        # weights are legitimate; substituting the executable service is not.
        self._runtime_refs = self._runtime_references()
        self._full_input_binding = self._input_binding()
        self._binding = digest([self.plan, self.signature, self.protocol_sha256, self.code_pins,
                                [[list(key), list(grid.items())] for key, grid in sorted(self.cell_grids.items())],
                                [[list(key), row] for key, row in sorted(self.evidence.items())]])
        self._context_binding = self._context_digest()
        self._grid_keys, self._evidence_keys = frozenset(self.cell_grids), frozenset(self.evidence)
        self._cell_bindings = {key: self._cell_digest(key) for key in self._grid_keys | self._evidence_keys}

    def _context_digest(self):
        return digest([str(self.root), self.plan, self.plan_sha, self.keys, self.block_keys,
                       self.signature, self.protocol_sha256, self.code_pins])

    def _cell_digest(self, key):
        grid = self.cell_grids.get(key)
        return digest([None if grid is None else list(grid.items()), self.evidence.get(key)])

    def _unchanged(self, cell=None):
        current = self._runtime_references()
        common = (tuple(sorted(self.blocks)) == self._runtime_block_keys
            and len(current) == len(self._runtime_refs)
            and all(left is right for left, right in zip(current, self._runtime_refs))
            and self._input_binding() == self._full_input_binding
            and self._context_digest() == self._context_binding
            and frozenset(self.cell_grids) == self._grid_keys and frozenset(self.evidence) == self._evidence_keys)
        if not common:
            return False
        if cell is not None:
            return cell in self._cell_bindings and self._cell_digest(cell) == self._cell_bindings[cell]
        return self._binding == digest([self.plan, self.signature, self.protocol_sha256, self.code_pins,
            [[list(key), list(grid.items())] for key, grid in sorted(self.cell_grids.items())],
            [[list(key), row] for key, row in sorted(self.evidence.items())]])

    def _runtime_references(self):
        objects = []

        def bind(value):
            function = getattr(value, "__func__", value)
            objects.extend((getattr(value, "__self__", None), function, getattr(function, "__code__", None)))

        for key in sorted(self.blocks):
            block = self.blocks[key]
            objects.append(block)
            for name in ("prepare", "prepare_full", "validate_trial_set", "predict", "score", "evaluate", "analyze"):
                bind(getattr(block, name, None))
        objects.extend((self.isolated, self.report, self.full_inputs))
        bind(getattr(self.isolated, "evaluate", None))
        bind(getattr(self.isolated, "validate_trial_set", None))
        bind(self.report)
        for name in ("ready", "rows", "snapshot"):
            bind(getattr(self.full_inputs, name, None))
        return tuple(objects)

    def _input_binding(self):
        if self.full_inputs is None:
            return None
        return digest([getattr(self.full_inputs, "sources", None), getattr(self.full_inputs, "keys", None),
                       getattr(self.full_inputs, "signature", None)])

    def _artifact(self, relative, expected):
        if type(relative) is not str or not relative or ":" in relative or "\\" in relative or not sha256_string(expected):
            return False
        parts = PurePosixPath(relative)
        if parts.is_absolute() or any(part in ("", ".", "..") for part in parts.parts):
            return False
        path = self.root
        try:
            for part in parts.parts:
                path = path / part
                if path.is_symlink():
                    return False
            if not path.is_file() or not path.resolve().is_relative_to(self.root):
                return False
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            cached = self._file_cache.get(relative)
            if cached is None or cached[0] != identity:
                with path.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                after = path.stat()
                if identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    return False
                self._file_cache[relative] = identity, actual
            return self._file_cache[relative][1] == expected
        except (OSError, ValueError):
            return False

    def _code_valid(self, cell=None):
        return self._unchanged(cell) and all(self._artifact(path, expected) for path, expected in self.code_pins.items())

    def _block_valid(self, key):
        block = self.blocks.get(key[:2])
        if block is None or not all(callable(getattr(block, name, None))
                                    for name in ("validate_trial_set", "analyze")):
            return False
        if self.full_inputs is not None and key[1] in self.full_inputs.sources:
            return callable(getattr(block, "prepare_full", None))
        return callable(getattr(block, "prepare", None))

    def verify(self, key):
        return self._verify_cell(key, common_checked=False)

    def _verify_cell(self, key, *, common_checked):
        try:
            key = tuple(key)
            row, grid = self.evidence.get(key), self.cell_grids.get(key)
            if key not in self.keys or type(row) is not dict or not grid or not self._block_valid(key):
                return False
            if ((not common_checked and not self._code_valid(cell=key))
                    or not callable(getattr(self.isolated, "evaluate", None)) or not callable(self.report)):
                return False
            if (row.get("key") != list(key) or row.get("plan") != self.plan_sha or row.get("code") != self.signature
                    or row.get("grid") != digest(list(grid.items())) or row.get("protocol_sha256") != self.protocol_sha256):
                return False
            if self.full_inputs is not None and key[1] in self.full_inputs.sources:
                if row.get("source_sha256") != self.full_inputs.sources[key[1]]["sha"]:
                    return False
            records = row.get("records")
            if type(records) is not dict or set(records) != EVIDENCE_KINDS or row.get("review_sha") != digest(records):
                return False
            for kind, record in records.items():
                if (type(record) is not dict or record.get("status") != "PASS" or record.get("key") != list(key)
                        or record.get("kind") != kind or not self._artifact(record.get("artifact"), record.get("sha256"))):
                    return False
                # Calibration reports cannot qualify a scientific implementation.
                if record.get("scope") != "SCIENTIFIC":
                    return False
            reference = records["reference"]
            implementation = records["implementation"]
            return (reference["artifact"] != implementation["artifact"]
                    and reference["sha256"] != implementation["sha256"])
        except (KeyError, TypeError, ValueError, OSError):
            return False

    @property
    def approved(self):
        return (self.reviewed is True and set(self.blocks) == set(self.block_keys)
                and set(self.cell_grids) == set(self.evidence) == set(self.keys)
                and set(self.adapters) == {key[2] for key in self.keys} and len(self.adapters) == 122
                and self._code_valid()
                and all(self._verify_cell(key, common_checked=True) for key in self.keys))

    def status_snapshot(self):
        code_valid = self._code_valid()
        verified = sum(self._verify_cell(key, common_checked=True) for key in self.keys) if code_valid else 0
        blockers = []
        for code, count, text in (
            ("BLOCKS_MISSING", len(self.block_keys) - len(self.blocks), "Не подключены научные блоки"),
            ("GRIDS_MISSING", len(self.keys) - len(self.cell_grids), "Не зарегистрированы явные сетки сочетаний"),
            ("EVIDENCE_INCOMPLETE", len(self.keys) - verified, "Не подтверждены научные свидетельства сочетаний")):
            if count:
                blockers.append(dict(code=code, owner="project", message=text + ": " + str(count)))
        if not self.reviewed:
            blockers.append(dict(code="RELEASE_NOT_REVIEWED", owner="project", message="Научный пакет не принят независимым ревью"))
        if not code_valid:
            blockers.append(dict(code="CODE_PINS_CHANGED", owner="project", message="Код или зарегистрированные привязки изменены"))
        approved = (self.reviewed and code_valid and verified == 538
                    and set(self.blocks) == set(self.block_keys)
                    and set(self.cell_grids) == set(self.evidence) == set(self.keys)
                    and set(self.adapters) == {key[2] for key in self.keys} and len(self.adapters) == 122)
        return dict(protocol_status="REGISTERED" if approved else "DRAFT",
                    adapters_registered=len(self.adapters), evidence_verified=verified, blockers=blockers)

    def validate(self, job, result):
        try:
            if (type(result) is not dict or set(result) != {"job", "run", "body", "sha"}
                    or result["job"] != job or tuple(job) not in self.indices
                    or type(result["run"]) is not str or not result["run"]
                    or type(result["body"]) is not dict or not result["body"]
                    or result["sha"] != digest(result["body"])):
                return False
            body, phase, key = result["body"], job[0], tuple(job[1:])
            if phase == "validation":
                grid = self.cell_grids.get(key)
                if not (grid and body.get("key") == list(key) and body.get("phase") == "validation"
                        and body.get("code") == self.signature and body.get("configs") == list(grid)
                        and type(body.get("trials")) is list and len(body["trials"]) == len(grid)):
                    return False
                for (config, params), trial in zip(grid.items(), body["trials"]):
                    if (type(trial) is not dict or trial.get("config") != config
                            or trial.get("params_sha") != digest(params)
                            or trial.get("status") not in ("OK", "FAILED", "TIMEOUT")
                            or type(trial.get("seconds")) not in (int, float)
                            or not math.isfinite(trial["seconds"]) or trial["seconds"] < 0
                            or (trial["status"] == "OK" and (type(trial.get("value")) not in (int, float)
                                or not math.isfinite(trial["value"])) )):
                        return False
                return True
            if phase == "freeze":
                return (body.get("plan") == self.plan_sha and body.get("code") == self.signature
                        and type(body.get("choices")) is list
                        and [tuple(choice["key"]) for choice in body["choices"]] == self.keys
                        and all(choice.get("config") in self.cell_grids.get(tuple(choice["key"]), {})
                            and choice.get("params_sha") == digest(self.cell_grids[tuple(choice["key"])][choice["config"]])
                            and sha256_string(choice.get("validation")) for choice in body["choices"]))
            if phase == "test":
                return (body.get("key") == list(key) and body.get("config") in self.cell_grids.get(key, {})
                        and sha256_string(body.get("freeze")))
            return True
        except (KeyError, TypeError, ValueError):
            return False

    def execute_interruptible(self, rid, job, previous, stop):
        need(self.approved, "FULL_STUDY_RELEASE_NOT_APPROVED")
        if self.full_inputs is not None:
            need(self.full_inputs.ready(), "FULL_INPUT_REQUIRED")
        return self._dispatch(rid, job, previous, stop)

    def _dispatch(self, rid, job, previous, stop):
        """Internal dispatch; engineering controls may exercise it without admission."""
        if stop():
            raise InterruptedError()
        need(self._code_valid(), "FULL_STUDY_CODE_CHANGED")
        need(type(rid) is str and bool(rid) and len(previous) < len(self.plan)
             and self.plan[len(previous)] == job, "ORDER")
        phase, *key = job

        def fetch(label, *parts):
            index = self.indices[(label, *parts)]
            need(index < len(previous), "DEPENDENCY_NOT_COMMITTED")
            value = previous[index]
            need(self.validate([label, *parts], value) and value["run"] == rid, "DEPENDENCY")
            return deepcopy(value["body"])

        def sealed():
            return freeze(self.plan, [fetch(*step) for step in self.plan if step[0] == "validation"], self.signature)

        if phase == "freeze":
            body = sealed()
        elif phase == "report":
            body = self.report([fetch(*step) for step in self.plan if step[0] == "analysis"], stop)
        else:
            block = self.blocks.get(tuple(key[:2]))
            need(block is not None, "FULL_SCIENTIFIC_BLOCK_MISSING")
            if phase == "split":
                body = (self.split_full(block, rid, key, stop)
                        if self.full_inputs is not None and key[1] in self.full_inputs.sources
                        else block.prepare(rid, stop))
            elif phase == "validation":
                grid = self.cell_grids.get(tuple(key))
                need(grid is not None, "FULL_SCIENTIFIC_GRID_MISSING")
                validate = getattr(self.isolated, "validate_trial_set", block.validate_trial_set)
                body = validate(rid, key, deepcopy(grid), fetch("split", *key[:2]), stop)
            elif phase == "test":
                frozen = fetch("freeze")
                need(frozen == sealed(), "CHANGED_SELECTION")
                choice = next(choice for choice in frozen["choices"] if choice["key"] == key)
                body = self.isolated.evaluate(rid, key, choice["config"], digest(frozen), stop)
                need(type(body) is dict and body.get("key") == key and body.get("config") == choice["config"]
                     and body.get("freeze") == digest(frozen), "TEST_BINDING")
            elif phase == "analysis":
                body = block.analyze([fetch(*step) for step in self.plan if step[0] == "test" and step[1:3] == key], stop)
            else:
                raise ValueError("FULL_STUDY_PHASE")
        need(type(body) is dict and body, "EMPTY_RESULT")
        result = dict(job=deepcopy(job), run=rid, body=deepcopy(body), sha=digest(body))
        need(self.validate(job, result), "FULL_STUDY_OUTPUT")
        return result


def selected_plan(protocol):
    task, profile = protocol["block"]
    methods = protocol["methods"]
    return (
        [["split", task, profile]]
        + [["validation", task, profile, m, c, 17] for m, s in methods.items() for c in s["candidate_order"]]
        + [["freeze"]]
        + [["predict", task, profile, m, seed] for m, s in methods.items() for seed in s["final_seeds"]]
        + [["test", task, profile], ["report"]]
    )


class SelectedExecutor:
    """Registered R01 subset. Keep design, committed predictions and evaluator separate."""

    def __init__(self, root, state, manifest, protocol, signature):
        self.root, self.state = root, state
        self.manifest, self.protocol, self.signature = manifest, protocol, signature
        self.protocol_sha256 = manifest["protocol"]["sha256"]
        self.release_id = protocol["release_id"]
        self.plan = selected_plan(protocol)
        self.profile = protocol["block"][1]
        self.archive = root / "data/mag_verified_cache" / (self.profile+".zip")
        import movies_metrics,retail_metrics
        self.metrics = retail_metrics if self.profile=="OR" else movies_metrics
        self.native = None
        self.methods = protocol["methods"]
        self.cell_grids = {(*protocol["block"], m): s["effective"] for m, s in self.methods.items()}
        self.binding = digest([manifest, protocol, self.plan])
        self.cached = None

    @property
    def approved(self):
        from full_study_approval import EDITIONS
        from boot import sha
        from release_runtime import current

        return (
            self.signature == EDITIONS[self.protocol["edition"]]["sha256"]
            and self.binding == digest([self.manifest, self.protocol, self.plan])
            and current(self)
            and self.native.get("ready") is True
            and self.native["release"] == self.signature
            and self.archive.resolve() == self.archive
            and self.archive.is_file()
            and sha(self.archive) == self.protocol["source"]["sha256"]
        )

    def _history(self, stop):
        metrics = self.metrics

        if self.cached is None:
            self.cached = metrics.read_rows(self.root, self.protocol["pins"]["final_training"], stop)
        return self.cached

    def _view(self, final, stop):
        metrics = self.metrics

        cut = self.protocol["windows"]["final_cut" if final else "validation_cut"]
        if getattr(self, "current", {}).get("cut") != cut:
            self.current = metrics.view(self._history(stop), cut)
        return self.current

    def _private(self, rid, job):
        need(re.fullmatch("[0-9a-f]{32}", rid), "INVALID_STUDY_ID")
        path = self.state / "private" / rid / (str(self.plan.index(job)) + ".json")
        need(path.resolve() == path, "PRIVATE_PATH")
        return path

    def validate(self, job, result):
        from boot import sha

        if not (
            job in self.plan
            and result["job"] == job
            and result["release"] == self.signature
            and result["sha"] == digest(result["body"])
            and result["operation"] == self._operation(job, result["body"])
        ):
            return False
        if job[0] in ("predict", "validation"):
            path = self._private(result["run"], job)
            return path.is_file() and sha(path) == result["body"]["artifact_sha256"]
        return True

    def _operation(self, job, body):
        return digest(
            [self.signature, job, body.get("config"), body.get("params"), self.protocol["pins"]["binding"]]
        )

    def _barrier(self, rid, job, previous):
        from boot import read
        from release_runtime import check_version

        need(
            self.approved and len(previous) < len(self.plan) and job == self.plan[len(previous)],
            "UNREGISTERED_OPERATION",
        )
        check_version(self)
        dbpath = self.state / "thesis.sqlite3"
        with closing(sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True)) as db:
            need(
                db.execute("select state from run where id=?", (rid,)).fetchone() == ("RUNNING",),
                "INACTIVE_STUDY",
            )
            rows = db.execute(
                "select pos,payload,checksum from results where id=? order by pos", (rid,)
            ).fetchall()
        need(len(rows) == len(previous), "MISSING_COMMIT")
        for i, (pos, payload, checksum) in enumerate(rows):
            prev = previous[i]
            need(
                i == pos
                and digest([rid, i, self.plan[i], payload]) == checksum
                and prev == json.loads(payload)
                and prev["run"] == rid
                and self.validate(self.plan[i], prev),
                "UNVERIFIED_COMMIT",
            )
            if prev["job"] == ["freeze"]:
                path = self.state / "seals" / digest([rid, self.signature]) / "freeze.json"
                need(
                    path.resolve() == path and read(path) == prev["body"] == self._freeze(previous[:i]),
                    "UNVERIFIED_FREEZE",
                )

    def _freeze(self, previous):
        selected = {}
        coverages = [v["body"]["coverage"] for v in previous if v["job"][0]=="validation"]
        need(coverages and all(c==coverages[0] for c in coverages),"QUERY_DRIFT")
        for m, s in self.methods.items():
            trials = [v["body"] for v in previous if v["job"][0] == "validation" and v["job"][3] == m]
            need(
                [t["config"] for t in trials] == s["candidate_order"]
                and all(t["coverage"] == trials[0]["coverage"] for t in trials),
                "INCOMPLETE_TRIALS",
            )
            selected[m] = max(trials, key=lambda t: t["metrics"]["nDCG@10"])["config"]
        return dict(selected=selected, validation_sha256=digest(previous), protocol=self.protocol_sha256)

    def _fit(self, rid, job, previous, stop):
        from boot import read, sha
        from final_evaluator import seal
        from release_runtime import run_worker
        metrics = self.metrics

        self._barrier(rid, job, previous)
        need(job[0] in ("validation", "predict"), "UNREGISTERED_FIT")
        final = job[0] == "predict"
        view = self._view(final, stop)
        method, seed = job[3], job[-1]
        config = previous[self.plan.index(["freeze"])]["body"]["selected"][method] if final else job[4]
        params = self.methods[method]["effective"][config]
        private = self._private(rid, job)
        pins = self.protocol["pins"]
        deny = [
            self.archive,
            self.state / "thesis.sqlite3",
            self.root / pins["truth"]["path"],
            self.root / pins["final_training"]["path"],
        ]
        deny.extend(
            self._private(rid, v["job"]) for v in previous if v["job"][0] in ("validation", "predict")
        )
        worker = run_worker(self.state, deny, stop, method=method, params=params, seed=seed, view=view)
        ranks = worker.pop("ranks")
        metrics.check_ranks(view, ranks)
        seal(private, ranks)
        body = dict(
            config=config,
            params=params,
            method=method,
            seed=seed,
            worker=worker,
            artifact=str(private.relative_to(self.state).as_posix()),
            artifact_sha256=sha(private),
        )
        if not final:
            past = self._history(stop)
            labels, body["coverage"] = metrics.targets(
                view,
                past[past[:, 0] >= view["cut"]],
                self.protocol["windows"]["validation_end"],
                self.protocol["coverage"]["validation"],
            )
            body["metrics"], _ = metrics.evaluate(view, read(private), labels)
        return body

    def _test(self, rid, previous, stop):
        from boot import read
        from final_evaluator import seal
        metrics = self.metrics
        from collections import defaultdict

        self._barrier(rid, ["test", *self.protocol["block"]], previous)
        predictions = [v for v in previous if v["job"][0] == "predict"]
        need(
            [v["job"] for v in predictions] == [j for j in self.plan if j[0] == "predict"],
            "PREDICTION_BARRIER",
        )
        seal(self.state / "private" / rid / "predictions.json", [v["sha"] for v in predictions])
        view = self._view(True, stop)
        truth = metrics.read_rows(self.root, self.protocol["pins"]["truth"], stop)
        labels, coverage = metrics.targets(
            view, truth, self.protocol["windows"]["final_end"], self.protocol["coverage"]["test"]
        )
        units = defaultdict(list)
        repeats = []
        for value in predictions:
            job, b = value["job"], value["body"]
            need(self.validate(job, value), "PREDICTION_CHANGED")
            scores, ndcg = metrics.evaluate(view, read(self._private(rid, job)), labels)
            units[b["method"]].append(ndcg)
            repeats.append(dict(method=b["method"], config=b["config"], seed=b["seed"], metrics=scores))
        means = {
            m: {
                k: sum(r["metrics"][k] for r in repeats if r["method"] == m) / len(units[m])
                for k in self.protocol["metrics"]
            }
            for m in self.methods
        }
        return dict(
            means=means,
            repeats=repeats,
            coverage=coverage,
            comparisons=metrics.contrasts(units, self.protocol["analysis"], stop),
            result_type="INDEPENDENT_FINAL",
        )

    def execute_interruptible(self, rid, job, previous, stop):
        import time
        from release_runtime import resources
        from r01_sources import prepare

        start = time.monotonic()
        if job[0] not in ("validation", "predict", "test"):
            self._barrier(rid, job, previous)
        resources(self.state, True)
        phase = job[0]
        if phase == "split":

            def guard():
                if time.monotonic() - guard.last > 1:
                    resources(self.state)
                    guard.last = time.monotonic()
                return stop()

            guard.last = start
            p = self.protocol
            pins = prepare(self.root, self.profile, p["source"], p["windows"], guard)
            need(pins == p["pins"], "SPLIT_PIN_MISMATCH")
            body = dict(counts=pins["counts"], inputs=pins["binding"], source=p["source"]["sha256"])
        elif phase in ("validation", "predict"):
            body = self._fit(rid, job, previous, stop)
        elif phase == "freeze":
            body = self._freeze(previous)
        elif phase == "test":
            body = self._test(rid, previous, stop)
        else:
            body = dict(
                previous[-1]["body"],
                limitations=self.protocol["limitations"],
                citation=self.protocol["citation"],
                protocol_sha256=self.protocol_sha256,
            )
        resources(self.state)
        return dict(
            run=rid,
            job=job,
            release=self.signature,
            body=body,
            sha=digest(body),
            operation=self._operation(job, body),
            seconds=time.monotonic() - start,
        )
