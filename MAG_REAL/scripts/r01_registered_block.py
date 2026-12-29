"""Stable lazy R01 block with immutable, pinned disk-backed input caches.

Construction validates the complete declared design without reading event files.
Only an actual operation imports/opens train inputs. The private truth callback
opens truth only when R01Block calls it after its prediction barrier. This is not
an operating-system isolation boundary or a scientific admission mechanism.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import threading
import time
import uuid
from importlib.metadata import PackageNotFoundError, version

from boot import need
from thesis import digest, encode
from r01_block import (R01Block, ANALYSIS_PARAMS, RESOURCE_PARAMS, SUPPORTED_METHODS,
                       LIBRARY_METHODS, NATIVE_METHODS)
from r01_adapters import dependencies
from r01_library_contract import DEPENDENCIES as LIBRARY_DEPENDENCIES
from r01_event_store import EventRows
from full_study_executor import (R01_SPEC_FIELDS, sha256_string, registered_event_rows,
    validate_registered_event_pin, registered_event_path, registered_event_identity,
    verify_registered_event_source)


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_settings(settings):
    """Data-independent R01 constructor checks; no dependency/data discovery."""
    need(type(settings) is dict and set(settings) == R01_SPEC_FIELDS, "FULL_R01_EXPLICIT_SPEC_REQUIRED")
    encode(settings)
    p = settings
    need(type(p["profile"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", p["profile"]),
         "FULL_R01_PROFILE")
    need(all(_number(p[key]) for key in ("validation_cut", "validation_end", "final_cut", "final_end"))
         and p["validation_cut"] < p["validation_end"] <= p["final_cut"] < p["final_end"], "R01_WINDOWS")
    need(type(p["k"]) is int and p["k"] > 0, "R01_K")
    need(sha256_string(p["expected_truth_sha"]), "R01_TRUTH_COMMITMENT")
    resources = p["resources"]
    need(type(resources) is dict and set(resources) == RESOURCE_PARAMS and "max_bytes" in resources
         and all(type(resources[key]) is int and resources[key] > 0 for key in RESOURCE_PARAMS - {"max_seconds"})
         and _number(resources["max_seconds"]) and resources["max_seconds"] > 0, "R01_RESOURCES")
    grids = p["grids"]
    need(type(grids) is dict and grids and set(grids) <= SUPPORTED_METHODS, "R01_GRIDS")
    for method, grid in grids.items():
        need(type(grid) is dict and grid, "R01_GRID")
        for name, params in grid.items():
            need(type(name) is str and bool(name), "R01_CONFIG")
            R01Block._check_params(method, params)
    need(type(p["validation_seeds"]) is dict and type(p["final_seeds"]) is dict
         and set(p["validation_seeds"]) == set(p["final_seeds"]) == set(grids), "R01_SEEDS")
    for method in grids:
        seed, repeats = p["validation_seeds"][method], p["final_seeds"][method]
        need(type(seed) is int and seed >= 0 and type(repeats) in (tuple, list) and repeats
             and all(type(value) is int and value >= 0 for value in repeats)
             and len(set(repeats)) == len(repeats), "R01_SEEDS")
    analysis = p["analysis"]
    need(type(analysis) is dict and set(analysis) == ANALYSIS_PARAMS, "R01_ANALYSIS")
    contrasts = analysis["contrasts"]
    need(type(analysis["baseline"]) is str and analysis["baseline"] in grids
         and type(contrasts) in (list, tuple) and all(type(method) is str and method in grids for method in contrasts)
         and analysis["baseline"] not in contrasts and len(contrasts) == len(set(contrasts))
         and _number(analysis["alpha"]) and 0 < analysis["alpha"] < 1
         and type(analysis["draws"]) is int and analysis["draws"] > 0
         and type(analysis["seed"]) is int and analysis["seed"] >= 0, "R01_ANALYSIS")
    return deepcopy(settings)


def _references(value, names):
    references = [value]
    for name in names:
        method = getattr(value, name)
        function = getattr(method, "__func__", method)
        references.extend((getattr(method, "__self__", None), function, getattr(function, "__code__", None)))
    return tuple(references)


def package_versions(grids):
    """Preserve the previous eager dependency preflight without model imports."""
    packages = {"numpy", "scipy"}
    if set(grids) & LIBRARY_METHODS:
        packages.update(LIBRARY_DEPENDENCIES)
    for method in set(grids) & NATIVE_METHODS:
        packages.update(dependencies(method))
    try:
        return {name: version(name) for name in sorted(packages)}
    except PackageNotFoundError as error:
        raise RuntimeError("R01_OPTIONAL_DEPENDENCY:" + str(error)) from error


class RegisteredR01Block:
    """One stable dispatch object; data and the backend are materialized lazily."""
    _METHODS = ("prepare", "validate_trial_set", "evaluate", "analyze")

    def __init__(self, source_root, state, spec, *, signature, plan_sha, read_freeze, task='R01'):
        need(type(spec) is dict and set(spec) == {"settings", "validation_events", "final_training", "truth"},
             "FULL_REGISTERED_R01_SPEC")
        self._spec = deepcopy(spec)
        settings = validate_settings(self._spec["settings"])
        for role in ("validation_events", "final_training", "truth"):
            validate_registered_event_pin(self._spec[role])
            need(self._spec[role]["rows"] <= settings["resources"]["max_events"], "R01_EVENT_LIMIT")
        need(sha256_string(signature) and sha256_string(plan_sha) and callable(read_freeze), "FULL_R01_BINDING")
        self._source_root = Path(source_root).resolve()
        state = Path(state).resolve()
        need(state.is_relative_to(self._source_root), "FULL_R01_STATE_PATH")
        need(task in {"R01","R02"},"RANKING_TASK")
        self.task=task
        self.root = state / "full_study" / task / settings["profile"]
        self.signature, self.plan_sha = signature, plan_sha
        self._spec_sha = digest(self._spec)
        self._settings = settings
        self._packages = package_versions(settings["grids"])
        self._freeze_reader = read_freeze
        self._binding = digest([self.task,str(self._source_root), str(self.root), signature, plan_sha, self._spec, self._packages])
        self._factory = R01Block
        self._factory_refs = _references(self._factory, ("__init__", *self._METHODS))
        self._reader_ref = read_freeze
        self._delegate = self._delegate_ref = None
        self._delegate_refs = None
        self._data_refs = self._data_binding = None
        self._sources, self._stores, self._receipts = {}, {}, {}
        self._lock = threading.RLock()
        self._operation_stop = None

    @property
    def profile(self):
        return self._settings["profile"]

    @property
    def grids(self):
        return deepcopy(self._settings["grids"])

    @property
    def loaded(self):
        return self._delegate is not None

    def _guard(self):
        need(self._binding == digest([self.task,str(self._source_root), str(self.root), self.signature,
                                      self.plan_sha, self._spec, self._packages])
             and self._settings == self._spec["settings"] and self._freeze_reader is self._reader_ref,
             "FULL_R01_CHANGED_BINDING")
        current = _references(self._factory, ("__init__", *self._METHODS))
        need(len(current) == len(self._factory_refs)
             and all(a is b for a, b in zip(current, self._factory_refs)), "FULL_R01_CHANGED_RUNTIME")
        need(self._delegate is self._delegate_ref, "FULL_R01_CHANGED_RUNTIME")
        if self._delegate is not None:
            current = _references(self._delegate, (*self._METHODS, "read_freeze", "read_truth"))
            need(all(a is b for a, b in zip(current, self._delegate_refs)), "FULL_R01_CHANGED_RUNTIME")
            current, binding = self._input_binding(self._delegate)
            need(len(current) == len(self._data_refs)
                 and all(a is b for a, b in zip(current, self._data_refs)) and binding == self._data_binding,
                 "FULL_R01_CHANGED_INPUTS")
            truth = self._delegate._truth_memory
            need(type(truth) is dict and (not truth or isinstance(self._stores.get("truth"), EventRows)
                 and all(rows is self._stores["truth"] for rows in truth.values())),
                 "FULL_R01_CHANGED_TRUTH_CACHE")
        for role, (path, stamp) in self._sources.items():
            need(registered_event_path(self._source_root, self._spec[role]) == path
                 and registered_event_identity(path) == stamp, "FULL_EVENT_CHANGED")
        for store in self._stores.values():
            # The EventRows binding property checks the immutable file stamp.
            store.binding
        for path, stamp in self._receipts.values():
            need(not path.is_symlink() and path.is_file() and registered_event_identity(path) == stamp,
                 "FULL_R01_CACHE_RECEIPT_CHANGED")

    @staticmethod
    def _input_binding(delegate):
        validation = delegate.validation
        rows = (delegate.events, delegate.past, validation.train, validation.validation)
        need(all(isinstance(value, EventRows) for value in rows), "FULL_R01_CHANGED_INPUTS")
        references = (delegate.events, delegate.past, validation, validation.train, validation.validation,
                      *_references(validation, ("prepare", "validate_trial_set")))
        binding = digest([
            [[str(value.path), value.binding] for value in rows],
            str(validation.root), validation.k, validation.cut, validation.signature,
            validation.max_bytes, validation.info,
        ])
        return references, binding

    def _cache_directory(self):
        target = self.root / "events"
        path = self._source_root
        for part in target.relative_to(self._source_root).parts:
            path /= part
            need(not path.is_symlink(), "FULL_R01_CACHE_PATH")
            path.mkdir(exist_ok=True)
            need(path.is_dir(), "FULL_R01_CACHE_PATH")
        return target

    def _cache_identity(self, role):
        return dict(schema=1, purpose="REGISTERED_R01_EVENT_CACHE", profile=self.profile, role=role,
                    spec_sha256=self._spec_sha, plan_sha256=self.plan_sha, code=self.signature,
                    source=deepcopy(self._spec[role]))

    def _window(self, role):
        p = self._settings
        return dict(start=p["final_cut"] if role == "truth" else None,
                    end=p["validation_end"] if role == "validation_events"
                        else p["final_end"] if role == "truth" else p["final_cut"])

    def _read_cache(self, receipt, key, identity, role, stop):
        need(receipt.is_file() and not receipt.is_symlink(), "FULL_R01_CACHE_RECEIPT")
        stamp = registered_event_identity(receipt)
        maximum = self._settings["resources"]["max_bytes"]
        with receipt.open("rb") as stream:
            raw = stream.read(maximum + 1)
        need(len(raw) <= maximum, "FULL_R01_CACHE_MEMORY")
        value = json.loads(raw)
        need(type(value) is dict and set(value) == {"body", "sha256"}
             and type(value["body"]) is dict and digest(value["body"]) == value["sha256"],
             "FULL_R01_CACHE_RECEIPT")
        body = value["body"]
        need(set(body) == {"schema", "cache_key", "identity", "database", "binding"}
             and type(body["schema"]) is int and body["schema"] == 1
             and body["cache_key"] == key and body["identity"] == identity
             and type(body["database"]) is str
             and re.fullmatch(re.escape(key) + r"\.[0-9a-f]{32}\.sqlite", body["database"]),
             "FULL_R01_CACHE_RECEIPT")
        binding = body["binding"]
        need(type(binding) is dict and binding.get("identity") == identity
             and binding.get("source_window") == binding.get("view_window") == self._window(role),
             "FULL_R01_CACHE_RECEIPT")
        store = EventRows.open(receipt.parent / body["database"], binding=binding, stop=stop)
        counts, resources = store.counts_for(stop), self._settings["resources"]
        need(counts["events"] == self._spec[role]["rows"] and counts["events"] <= resources["max_events"]
             and counts["users"] <= resources["max_users"] and counts["items"] <= resources["max_items"],
             "FULL_R01_CACHE_COUNTS")
        need(registered_event_identity(receipt) == stamp, "FULL_R01_CACHE_RECEIPT_CHANGED")
        return store, stamp

    def _publish_receipt(self, receipt, body, stop):
        raw = encode(dict(body=body, sha256=digest(body))).encode("utf-8")
        need(len(raw) <= self._settings["resources"]["max_bytes"], "FULL_R01_CACHE_MEMORY")
        temporary = receipt.with_name(receipt.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            if stop():
                raise InterruptedError()
            try:
                # The commit is create-only on both POSIX and Windows. No old
                # cache or receipt is replaced if another process won the race.
                os.link(temporary, receipt)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)

    def _event_rows(self, role, stop):
        if role in self._stores:
            self._guard()
            return self._stores[role]
        resources = self._settings["resources"]
        identity = self._cache_identity(role)
        key = digest(identity)
        directory = self._cache_directory()
        receipt = directory / (key + ".json")
        pin = self._spec[role]
        if receipt.exists() or receipt.is_symlink():
            path, stamp = verify_registered_event_source(self._source_root, pin, stop=stop,
                                                        max_bytes=resources["max_bytes"])
            store, receipt_stamp = self._read_cache(receipt, key, identity, role, stop)
        else:
            path = registered_event_path(self._source_root, pin)
            stamp = registered_event_identity(path)
            store = EventRows.create(directory / (key + "." + uuid.uuid4().hex + ".sqlite"),
                registered_event_rows(self._source_root, pin, stop=stop, max_bytes=resources["max_bytes"]),
                stop=stop, max_events=resources["max_events"], max_users=resources["max_users"],
                max_items=resources["max_items"], identity=identity, **self._window(role))
            need(registered_event_path(self._source_root, pin) == path
                 and registered_event_identity(path) == stamp, "FULL_EVENT_CHANGED")
            body = dict(schema=1, cache_key=key, identity=identity, database=store.path.name, binding=store.binding)
            self._publish_receipt(receipt, body, stop)
            # Check the durable commit, including a concurrent winner's cache.
            store, receipt_stamp = self._read_cache(receipt, key, identity, role, stop)
        need(registered_event_identity(path) == stamp, "FULL_EVENT_CHANGED")
        self._sources[role], self._stores[role] = (path, stamp), store
        self._receipts[role] = (receipt, receipt_stamp)
        return store

    def _truth_reader(self, rid):
        need(self._operation_stop is not None, "FULL_R01_NO_ACTIVE_OPERATION")
        return self._event_rows("truth", self._operation_stop)

    def _materialize(self, stop):
        if self._delegate is None:
            events = self._event_rows("validation_events", stop)
            past = self._event_rows("final_training", stop)
            delegate = self._factory(self.root, task=self.task, **deepcopy(self._settings), validation_events=events,
                final_training=past, signature=self.signature, plan_sha=self.plan_sha,
                read_freeze=self._freeze_reader, read_truth=self._truth_reader, construction_stop=stop)
            need(delegate.design["packages"] == self._packages, "FULL_R01_DEPENDENCIES_CHANGED")
            data_refs, data_binding = self._input_binding(delegate)
            self._delegate = self._delegate_ref = delegate
            self._delegate_refs = _references(delegate, (*self._METHODS, "read_freeze", "read_truth"))
            self._data_refs, self._data_binding = data_refs, data_binding
        return self._delegate

    def _call(self, name, args, stop):
        need(callable(stop), "R01_STOP")
        with self._lock:
            self._guard()
            started = time.monotonic()
            def guarded():
                if stop():
                    return True
                if time.monotonic() - started > self._settings["resources"]["max_seconds"]:
                    raise TimeoutError("R01_COOPERATIVE_TIME_LIMIT")
                return False
            if guarded():
                raise InterruptedError()
            self._operation_stop = guarded
            try:
                result = getattr(self._materialize(guarded), name)(*args, guarded)
                self._guard()
                return result
            finally:
                self._operation_stop = None

    def prepare(self, rid, stop):
        # Auto-convert only the explicitly pinned layout of the registered
        # two-window design. Existing external event pins retain their contract.
        if self.task=="R02":
            from r02_sources import prepare, FOLDS
            need(all(self._settings[k]==v for k,v in FOLDS.items()),"STATIC_FOLDS")
            receipt=prepare(self._source_root,self.profile,stop)
            need(all(receipt[k]==self._spec[k] for k in ("validation_events","final_training","truth"))
                 and receipt["expected_truth_sha"]==self._settings["expected_truth_sha"],"STATIC_PINS")
        elif self._spec["validation_events"]["path"].startswith("data/r01_prepared/"):
            from r01_sources import prepare
            from boot import read, EXT
            windows = {k:self._settings[k] for k in ("validation_cut", "validation_end", "final_cut", "final_end")}
            source = read(EXT / "science/windows.json")[self.profile]
            receipt = prepare(self._source_root, self.profile, source, windows, stop)
            need(all(receipt[k] == self._spec[k] for k in ("validation_events", "final_training", "truth"))
                 and receipt["expected_truth_sha"] == self._settings["expected_truth_sha"], "R01_PREPARED_PIN")
        return self._call("prepare", (rid,), stop)

    def validate_trial_set(self, rid, key, grid, split, stop):
        return self._call("validate_trial_set", (rid, key, grid, split), stop)

    def evaluate(self, rid, key, config, freeze, stop):
        return self._call("evaluate", (rid, key, config, freeze), stop)

    def analyze(self, values, stop):
        return self._call("analyze", (values,), stop)
