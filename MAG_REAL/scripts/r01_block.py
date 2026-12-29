"""Executable R01 block on explicit, registered inputs.

This composes existing implementations; it grants no scientific admission and
provides no operating-system isolation. Time limits are cooperative, per call.
The caller supplies the complete freeze and a private truth reader. All selected
predictions in this block become durable before that reader can be called.
"""

import copy
import hashlib
import json
import math
import sqlite3
import time
from collections import Counter
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from executor_core import digest, encode, need, predict_catalog
from outcome_core import R01Outcome, analyze as analyze_outcomes
from validation_core import R01Validation
from r01_event_store import EventRows, streaming_digest
from r01_adapters import (METHODS as NATIVE_METHODS, all_source_files,
                          dependencies, validate_parameters as validate_native_parameters)
from r01_library_contract import (DEPENDENCIES as LIBRARY_DEPENDENCIES,
                                  request_binding as library_request_binding,
                                  validate_parameters as validate_library_parameters)


CORE_METHODS = frozenset(
    ("MostPopular", "ItemKNN", "UserKNN", "EASE", "PureSVD", "iALS", "BPR-MF")
)
LIBRARY_METHODS = frozenset(("NeuMF", "RecVAE", "DiffRec", "NGCF"))
SUPPORTED_METHODS = CORE_METHODS | LIBRARY_METHODS | NATIVE_METHODS
CORE_PARAMS = frozenset(("k", "rank", "alpha", "reg", "steps", "lr", "max_bytes"))
LIBRARY_PARAMS = frozenset(("epochs", "batch", "params", "gpu"))
RESOURCE_PARAMS = frozenset(("max_events", "max_users", "max_items", "max_seconds", "max_bytes"))
ANALYSIS_PARAMS = frozenset(("baseline", "contrasts", "alpha", "draws", "seed"))
INTEGRITY_ERRORS = frozenset(("CORRUPT_RESULT", "LOST_RESULT", "CHANGED_REQUEST", "WRITER"))


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _integer(value, minimum):
    return type(value) is int and value >= minimum


def _json_copy(value):
    # Reject NaN, infinity and non-JSON parameters before creating any checkpoint.
    json.dumps(value, allow_nan=False)
    return copy.deepcopy(value)


class _Receipts:
    """Immutable checksummed receipts; raw final labels are never written here."""

    def __init__(self, path, design):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "create table if not exists receipts "
                "(name text primary key, payload text not null, checksum text not null)"
            )
        self.put("design", design)

    def get(self, name):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "select payload,checksum from receipts where name=?", (name,)
            ).fetchone()
        if row is None:
            return None
        body = json.loads(row[0])
        need(digest(body) == row[1], "R01_CORRUPT_RECEIPT")
        return body

    def put(self, name, body):
        payload, checksum = encode(body), digest(body)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "insert or ignore into receipts values(?,?,?)",
                (name, payload, checksum),
            )
            row = db.execute(
                "select payload,checksum from receipts where name=?", (name,)
            ).fetchone()
            need(row == (payload, checksum), "R01_CHANGED_RECEIPT:" + name)
        return body


class R01Block:
    """Execution block and evaluator for the explicit registered R01 routes.

    Every constructor argument is mandatory. ``grids`` excludes seed. For core
    routes every parameter of ranking_core.fit must be explicit, including the
    parameters that its shared validation checks require. Optional library routes
    require epochs, batch, params and gpu. No dependency is installed here.
    Random uses an empty fixed-rule parameter dictionary. SLIM requires l1, l2,
    tolerance, max_iter and max_bytes. Seeds are always separate and explicit.
    Graph, cluster, temporal and neural adapters define their complete parameter
    sets in r01_adapters. Their registration here does not grant scientific admission.

    ``read_freeze(rid)`` returns the complete global freeze body. ``read_truth(rid)``
    yields timestamp/user/item/positive rows. ``expected_truth_sha`` is the digest
    of those rows with boolean labels canonicalized to integer zero/one, committed
    by the data supplier before this block is constructed. ``final_training`` contains
    all validation input rows, plus only any explicitly supplied later past. The caller
    owns data loading, licensing, scientific approval and external isolation.
    """

    def __init__(
        self,
        root,
        *,
        profile,
        validation_events,
        validation_cut,
        validation_end,
        final_training,
        final_cut,
        final_end,
        k,
        signature,
        plan_sha,
        expected_truth_sha,
        grids,
        validation_seeds,
        final_seeds,
        analysis,
        resources,
        read_freeze,
        read_truth,
        construction_stop=None,
        task='R01',
    ):
        construction_stop = (lambda: False) if construction_stop is None else construction_stop
        need(callable(construction_stop), "R01_STOP")
        if construction_stop():
            raise InterruptedError()
        need(type(profile) is str and bool(profile), "R01_PROFILE")
        need(type(signature) is str and bool(signature), "R01_CODE")
        need(
            type(plan_sha) is str
            and len(plan_sha) == 64
            and all(c in "0123456789abcdef" for c in plan_sha),
            "R01_PLAN",
        )
        need(
            type(expected_truth_sha) is str and len(expected_truth_sha) == 64
            and all(c in "0123456789abcdef" for c in expected_truth_sha),
            "R01_TRUTH_COMMITMENT",
        )
        need(
            all(_number(t) for t in (validation_cut, validation_end, final_cut, final_end))
            and validation_cut < validation_end <= final_cut < final_end,
            "R01_WINDOWS",
        )
        need(_integer(k, 1), "R01_K")
        need(callable(read_freeze) and callable(read_truth), "R01_READERS")
        need(type(resources) is dict and set(resources) == RESOURCE_PARAMS, "R01_RESOURCES")
        need(
            all(_integer(resources[n], 1) for n in RESOURCE_PARAMS - {"max_seconds"})
            and _number(resources["max_seconds"])
            and resources["max_seconds"] > 0,
            "R01_RESOURCES",
        )
        need(type(grids) is dict and grids, "R01_GRIDS")
        need(set(grids) <= SUPPORTED_METHODS, "R01_UNSUPPORTED_METHOD")
        for method, grid in grids.items():
            need(type(grid) is dict and grid, "R01_GRID")
            for name, params in grid.items():
                need(type(name) is str and bool(name), "R01_CONFIG")
                self._check_params(method, params)
        need(
            type(validation_seeds) is dict
            and type(final_seeds) is dict
            and set(validation_seeds) == set(final_seeds) == set(grids),
            "R01_SEEDS",
        )
        for method in grids:
            seeds = final_seeds[method]
            need(
                _integer(validation_seeds[method], 0)
                and type(seeds) in (tuple, list)
                and seeds
                and all(_integer(s, 0) for s in seeds)
                and len(set(seeds)) == len(seeds),
                "R01_SEEDS",
            )
        need(type(analysis) is dict and set(analysis) == ANALYSIS_PARAMS, "R01_ANALYSIS")
        contrasts = analysis["contrasts"]
        need(
            type(analysis["baseline"]) is str
            and analysis["baseline"] in grids
            and type(contrasts) in (list, tuple)
            and all(type(m) is str and m in grids for m in contrasts)
            and analysis["baseline"] not in contrasts
            and len(contrasts) == len(set(contrasts))
            and _number(analysis["alpha"])
            and 0 < analysis["alpha"] < 1
            and _integer(analysis["draws"], 1)
            and _integer(analysis["seed"], 0),
            "R01_ANALYSIS",
        )
        need(task in {"R01","R02"}, "RANKING_TASK")
        self.task = task
        self.root, self.profile = Path(root), profile
        self.signature, self.plan_sha = signature, plan_sha
        self.expected_truth_sha = expected_truth_sha
        self.k, self.cut, self.end = k, final_cut, final_end
        self.grids = _json_copy(grids)
        self.validation_seeds = _json_copy(validation_seeds)
        self.final_seeds = {m: list(final_seeds[m]) for m in grids}
        self.analysis_settings = _json_copy(analysis)
        self.resources = _json_copy(resources)
        self.read_freeze, self.read_truth = read_freeze, read_truth
        self._truth_memory = {}
        self._truth_bindings = {}
        self.events = self._rows(validation_events, None, validation_end, construction_stop)
        self.past = self._rows(final_training, None, final_cut, construction_stop)
        disk_rows = isinstance(self.events, EventRows) or isinstance(self.past, EventRows)
        if disk_rows:
            need(isinstance(self.events, EventRows) and isinstance(self.past, EventRows),
                 "R01_MIXED_STORAGE")
            need(self.events.same_multiset(self.past.window(None, validation_end), stop=construction_stop),
                 "R01_REFIT_HISTORY")
        else:
            need(Counter(r for r in self.past if r[0] < validation_end) == Counter(self.events),
                 "R01_REFIT_HISTORY")
        need(self._id_types(self.events) == self._id_types(self.past), "R01_ID_TYPE")
        packages = ["numpy", "scipy"]
        if set(grids) & LIBRARY_METHODS:
            packages += list(LIBRARY_DEPENDENCIES)
        for method in set(grids) & NATIVE_METHODS:
            packages.extend(dependencies(method))
        packages = sorted(set(packages))
        try:
            versions = {name: version(name) for name in packages}
        except PackageNotFoundError as exc:
            raise RuntimeError("R01_OPTIONAL_DEPENDENCY:" + str(exc)) from exc
        source_names = set((
            "r01_block.py", "validation_core.py", "outcome_core.py", "executor_core.py",
            "ranking_core.py", "ease_disk.py", "study_metrics.py", "library_catalog.py", "library_engine.py",
            "r01_library_contract.py",
            "r01_native_adapters.py", "r01_event_store.py", "r01_sql_metrics.py",
        )) | set(all_source_files())
        sources = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in sorted(source_names)
        }
        self.design = dict(
            block=[task, profile], code=signature, plan=plan_sha,
            windows=[validation_cut, validation_end, final_cut, final_end], k=k,
            validation_events=streaming_digest(self.events, stop=construction_stop),
            final_training=streaming_digest(self.past, stop=construction_stop),
            expected_truth_sha=expected_truth_sha,
            grids=[[m, [[c, p] for c, p in g.items()]] for m, g in self.grids.items()],
            validation_seeds=self.validation_seeds, final_seeds=self.final_seeds,
            analysis=self.analysis_settings, resources=self.resources,
            sources=sources, packages=versions, library_requests=self._library_requests(),
        )
        self.design_sha = digest(self.design)
        self.validation = R01Validation(
            self.root / "validation", self.events, validation_cut, validation_end, k, signature,
            max_bytes=self.resources["max_bytes"], construction_stop=construction_stop, task=task,
        )
        self._input_refs = self._inputs()
        self._input_bindings = self._disk_bindings()
        self._validation_settings_sha = self._validation_settings_digest()
        self._settings_sha = self._settings_digest()

    @staticmethod
    def _check_params(method, params):
        need(type(params) is dict, "R01_PARAMETERS")
        if method in CORE_METHODS:
            need(set(params) == CORE_PARAMS, "R01_EXPLICIT_CORE_PARAMETERS")
            need(
                all(_integer(params[n], 1) for n in ("k", "rank", "steps", "max_bytes"))
                and all(_number(params[n]) and params[n] > 0 for n in ("reg", "lr"))
                and _number(params["alpha"]) and params["alpha"] >= 0,
                "R01_PARAMETERS",
            )
        elif method in NATIVE_METHODS:
            validate_native_parameters(method, params)
        else:
            need(set(params) == LIBRARY_PARAMS, "R01_EXPLICIT_LIBRARY_PARAMETERS")
            need(
                _integer(params["epochs"], 1) and _integer(params["batch"], 1)
                and type(params["params"]) is dict and bool(params["params"])
                and type(params["gpu"]) is bool,
                "R01_PARAMETERS",
            )
            validate_library_parameters(method, params["params"])
        _json_copy(params)

    def _rows(self, source, start, end, stop=None):
        if isinstance(source, EventRows):
            if stop is not None and stop():
                raise InterruptedError()
            checked_stop = (lambda: False) if stop is None else stop
            source.validate_window(start, end, stop=checked_stop)
            counts = source.counts_for(checked_stop)
            need(counts["events"] > 0, "R01_EMPTY_INPUT")
            need(counts["events"] <= self.resources["max_events"], "R01_EVENT_LIMIT")
            need(counts["users"] <= self.resources["max_users"]
                 and counts["items"] <= self.resources["max_items"], "R01_DIMENSION_LIMIT")
            if stop is not None and stop():
                raise InterruptedError()
            return source
        rows = []
        for row in source:
            if stop is not None and stop():
                raise InterruptedError()
            need(type(row) in (tuple, list) and len(row) == 4, "R01_ROW")
            t, user, item, positive = row
            need(
                _number(t) and t < end and (start is None or t >= start)
                and type(positive) in (bool, int) and positive in (0, 1)
                and type(user) in (str, int) and type(item) in (str, int)
                and user != "" and item != "",
                "R01_ROW_WINDOW",
            )
            rows.append((t, user, item, int(positive)))
            need(len(rows) <= self.resources["max_events"], "R01_EVENT_LIMIT")
        need(rows, "R01_EMPTY_INPUT")
        need(
            len({r[1] for r in rows}) <= self.resources["max_users"]
            and len({r[2] for r in rows}) <= self.resources["max_items"],
            "R01_DIMENSION_LIMIT",
        )
        return tuple(rows)

    @staticmethod
    def _id_types(rows):
        if isinstance(rows, EventRows):
            return rows.id_types
        kinds = ({type(r[1]) for r in rows}, {type(r[2]) for r in rows})
        need(all(len(values) == 1 for values in kinds), "R01_ID_TYPE")
        return tuple(next(iter(values)) for values in kinds)

    def _guard(self, stop):
        need(callable(stop), "R01_STOP")
        started = time.monotonic()

        def guarded():
            if stop():
                return True
            if time.monotonic() - started > self.resources["max_seconds"]:
                raise TimeoutError("R01_COOPERATIVE_TIME_LIMIT")
            return False

        return guarded

    def _settings_digest(self):
        return digest([
            self.task, self.profile, self.signature, self.plan_sha, self.expected_truth_sha,
            self.k, self.cut, self.end,
            [[m, list(grid.items())] for m, grid in self.grids.items()],
            self.validation_seeds, self.final_seeds, self.analysis_settings, self.resources,
        ])

    def _inputs(self):
        return (self.events, self.past, self.validation,
                self.validation.train, self.validation.validation)

    def _disk_bindings(self):
        return tuple(digest(rows.binding) if isinstance(rows, EventRows) else None
                     for rows in self._inputs())

    def _validation_settings_digest(self):
        worker = self.validation
        return digest([worker.k, worker.cut, worker.signature, worker.max_bytes, worker.info])

    def _library_requests(self):
        return {
            method: [[name, library_request_binding(method,
                seed=self.validation_seeds[method], **params)]
                for name, params in grid.items()]
            for method, grid in self.grids.items() if method in LIBRARY_METHODS
        }

    def _check_truth_memory(self):
        need(set(self._truth_memory) == set(self._truth_bindings), "R01_CHANGED_TRUTH_CACHE")
        for key, rows in self._truth_memory.items():
            original, binding = self._truth_bindings[key]
            current = digest(rows.binding) if isinstance(rows, EventRows) else None
            need(rows is original and current == binding, "R01_CHANGED_TRUTH_CACHE")

    def _session(self, rid):
        need(type(rid) is str and bool(rid), "R01_RUN")
        need(digest(self.design) == self.design_sha
             and self._settings_digest() == self._settings_sha, "R01_CHANGED_DESIGN")
        need(self._library_requests() == self.design["library_requests"],
             "R01_LIBRARY_RELEASE_CHANGED")
        need(all(actual is original for actual, original in zip(self._inputs(), self._input_refs))
             and self._disk_bindings() == self._input_bindings
             and self._validation_settings_digest() == self._validation_settings_sha,
             "R01_CHANGED_INPUTS")
        self._check_truth_memory()
        # A saved trial or outcome is not permission to ignore a changed backing
        # file. The property checks file identity without materializing any rows.
        for rows in (self.events, self.past, *self._truth_memory.values()):
            if isinstance(rows, EventRows):
                rows.binding
        # A reused run ID must retain the original inputs, code and ordered design.
        directory = self.root / "runs" / digest([self.profile, rid])
        store = _Receipts(directory / "receipts.sqlite", dict(run=rid, **self.design))
        outcomes = directory / "predictions"
        outcomes.mkdir(parents=True, exist_ok=True)
        return store, outcomes

    def _key(self, key):
        need(
            type(key) in (list, tuple) and len(key) == 3
            and list(key[:2]) == [self.task, self.profile] and key[2] in self.grids,
            "R01_KEY",
        )
        return list(key)

    def prepare(self, rid, stop):
        guarded = self._guard(stop)
        store, _ = self._session(rid)
        result = dict(self.validation.prepare(rid, guarded), r01_design=self.design_sha)
        return store.put("split", result)

    def validate_trial_set(self, rid, key, grid, split, stop):
        guarded, key = self._guard(stop), self._key(key)
        if stop():
            raise InterruptedError()
        store, _ = self._session(rid)
        expected = dict(self.validation.info, r01_design=self.design_sha)
        method = key[2]
        need(
            split == expected and store.get("split") == expected
            and type(grid) is dict and list(grid) == list(self.grids[method])
            and digest(grid) == digest(self.grids[method]),
            "R01_VALIDATION_REQUEST",
        )
        need(store.get("freeze") is None, "R01_VALIDATION_AFTER_FREEZE")
        saved = store.get("validation:" + method)
        if saved is not None:
            return saved
        trials = []
        for config, params in self.grids[method].items():
            receipt = "trial:" + digest([method, config])
            trial = store.get(receipt)
            if trial is None:
                actual = dict(params, seed=self.validation_seeds[method])
                started = time.monotonic()
                try:
                    if guarded():
                        raise InterruptedError()
                    record = self.validation.validate_trial_set(
                        rid, key, {config: actual}, self.validation.info, guarded
                    )
                    trial = record["trials"][0]
                except InterruptedError:
                    # A pause does not consume this configuration as a failed trial.
                    raise
                except sqlite3.DatabaseError:
                    # Checkpoint storage failure is not a scientific candidate result.
                    raise
                except Exception as exc:
                    code = str(exc)
                    if isinstance(exc, RuntimeError) and (
                        code in INTEGRITY_ERRORS or code.startswith("EVENT_STORE_")
                    ):
                        raise
                    if not code or len(code) > 100 or not all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789:" for c in code):
                        code = "IMPLEMENTATION_EXCEPTION"
                    trial = dict(
                        config=config, status="TIMEOUT" if isinstance(exc, TimeoutError) else "FAILED",
                        seconds=time.monotonic() - started,
                        error_type=type(exc).__name__, error_code=code,
                    )
                trial["validation_params_sha"] = digest(actual)
                trial["params_sha"] = digest(params)
                trial["timing_scope"] = "completed_call_including_checkpoint_restore"
                store.put(receipt, trial)
            elif stop():
                raise InterruptedError()
            trials.append(trial)
        result = dict(
            key=key, phase="validation", code=self.signature,
            configs=list(grid), trials=trials, validation_seed=self.validation_seeds[method],
            **expected,
        )
        return store.put("validation:" + method, result)

    def _freeze(self, rid, store, supplied_hash):
        records = {m: store.get("validation:" + m) for m in self.grids}
        need(all(records.values()), "R01_VALIDATION_INCOMPLETE")
        lock = _json_copy(self.read_freeze(rid))
        need(
            type(lock) is dict and lock.get("code") == self.signature
            and lock.get("plan") == self.plan_sha and digest(lock) == supplied_hash
            and type(lock.get("choices")) is list,
            "R01_FREEZE",
        )
        own = []
        for choice in lock["choices"]:
            need(type(choice) is dict and type(choice.get("key")) is list
                 and len(choice["key"]) == 3, "R01_FREEZE_CHOICE")
            if choice["key"][:2] == [self.task, self.profile]:
                own.append(choice)
        need(
            len(own) == len(self.grids)
            and {r["key"][2] for r in own} == set(self.grids),
            "R01_FREEZE_COVERAGE",
        )
        selected = {}
        for choice in own:
            method, record = choice["key"][2], records[choice["key"][2]]
            trials = record["trials"]
            need(all(t["status"] in ("OK", "FAILED", "TIMEOUT")
                     and _number(t["seconds"]) and t["seconds"] >= 0
                     and (t["status"] != "OK" or _number(t["value"])) for t in trials),
                 "R01_TRIALS")
            good = [t for t in trials if t["status"] == "OK"]
            need(good, "R01_NO_VALID_TRIAL")
            best_value = max(t["value"] for t in good)
            best = next(t for t in good if t["value"] == best_value)
            need(
                choice.get("config") == best["config"]
                and choice.get("validation") == digest(record)
                and choice.get("params_sha") == best["params_sha"],
                "R01_SELECTION",
            )
            selected[method] = choice
        store.put("freeze", lock)
        return lock, selected

    def _predictions(self, rid, store, root, selected, freeze, stop):
        sealed = store.get("prediction_set")
        outputs = []
        for method, choice in selected.items():
            key, config = choice["key"], choice["config"]
            for seed in self.final_seeds[method]:
                if stop():
                    raise InterruptedError()
                path = root / (digest([rid, key, freeze, seed]) + ".sqlite")
                if sealed is not None:
                    need(path.is_file(), "R01_SEALED_PREDICTION_MISSING")
                # Completed predict_catalog caches return before consulting stop.
                # After the barrier, incomplete caches must never train again.
                try:
                    prediction = predict_catalog(
                        path, self.past, self.cut, method,
                        dict(self.grids[method][config], seed=seed), self.k,
                        (lambda: True) if sealed is not None else stop,
                        max_bytes=self.resources["max_bytes"], read_stop=stop,
                    )
                except InterruptedError:
                    if sealed is not None:
                        raise RuntimeError("R01_SEALED_PREDICTION_INCOMPLETE") from None
                    raise
                outputs.append(dict(
                    key=key, config=config, seed=seed, predictions=digest(prediction)
                ))
        if stop():
            raise InterruptedError()
        result = dict(freeze=freeze, r01_design=self.design_sha, outputs=outputs)
        return store.put("prediction_set", result)

    def _truth(self, rid, store, prediction_set, stop):
        need(store.get("prediction_set") == prediction_set, "R01_PREDICTION_BARRIER")
        if stop():
            raise InterruptedError()
        cache_key = (rid, prediction_set["freeze"])
        if cache_key not in self._truth_memory:
            rows = self._rows(self.read_truth(rid), self.cut, self.end, stop)
            need(
                self._id_types(rows) == self._id_types(self.past),
                "R01_ID_TYPE",
            )
            if stop():
                raise InterruptedError()
            need(streaming_digest(rows, stop=stop) == self.expected_truth_sha, "R01_TRUTH_HASH")
            store.put("truth", dict(sha=self.expected_truth_sha, rows=len(rows)))
            self._truth_memory[cache_key] = rows
            self._truth_bindings[cache_key] = (
                rows, digest(rows.binding) if isinstance(rows, EventRows) else None
            )
        self._check_truth_memory()
        cached = self._truth_memory[cache_key]
        if isinstance(cached, EventRows):
            # Every subsequent view access checks that the immutable backing file
            # still matches its open-time identity; do not trust a stale object.
            cached.validate_window(self.cut, self.end, stop=stop)
        return cached

    def evaluate(self, rid, key, config, freeze, stop):
        guarded, key = self._guard(stop), self._key(key)
        if guarded():
            raise InterruptedError()
        store, root = self._session(rid)
        lock, selected = self._freeze(rid, store, freeze)
        need(selected[key[2]]["config"] == config, "R01_SELECTION")
        prediction_set = self._predictions(rid, store, root, selected, freeze, guarded)
        saved = store.get("outcome:" + key[2])
        if saved is not None:
            truth = store.get("truth")
            need(type(truth) is dict and truth.get("sha") == self.expected_truth_sha
                 and saved.get("truth_sha") == self.expected_truth_sha, "R01_TRUTH_HASH")
            return saved
        worker = R01Outcome(
            root, self.past, lambda: self._truth(rid, store, prediction_set, guarded),
            self.cut, self.end, self.k, self.grids, self.final_seeds, lock, task=self.task,
            max_bytes=self.resources["max_bytes"],
        )
        result = worker.evaluate(rid, key, config, freeze, guarded)
        expected = {
            row["seed"]: row["predictions"] for row in prediction_set["outputs"]
            if row["key"] == key
        }
        need(
            {r["seed"]: r["predictions"] for r in result["repeats"]} == expected,
            "R01_CHANGED_PREDICTIONS",
        )
        result.update(
            run=rid, r01_design=self.design_sha,
            prediction_set_sha=digest(prediction_set), truth_sha=store.get("truth")["sha"],
        )
        return store.put("outcome:" + key[2], result)

    def analyze(self, values, stop):
        guarded = self._guard(stop)
        need(type(values) is list and len(values) == len(self.grids), "R01_OUTCOMES")
        need(
            all(type(v) is dict and type(v.get("key")) is list and len(v["key"]) == 3
                and v["key"][:2] == [self.task, self.profile]
                and v.get("r01_design") == self.design_sha
                and v.get("truth_sha") == self.expected_truth_sha for v in values)
            and {v["key"][2] for v in values} == set(self.grids)
            and len({v.get("run") for v in values}) == 1,
            "R01_OUTCOMES",
        )
        rid = values[0]["run"]
        store, _ = self._session(rid)
        need(
            all(store.get("outcome:" + v["key"][2]) == v for v in values),
            "R01_OUTCOME_RECEIPT",
        )
        if guarded():
            raise InterruptedError()
        saved = store.get("analysis")
        if saved is not None:
            return saved
        result = analyze_outcomes(values, guarded, **self.analysis_settings)
        result.update(
            run=rid, freeze=values[0]["freeze"], r01_design=self.design_sha,
            outcomes_sha=digest(sorted(values, key=lambda v: v["key"][2])),
        )
        return store.put("analysis", result)
