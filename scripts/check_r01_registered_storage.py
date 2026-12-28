"""Focused lazy-factory, immutable-cache and real R01 recovery controls.

Tiny existing engineering fixtures only. No scientific grids, admission,
full-dataset study, speed pilot, installation or OS isolation is supplied.
"""
import copy
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")]
import executor_core
import r01_block
import r01_registered_block as registered
from r01_event_store import EventRows
from full_study_executor import (FullStudyExecutor, R01_SPEC_FIELDS, build_registered_r01,
                                 registered_event_rows)
from thesis import compile_plan, digest, encode
from check_r01_block import PAST, VALID, TRUTH, arguments, validate, outcomes

GO = lambda: False
SIGNATURE = digest("registered R01 storage engineering fixture")
PLAN_SHA = digest("fixture plan binding")
PLAN = compile_plan(json.loads((ROOT / "checked/scope.json").read_text(encoding="utf-8")))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RegisteredStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r01_registered_controls_", dir=ROOT / "logs")
        self.root = Path(self.tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.holder = {}
        template = arguments(self.root, self.holder, lambda rid: TRUTH)
        settings = {key: copy.deepcopy(template[key]) for key in R01_SPEC_FIELDS}
        pins = {}
        for role, rows in (("validation_events", PAST + VALID), ("final_training", PAST + VALID), ("truth", TRUTH)):
            path = self.root / (role + ".jsonl")
            path.write_text("".join(encode(row) + "\n" for row in rows), encoding="utf-8")
            pins[role] = dict(path=path.name, rows=len(rows), sha256=sha(path))
        self.spec = dict(settings=settings, **pins)

    def tearDown(self):
        self.tmp.cleanup()

    def block(self, spec=None, *, read_freeze=None):
        return registered.RegisteredR01Block(self.root, self.state, spec or self.spec,
            signature=SIGNATURE, plan_sha=PLAN_SHA,
            read_freeze=read_freeze or (lambda rid: self.holder["lock"]))

    def cache_files(self):
        return {str(path.relative_to(self.state)): sha(path)
                for path in self.state.glob("full_study/R01/*/events/*") if path.is_file()}

    def test_build_68_objects_and_factory_do_not_read_any_input(self):
        original_open = Path.open
        def guarded_open(path, *args, **kwargs):
            if Path(path).resolve().is_relative_to(self.root):
                raise AssertionError("EAGER_INPUT_OR_CACHE_READ")
            return original_open(path, *args, **kwargs)
        with patch.object(Path, "open", guarded_open), \
             patch.object(EventRows, "create", side_effect=AssertionError("EAGER_IMPORT")), \
             patch.object(EventRows, "open", side_effect=AssertionError("EAGER_CACHE")):
            blocks = []
            for index in range(68):
                spec = copy.deepcopy(self.spec)
                spec["settings"]["profile"] = "CONTROL_" + str(index)
                blocks.append(self.block(spec))
            self.assertTrue(all(not block.loaded for block in blocks))
            # Only the factory's structure and no-I/O boundary are exercised by
            # this intentionally non-scientific plan; FullStudyExecutor would
            # reject its filler jobs. No gate is patched or approved here.
            plan = [["split", "R01", "CONTROL"]]
            plan.extend(["validation", "R01", "CONTROL", method] for method in self.spec["settings"]["grids"])
            plan.extend(["ENGINEERING_ONLY", str(n)] for n in range(606 - len(plan)))
            plan.append(["freeze"])
            plan.extend(["ENGINEERING_ONLY", str(n + 606)] for n in range(1214 - len(plan)))
            result = build_registered_r01(self.root, self.state, self.spec, plan=plan,
                signature=SIGNATURE, history_path=self.state / "thesis.sqlite3")
            self.assertFalse(result.loaded)
            self.assertEqual(result.grids, self.spec["settings"]["grids"])
        self.assertEqual(list(self.state.iterdir()), [])

    def test_full_structural_settings_and_pins_fail_before_io(self):
        variants = []
        def variant(change):
            spec = copy.deepcopy(self.spec)
            change(spec)
            variants.append(spec)
        variant(lambda p: p["settings"]["resources"].pop("max_bytes"))
        variant(lambda p: p["settings"]["resources"].update(max_bytes=True))
        variant(lambda p: p["settings"].update(final_cut=3))
        variant(lambda p: p["settings"]["analysis"].update(alpha=1.0))
        variant(lambda p: p["settings"]["final_seeds"].update(MostPopular=[1, 1]))
        variant(lambda p: p["settings"]["grids"]["MostPopular"]["fixed"].pop("rank"))
        variant(lambda p: p["settings"].update(expected_truth_sha="missing"))
        for role in ("validation_events", "final_training", "truth"):
            variant(lambda p, role=role: p[role].update(path="../outside.jsonl"))
            variant(lambda p, role=role: p[role].update(sha256="wrong"))
            variant(lambda p, role=role: p[role].update(rows=True))
        with patch.object(Path, "open", side_effect=AssertionError("INVALID_SPEC_OPENED_FILE")):
            for index, spec in enumerate(variants):
                with self.subTest(case=index), self.assertRaises((RuntimeError, ValueError)):
                    self.block(spec)
        self.assertEqual(list(self.state.iterdir()), [])

    def test_real_lifecycle_barrier_disk_rows_and_completed_reopen(self):
        block = self.block()
        real_open = Path.open
        truth_access = []
        expected = sum(map(len, self.spec["settings"]["final_seeds"].values()))
        def observed(path, *args, **kwargs):
            if Path(path) == self.root / self.spec["truth"]["path"]:
                self.assertTrue(block.loaded)
                store, _ = block._delegate._session("control")
                sealed = store.get("prediction_set")
                self.assertIsNotNone(sealed)
                self.assertEqual(len(sealed["outputs"]), expected)
                truth_access.append(str(path))
            return real_open(path, *args, **kwargs)
        with patch.object(Path, "open", observed):
            records = validate(block, self.holder)
            self.assertTrue(all(t["status"] == "OK" for row in records for t in row["trials"]))
            self.assertFalse(truth_access)
            self.assertIsInstance(block._delegate.events, EventRows)
            self.assertIsInstance(block._delegate.past, EventRows)
            self.assertNotIn("truth", block._stores)
            results = outcomes(block, self.holder)
            self.assertTrue(truth_access)
            self.assertIsInstance(block._stores["truth"], EventRows)
            analyzed = block.analyze(results, GO)
        caches = self.cache_files()
        self.assertEqual(sum(name.endswith(".json") for name in caches), 3)
        self.assertEqual(sum(name.endswith(".sqlite") for name in caches), 3)
        truth_access.clear()
        reopened = self.block()
        with patch.object(EventRows, "create", side_effect=AssertionError("REIMPORT_COMPLETED_CACHE")), \
             patch.object(registered, "registered_event_rows", side_effect=AssertionError("REPARSE_COMPLETED_SOURCE")), \
             patch.object(executor_core, "fit", side_effect=AssertionError("RETRAIN_COMPLETED_RESULT")), \
             patch.object(Path, "open", observed):
            self.assertEqual(outcomes(reopened, self.holder), results)
            self.assertEqual(reopened.analyze(results, GO), analyzed)
        self.assertFalse(truth_access)
        self.assertNotIn("truth", reopened._stores)
        self.assertEqual(self.cache_files(), caches)

    def test_stop_and_commit_gap_restart_never_overwrite_cache(self):
        block = self.block()
        with self.assertRaises(InterruptedError):
            block.prepare("control", lambda: True)
        self.assertFalse(block.loaded)
        self.assertEqual(list(self.state.iterdir()), [])
        # A terminated process after DB publication but before commit receipt
        # leaves an orphan. Restart creates a new UUID DB; neither file is replaced.
        with patch.object(block, "_publish_receipt", side_effect=InterruptedError()), self.assertRaises(InterruptedError):
            block.prepare("control", GO)
        before = self.cache_files()
        self.assertEqual(len(before), 1)
        self.assertTrue(next(iter(before)).endswith(".sqlite"))
        restored = self.block()
        restored.prepare("control", GO)
        after = self.cache_files()
        self.assertTrue(set(before) < set(after))
        for name, checksum in before.items():
            self.assertEqual(after[name], checksum)
        self.assertFalse(any(name.endswith(".tmp") for name in after))

    def test_changed_source_cache_receipt_and_source_counts_fail_closed(self):
        block = self.block()
        block.prepare("control", GO)
        cache = block._stores["validation_events"].path
        before = cache.read_bytes()
        with cache.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_CHANGED"):
            block.prepare("control", GO)
        with self.assertRaisesRegex(RuntimeError, "EVENT_STORE_SHA256"):
            self.block().prepare("control", GO)
        self.assertEqual(cache.read_bytes(), before + b"corrupt")

    def test_changed_source_and_receipt_are_not_rebuilt(self):
        block = self.block()
        block.prepare("control", GO)
        before = self.cache_files()
        path = self.root / self.spec["validation_events"]["path"]
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_CHANGED"):
            block.prepare("control", GO)
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_SHA256"):
            self.block().prepare("control", GO)
        self.assertEqual(before, self.cache_files())
        path.write_bytes(original)
        reopened = self.block()
        reopened.prepare("control", GO)
        role = "validation_events"
        key = digest(reopened._cache_identity(role))
        receipt = reopened._cache_directory() / (key + ".json")
        contents = json.loads(receipt.read_text())
        contents["body"]["binding"]["counts"]["events"] += 1
        receipt.write_text(encode(contents), encoding="utf-8")
        damaged = sha(receipt)
        with self.assertRaisesRegex(RuntimeError, "FULL_R01_CACHE_RECEIPT_CHANGED"):
            reopened.prepare("control", GO)
        with self.assertRaisesRegex(RuntimeError, "FULL_R01_CACHE_RECEIPT"):
            self.block().prepare("control", GO)
        self.assertEqual(sha(receipt), damaged)

    def test_full_executor_runtime_references_stay_stable_and_budget_is_explicit(self):
        block = self.block()
        code = self.root / "fixture_code.txt"
        code.write_text("engineering fixture\n", encoding="utf-8")
        key = next(tuple(job[1:3]) for job in PLAN if job[0] == "split" and job[1] == "R01")
        candidate = FullStudyExecutor(PLAN, SIGNATURE, {key: block}, {}, {}, None,
            lambda values, stop: {"fixture": True}, root=self.root,
            code_pins={code.name: sha(code)}, protocol_sha256=digest("fixture protocol"), reviewed=False)
        before = candidate._runtime_references()
        block.prepare("control", GO)
        after = candidate._runtime_references()
        self.assertEqual(len(before), len(after))
        self.assertTrue(all(a is b for a, b in zip(before, after)))
        self.assertTrue(candidate._unchanged())
        self.assertFalse(candidate.approved)
        block.evaluate = lambda *args: {"forged": True}
        self.assertFalse(candidate._unchanged())
        small = copy.deepcopy(self.spec)
        small["settings"]["resources"]["max_bytes"] = 1
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_MEMORY"):
            self.block(small).prepare("small-budget", GO)

    def test_registered_source_reader_retains_sha_count_and_stop_guards(self):
        pin = self.spec["validation_events"]
        self.assertEqual(list(registered_event_rows(self.root, pin, stop=GO, max_bytes=1024)),
                         [list(row) for row in PAST + VALID])
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_COUNT"):
            list(registered_event_rows(self.root, dict(pin, rows=pin["rows"] - 1), stop=GO, max_bytes=1024))
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_SHA256"):
            list(registered_event_rows(self.root, dict(pin, sha256="0" * 64), stop=GO, max_bytes=1024))
        with self.assertRaises(InterruptedError):
            list(registered_event_rows(self.root, pin, stop=lambda: True, max_bytes=1024))

    def test_constructor_hash_obeys_stop_and_reuses_committed_inputs(self):
        interrupted = [False]
        observed = []
        real_digest = r01_block.streaming_digest
        def during_construction(value, **kwargs):
            if isinstance(value, EventRows):
                interrupted[0] = True
                self.assertIn("stop", kwargs)
                observed.append(value.path.name)
            return real_digest(value, **kwargs)
        block = self.block()
        with patch.object(r01_block, "streaming_digest", during_construction), self.assertRaises(InterruptedError):
            block.prepare("control", lambda: interrupted[0])
        self.assertTrue(observed)
        self.assertFalse(block.loaded)
        before = self.cache_files()
        self.assertEqual(len(before), 4)
        with patch.object(EventRows, "create", side_effect=AssertionError("REIMPORT_AFTER_CONSTRUCTOR_STOP")):
            restored = self.block()
            restored.prepare("control", GO)
        self.assertEqual(before, self.cache_files())

    def test_source_change_after_reader_exhaustion_cannot_publish_cache_commit(self):
        create = EventRows.create
        def changed_after_import(*args, **kwargs):
            result = create(*args, **kwargs)
            if kwargs["identity"]["role"] == "validation_events":
                path = self.root / self.spec["validation_events"]["path"]
                with path.open("ab") as stream:
                    stream.write(b"\n")
            return result
        with patch.object(EventRows, "create", side_effect=changed_after_import), \
             self.assertRaisesRegex(RuntimeError, "FULL_EVENT_CHANGED"):
            self.block().prepare("control", GO)
        files = self.cache_files()
        self.assertEqual(len(files), 1)
        self.assertTrue(next(iter(files)).endswith(".sqlite"))

    def test_selected_package_metadata_is_eager_and_cannot_change_before_fit(self):
        seen = []
        def metadata(name):
            seen.append(name)
            return "fixture-only"
        with patch.object(registered, "version", metadata):
            versions = registered.package_versions({"LightGCN": {}})
        self.assertEqual(set(seen), {"numpy", "scipy", "torch"})
        self.assertEqual(set(versions), set(seen))
        with patch.object(registered, "version", side_effect=registered.PackageNotFoundError("numpy")), \
             self.assertRaisesRegex(RuntimeError, "R01_OPTIONAL_DEPENDENCY"):
            self.block()
        self.assertEqual(list(self.state.iterdir()), [])
        with patch.object(registered, "version", return_value="changed-version"):
            block = self.block()
        with self.assertRaisesRegex(RuntimeError, "FULL_R01_DEPENDENCIES_CHANGED"):
            block.prepare("control", GO)
        self.assertFalse(block.loaded)

    def test_backend_input_view_and_truth_cache_substitution_are_rejected(self):
        block = self.block()
        block.prepare("control", GO)
        delegate = block._delegate
        other = EventRows.create(self.root / "different.sqlite", PAST + VALID + [(4, 1, 6, 0)],
            stop=GO, max_events=100, max_users=20, max_items=20, end=5, identity={"fixture": "different"})
        changes = [(delegate, "events", other), (delegate, "past", other),
                   (delegate, "validation", copy.copy(delegate.validation)),
                   (delegate.validation, "train", other.window(None, 3)),
                   (delegate.validation, "validation", other.window(3, 5)),
                   (delegate.validation, "k", 1),
                   (delegate.validation, "info", dict(delegate.validation.info, metric="FORGED"))]
        for owner, name, changed in changes:
            original = getattr(owner, name)
            setattr(owner, name, changed)
            try:
                with self.subTest(field=name), self.assertRaisesRegex(RuntimeError, "FULL_R01_CHANGED_INPUTS"):
                    block.prepare("control", GO)
            finally:
                setattr(owner, name, original)
        for bad in (other, None):
            delegate._truth_memory[("control", digest("uncommitted"))] = bad
            with self.assertRaisesRegex(RuntimeError, "FULL_R01_CHANGED_TRUTH_CACHE"):
                block.prepare("control", GO)
            delegate._truth_memory.clear()
        block.prepare("control", GO)

    def test_validation_service_method_shadowing_is_rejected(self):
        block = self.block()
        block.prepare("control", GO)
        validation = block._delegate.validation
        for name in ("prepare", "validate_trial_set"):
            setattr(validation, name, lambda *args: {"forged": True})
            try:
                with self.subTest(method=name), self.assertRaisesRegex(RuntimeError, "FULL_R01_CHANGED_INPUTS"):
                    block.prepare("control", GO)
            finally:
                delattr(validation, name)
        block.prepare("control", GO)


if __name__ == "__main__":
    print("PURPOSE: lazy registered R01 factory, immutable EventRows cache and completed-result recovery")
    print("BOUNDARY: synthetic fixtures; no scientific admission, full dataset, pilot or OS isolation")
    unittest.main(verbosity=2)
