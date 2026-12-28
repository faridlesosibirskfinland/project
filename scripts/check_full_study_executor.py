"""Synthetic engineering controls; no scientific release or method admission."""
from __future__ import annotations

import contextlib
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "MAG_REAL/scripts"), str(ROOT / "MAG_Handoff/app")]
from full_study_executor import (FullStudyExecutor, StudyFreezeReader, EVIDENCE_KINDS,
                                 build_r01_block, registered_event_rows)
from executor_core import freeze
from thesis import compile_plan, digest, encode, check_release

PLAN = compile_plan(json.loads((ROOT / "checked/scope.json").read_text(encoding="utf-8")))
SIGNATURE = digest("synthetic engineering control signature")
PROTOCOL_SHA = digest("synthetic protocol binding; not preregistered scientific settings")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def result(job, body, rid="control"):
    return dict(job=deepcopy(job), run=rid, body=deepcopy(body), sha=digest(body))


def validation(key, configs=("first", "second")):
    return dict(key=list(key), phase="validation", code=SIGNATURE,
        split="fixture_split", queries="fixture_queries", pool="fixture_pool", metric="fixture_metric", direction="max",
        configs=list(configs), trials=[dict(config=name, status="OK", seconds=0.0, value=0.5,
                                         params_sha=digest([list(key), name])) for name in configs])


class BlockControl:
    def __init__(self):
        self.calls = []

    def prepare(self, rid, stop):
        self.calls.append("prepare")
        return {"control": "split"}

    def validate_trial_set(self, rid, key, grid, split, stop):
        self.calls.append((tuple(key), deepcopy(grid)))
        if split != {"control": "split"}:
            raise RuntimeError("CONTROL_SPLIT")
        value = validation(key, tuple(grid))
        for trial in value["trials"]:
            trial["params_sha"] = digest(grid[trial["config"]])
        return value

    def analyze(self, values, stop):
        self.calls.append("analyze")
        return {"control": "analysis"}


class EvaluationControl:
    def evaluate(self, rid, key, config, freeze_sha, stop):
        return dict(key=key, config=config, freeze=freeze_sha, control=True)


class FullStudyChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="full_study_controls_", dir=ROOT / "logs")
        self.root = Path(self.temporary.name)
        self.code = self.root / "control_source.txt"
        self.code.write_text("Synthetic engineering control source; no scientific release.\n", encoding="utf-8")
        self.pins = {self.code.name: file_sha(self.code)}

    def tearDown(self):
        self.temporary.cleanup()

    def candidate(self, *, blocks=None, grids=None, evidence=None, reviewed=False):
        return FullStudyExecutor(PLAN, SIGNATURE, blocks or {}, grids or {}, evidence or {},
            EvaluationControl(), lambda values, stop: {"control": "report"}, root=self.root,
            code_pins=self.pins, protocol_sha256=PROTOCOL_SHA, reviewed=reviewed)

    def evidence(self, key, grid):
        records = {}
        for kind in sorted(EVIDENCE_KINDS):
            path = self.root / (kind + ".json")
            path.write_text(json.dumps(dict(synthetic_control=True, kind=kind)), encoding="utf-8")
            records[kind] = dict(status="PASS", scope="SCIENTIFIC", key=list(key), kind=kind,
                                 artifact=path.name, sha256=file_sha(path))
        return dict(key=list(key), plan=digest(PLAN), code=SIGNATURE,
                    protocol_sha256=PROTOCOL_SHA, grid=digest(list(grid.items())),
                    records=records, review_sha=digest(records))

    def test_candidate_cannot_launch_or_change_122_gate(self):
        candidate = self.candidate()
        methods = json.loads((ROOT / "MAG_REAL/science/methods.json").read_text(encoding="utf-8"))
        before = deepcopy(methods)
        self.assertFalse(candidate.approved)
        self.assertFalse(check_release(methods, PLAN, candidate))
        with self.assertRaisesRegex(RuntimeError, "FULL_STUDY_RELEASE_NOT_APPROVED"):
            candidate.execute_interruptible("control", PLAN[0], [], lambda: False)
        self.assertEqual(methods, before)
        status = candidate.status_snapshot()
        self.assertEqual((status["adapters_registered"], status["evidence_verified"]), (0, 0))
        self.assertIn("BLOCKS_MISSING", {row["code"] for row in status["blockers"]})
        with self.assertRaisesRegex(RuntimeError, "FULL_STUDY_SCOPE"):
            FullStudyExecutor(PLAN[:-1], SIGNATURE, {}, {}, {}, None, None,
                root=self.root, code_pins=self.pins, protocol_sha256=PROTOCOL_SHA)

    def test_cell_grids_do_not_leak_between_profiles(self):
        keys = [tuple(job[1:]) for job in PLAN if job[0] == "validation" and job[1] == "R01" and job[3] == "MostPopular"][:2]
        self.assertEqual(len(keys), 2)
        grids = {keys[0]: {"a": {}}, keys[1]: {"different_registered_name": {}}}
        control = BlockControl()
        candidate = self.candidate(blocks={key[:2]: control for key in keys}, grids=grids)
        self.assertEqual(set(candidate.adapters), {"MostPopular"})
        for key in keys:
            job = ["validation", *key]
            position = PLAN.index(job)
            previous = [result(step, {"control": "split"}) for step in PLAN[:position]]
            value = candidate._dispatch("control", job, previous, lambda: False)
            self.assertTrue(candidate.validate(job, value))
            self.assertEqual(control.calls[-1], (key, grids[key]))
            self.assertEqual(value["body"]["configs"], list(grids[key]))
            changed = deepcopy(value)
            changed["body"]["trials"][0]["params_sha"] = "0" * 64
            changed["sha"] = digest(changed["body"])
            self.assertFalse(candidate.validate(job, changed))
        self.assertFalse(candidate.approved)

    def test_evidence_requires_actual_bytes_and_scientific_scope(self):
        key = tuple(next(job[1:] for job in PLAN if job[0] == "validation"))
        grid = {"registered": {}}
        row = self.evidence(key, grid)
        candidate = self.candidate(blocks={key[:2]: BlockControl()}, grids={key: grid}, evidence={key: row})
        self.assertTrue(candidate.verify(key))
        self.assertFalse(candidate.approved)
        (self.root / "implementation.json").write_text("changed", encoding="utf-8")
        self.assertFalse(candidate.verify(key))
        row = self.evidence(key, grid)
        row["records"]["implementation"]["scope"] = "CALIBRATION_ONLY"
        row["review_sha"] = digest(row["records"])
        candidate = self.candidate(blocks={key[:2]: BlockControl()}, grids={key: grid}, evidence={key: row})
        self.assertFalse(candidate.verify(key))
        row["records"]["implementation"]["scope"] = "SCIENTIFIC"
        row["records"]["implementation"]["artifact"] = "missing.json"
        row["review_sha"] = digest(row["records"])
        candidate = self.candidate(blocks={key[:2]: BlockControl()}, grids={key: grid}, evidence={key: row})
        self.assertFalse(candidate.verify(key))

    def test_changed_grid_protocol_or_code_blocks_dispatch(self):
        key = tuple(next(job[1:] for job in PLAN if job[0] == "validation"))
        for kind in ("grid", "protocol", "code"):
            with self.subTest(kind=kind):
                self.code.write_text("control source", encoding="utf-8")
                self.pins = {self.code.name: file_sha(self.code)}
                candidate = self.candidate(blocks={key[:2]: BlockControl()}, grids={key: {"one": {}}})
                if kind == "grid":
                    candidate.cell_grids[key]["unregistered"] = {}
                elif kind == "protocol":
                    candidate.protocol_sha256 = "0" * 64
                else:
                    self.code.write_text("changed source", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "FULL_STUDY_CODE_CHANGED"):
                    candidate._dispatch("control", PLAN[0], [], lambda: False)

    def test_runtime_executable_replacement_is_blocked(self):
        key = tuple(next(job[1:] for job in PLAN if job[0] == "validation"))
        for kind in ("block", "evaluator", "report", "inputs", "bound_method"):
            with self.subTest(kind=kind):
                block = BlockControl()
                candidate = self.candidate(blocks={key[:2]: block}, grids={key: {"one": {}}})
                if kind == "block":
                    candidate.blocks[key[:2]] = BlockControl()
                elif kind == "evaluator":
                    candidate.isolated = EvaluationControl()
                elif kind == "report":
                    candidate.report = lambda values, stop: {"changed": True}
                elif kind == "inputs":
                    candidate.full_inputs = object()
                else:
                    block.prepare = lambda rid, stop: {"changed": True}
                with self.assertRaisesRegex(RuntimeError, "FULL_STUDY_CODE_CHANGED"):
                    candidate._dispatch("control", PLAN[0], [], lambda: False)

    def test_scoped_verification_preserves_full_release_guard(self):
        keys = [tuple(job[1:]) for job in PLAN if job[0] == "test"]
        grid = {"control": {}}
        first = self.evidence(keys[0], grid)
        evidence = {}
        for key in keys:
            row = deepcopy(first)
            row["key"] = list(key)
            for record in row["records"].values():
                record["key"] = list(key)
            row["review_sha"] = digest(row["records"])
            evidence[key] = row
        for changed in ("other_grid", "other_evidence"):
            with self.subTest(changed=changed):
                candidate = self.candidate(blocks={tuple(job[1:]): BlockControl() for job in PLAN if job[0] == "split"},
                    grids={key: deepcopy(grid) for key in keys}, evidence=evidence, reviewed=True)
                self.assertTrue(candidate.approved)
                if changed == "other_grid":
                    candidate.cell_grids[keys[-1]]["unregistered"] = {}
                else:
                    candidate.evidence[keys[-1]]["records"]["metrics"]["scope"] = "CALIBRATION_ONLY"
                self.assertTrue(candidate.verify(keys[0]))
                self.assertFalse(candidate.verify(keys[-1]))
                self.assertFalse(candidate.approved)
                with self.assertRaisesRegex(RuntimeError, "FULL_STUDY_RELEASE_NOT_APPROVED"):
                    candidate.execute_interruptible("control", PLAN[0], [], lambda: False)

    def test_global_freeze_reads_committed_real_study_schema_and_rejects_resealed_tamper(self):
        path = self.root / "thesis.sqlite3"
        history = []
        for job in PLAN[:606]:
            history.append(result(job, {"control": "split"} if job[0] == "split" else validation(job[1:])))
        frozen = freeze(PLAN, [row["body"] for row in history if row["job"][0] == "validation"], SIGNATURE)
        history.append(result(["freeze"], frozen))
        with sqlite3.connect(path) as db:
            db.execute("create table results(id text,pos integer,payload text,checksum text)")
            db.execute("create table progress(id text,completed integer)")
            db.execute("insert into progress values('control',607)")
            for position, row in enumerate(history):
                payload = encode(row)
                db.execute("insert into results values(?,?,?,?)",
                    ("control", position, payload, digest(["control", position, PLAN[position], payload])))
        reader = StudyFreezeReader(path, PLAN, SIGNATURE)
        self.assertEqual(reader("control"), frozen)
        self.assertTrue(all(choice["config"] == "first" for choice in frozen["choices"]))
        changed = deepcopy(frozen)
        changed["choices"][0]["config"] = "second"
        payload = encode(result(["freeze"], changed))
        with sqlite3.connect(path) as db:
            db.execute("update results set payload=?,checksum=? where pos=606",
                (payload, digest(["control", 606, ["freeze"], payload])))
        with self.assertRaisesRegex(RuntimeError, "FULL_FREEZE_SELECTION_CHANGED"):
            reader("control")
        with sqlite3.connect(path) as db:
            db.execute("update progress set completed=606")
        with self.assertRaisesRegex(RuntimeError, "FULL_FREEZE_NOT_COMMITTED"):
            reader("control")

    def test_registered_source_is_exhausted_without_prefix_or_implicit_rows(self):
        path = self.root / "events.jsonl"
        source = [[1, 1, 1, 1], [2, 1, 2, 0], [3, 2, 1, 1]]
        path.write_text("".join(json.dumps(row) + "\n" for row in source), encoding="utf-8")
        pin = dict(path=path.name, sha256=file_sha(path), rows=len(source))
        self.assertEqual(list(registered_event_rows(self.root, pin)), source)
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_COUNT"):
            list(registered_event_rows(self.root, dict(pin, rows=2)))
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_SHA256"):
            list(registered_event_rows(self.root, dict(pin, sha256="0" * 64)))
        stream = registered_event_rows(self.root, pin)
        self.assertEqual(next(stream), source[0])
        with path.open("a", encoding="utf-8") as target:
            target.write(json.dumps([4, 3, 1, 1]) + "\n")
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_COUNT|FULL_EVENT_CHANGED"):
            list(stream)

    def test_real_r01_factory_requires_explicit_settings_and_does_not_read_truth(self):
        calls = []
        past = [[1, 1, 1, 1], [1, 2, 2, 1], [2, 1, 2, 1]]
        valid = past + [[3, 1, 3, 1], [4, 2, 1, 1]]
        spec = dict(profile="CONTROL", validation_cut=3, validation_end=5, final_cut=5, final_end=7,
            k=1, expected_truth_sha=digest([[5, 1, 3, 1]]),
            grids={"MostPopular": {"fixed": dict(k=1, rank=2, alpha=1.0, reg=1.0, steps=1, lr=0.01, max_bytes=1048576)}},
            validation_seeds={"MostPopular": 17}, final_seeds={"MostPopular": [29]},
            analysis=dict(baseline="MostPopular", contrasts=[], alpha=0.05, draws=20, seed=7),
            resources=dict(max_events=100, max_users=10, max_items=10, max_seconds=10, max_bytes=16 * 2**20))
        block = build_r01_block(self.root / "r01", spec, validation_events=valid, final_training=valid,
            signature=SIGNATURE, plan_sha=digest(PLAN), read_freeze=lambda rid: None,
            read_truth=lambda rid: calls.append(rid))
        self.assertEqual(calls, [])
        self.assertEqual(block.profile, "CONTROL")
        self.assertEqual(block.grids, spec["grids"])
        with self.assertRaisesRegex(RuntimeError, "FULL_R01_EXPLICIT_SPEC_REQUIRED"):
            build_r01_block(self.root / "r01_missing", {key: value for key, value in spec.items() if key != "resources"},
                validation_events=valid, final_training=valid, signature=SIGNATURE, plan_sha=digest(PLAN),
                read_freeze=lambda rid: None, read_truth=lambda rid: None)


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        self.stream.write(text)
        self.stream.flush()
        return len(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    log_path = ROOT / "logs" / ("full_study_executor_controls_" + stamp + ".log")
    with log_path.open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print("PURPOSE: full-study coordinator engineering controls; no scientific runs or qualification")
            print("START_UTC:", datetime.now(timezone.utc).isoformat())
            print("LOG:", log_path.relative_to(ROOT))
            suite = (unittest.TestSuite(FullStudyChecks(name) for name in sys.argv[1:]) if len(sys.argv) > 1
                     else unittest.defaultTestLoader.loadTestsFromTestCase(FullStudyChecks))
            outcome = unittest.TextTestRunner(verbosity=2).run(suite)
            code = 0 if outcome.wasSuccessful() else 1
            print("FINISH_UTC:", datetime.now(timezone.utc).isoformat(), "STATUS:", "PASS" if code == 0 else "FAIL", "EXIT:", code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
