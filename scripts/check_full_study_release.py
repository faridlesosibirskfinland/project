"""Synthetic release-loader controls; no qualification or model/data execution."""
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
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "MAG_REAL/scripts"), str(ROOT / "MAG_Handoff/app")]
import full_study_release as loader
from full_study_executor import EVIDENCE_KINDS
from thesis import Study, compile_plan, check_release, digest

SCOPE = json.loads((ROOT / "checked/scope.json").read_text(encoding="utf-8"))
PLAN = compile_plan(SCOPE)
KEYS = [tuple(job[1:]) for job in PLAN if job[0] == "test"]
BLOCKS = [tuple(job[1:]) for job in PLAN if job[0] == "split"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class InputControl:
    def __init__(self):
        self.sources = json.loads((ROOT / "MAG_REAL/scripts/full_sources.json").read_text(encoding="utf-8"))
        self.keys = [list(key) for key in KEYS if key[1] in self.sources]
        self.signature = digest(["synthetic input provider", self.sources, self.keys])

    def ready(self):
        return True

    def rows(self, key, stop):
        raise AssertionError("release assembly must not execute full source reads")

    def snapshot(self):
        return dict(state="CONTROL_ONLY")


class BlockControl:
    def prepare(self, rid, stop):
        raise AssertionError("release assembly must not run a scientific step")

    def prepare_full(self, rid, rows, stop):
        raise AssertionError("release assembly must not materialize full data")

    def validate_trial_set(self, rid, key, grid, split, stop):
        raise AssertionError("release assembly must not train a model")

    def analyze(self, values, stop):
        raise AssertionError("release assembly must not manufacture analysis")


class EvaluationControl:
    def evaluate(self, rid, key, config, freeze, stop):
        raise AssertionError("control is not an OS isolation implementation")


@contextlib.contextmanager
def fixture():
    with tempfile.TemporaryDirectory(prefix="full_study_release_controls_", dir=ROOT / "logs") as folder:
        root = Path(folder)
        state = root / "state"
        state.mkdir()
        pins = {}
        for path in (ROOT / "MAG_REAL/scripts").iterdir():
            if path.suffix == ".py":
                relative = path.relative_to(ROOT).as_posix()
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
                if path.name != "full_study_approval.py":
                    pins[relative] = sha(target)
        protocol_path = root / "control_registered_protocol.json"
        protocol_path.write_text(json.dumps(dict(status="REGISTERED", plan_sha256=digest(PLAN),
            synthetic_control=True, scientific_registration=False)), encoding="utf-8")
        protocol = dict(path=protocol_path.name, sha256=sha(protocol_path))
        artifacts = {}
        for kind in sorted(EVIDENCE_KINDS):
            path = root / ("control_" + kind + ".json")
            path.write_text(json.dumps(dict(synthetic_control=True, kind=kind,
                grants_scientific_qualification=False)), encoding="utf-8")
            artifacts[kind] = dict(path=path.name, sha256=sha(path))
        spec = dict(schema=1, scope=dict(loader.SCOPE), plan_sha256=digest(PLAN), protocol=protocol,
            code_pins=pins, blocks=[dict(key=list(key), factory="control-block", spec={}) for key in BLOCKS],
            cell_grids=[dict(key=list(key), configs=[dict(id="control", params={})]) for key in KEYS],
            evidence=[], evaluator=dict(factory="control-evaluator", spec={}),
            report=dict(factory="per-block-v1", spec=dict(grouping="task_profile", global_method_ranking=False)))
        signature = loader.code_signature(PLAN, protocol["sha256"], pins, spec["blocks"], spec["cell_grids"])
        inputs = InputControl()
        for key in KEYS:
            records = {kind: dict(status="PASS", scope="SCIENTIFIC", key=list(key), kind=kind,
                artifact=value["path"], sha256=value["sha256"]) for kind, value in artifacts.items()}
            row = dict(key=list(key), plan=digest(PLAN), code=signature,
                protocol_sha256=protocol["sha256"], grid=digest([["control", {}]]),
                records=records, review_sha=digest(records))
            if key[1] in inputs.sources:
                row["source_sha256"] = inputs.sources[key[1]]["sha"]
            spec["evidence"].append(row)
        target = root / loader.RELEASE_RELATIVE_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        calls = []

        def block_factory(*args, **kwargs):
            calls.append("block")
            return BlockControl()

        def evaluator_factory(*args, **kwargs):
            calls.append("evaluator")
            return EvaluationControl()

        def save():
            target.write_bytes(loader.canonical(spec))
            return sha(target)

        save()
        with patch.object(loader, "BLOCK_FACTORIES", {"control-block": block_factory}), \
             patch.object(loader, "ISOLATED_EVALUATOR_FACTORIES", {"control-evaluator": evaluator_factory}):
            yield dict(root=root, state=state, spec=spec, target=target, save=save, calls=calls, inputs=inputs)


def load(subject):
    with patch.object(loader, "REVIEWED_RELEASE_SHA256", subject["save"]()):
        return loader.load_reviewed_release(subject["root"], subject["state"], PLAN, subject["inputs"])


class FullReleaseChecks(unittest.TestCase):
    def test_complete_static_control_registry_assembles_without_running_models(self):
        with fixture() as subject:
            release = load(subject)
            self.assertEqual((len(release.blocks), len(release.cell_grids), len(release.adapters)), (68, 538, 122))
            self.assertEqual(subject["calls"].count("block"), 68)
            self.assertEqual(subject["calls"].count("evaluator"), 1)
            # The trusted anchor and factory registries above are patched only
            # inside this synthetic control. The real method table stays pending.
            methods = json.loads((ROOT / "MAG_REAL/science/methods.json").read_text(encoding="utf-8"))
            self.assertFalse(check_release(methods, PLAN, release))
            self.assertIs(release.full_inputs, subject["inputs"])

    def test_local_manifest_cannot_replace_missing_reviewed_anchor(self):
        with fixture() as subject, patch.object(loader, "REVIEWED_RELEASE_SHA256", None):
            subject["spec"]["approved"] = True
            subject["save"]()
            with self.assertRaises(loader.ReleaseBlocked) as caught:
                loader.load_reviewed_release(subject["root"], subject["state"], PLAN, subject["inputs"])
            self.assertEqual(caught.exception.code, "SCIENTIFIC_RELEASE_NOT_REVIEWED")
            self.assertEqual(subject["calls"], [])
        with fixture() as subject, patch.object(loader, "REVIEWED_RELEASE_SHA256", "0" * 64):
            with self.assertRaises(loader.ReleaseBlocked) as caught:
                loader.load_reviewed_release(subject["root"], subject["state"], PLAN, subject["inputs"])
            self.assertEqual(caught.exception.code, "RELEASE_ARTIFACT_CHANGED")

    def test_all_transitive_scientific_dependencies_are_mandatory(self):
        dependencies = ("validation_core.py", "outcome_core.py", "study_metrics.py", "r01_native_adapters.py",
                        "library_catalog.py", "library_engine.py", "full_core.py", "preflight_core.py", "boot.py",
                        "r01_library_contract.py", "heldout.py",
                        "r01_adapters.py", "r01_graph_adapters.py", "r01_cluster_adapters.py",
                        "r01_temporal_adapters.py", "r01_neural_adapters.py", "r01_event_store.py",
                        "r01_two_tower.py", "r01_sgl.py", "r01_irgan.py",
                        "r01_sql_metrics.py", "r01_registered_block.py")
        with fixture() as subject:
            original = deepcopy(subject["spec"]["code_pins"])
            for name in dependencies:
                with self.subTest(name=name):
                    subject["spec"]["code_pins"] = {key: value for key, value in original.items()
                                                   if key != "MAG_REAL/scripts/" + name}
                    with self.assertRaises(loader.ReleaseBlocked) as caught:
                        load(subject)
                    self.assertEqual(caught.exception.code, "RELEASE_CODE_PINS_INCOMPLETE")
                    self.assertEqual(subject["calls"], [])

    def test_missing_bindings_code_drift_and_evidence_do_not_become_a_release(self):
        cases = {"missing_block": "RELEASE_SCOPE_INCOMPLETE",
                 "unknown_block": "SCIENTIFIC_BLOCK_ADAPTERS_MISSING",
                 "missing_evaluator": "INDEPENDENT_EVALUATOR_NOT_REGISTERED",
                 "draft_protocol": "SCIENTIFIC_PROTOCOL_NOT_REGISTERED",
                 "code_changed": "RELEASE_ARTIFACT_CHANGED",
                 "evidence_changed": "SCIENTIFIC_EVIDENCE_INCOMPLETE",
                 "pilot_evidence": "SCIENTIFIC_EVIDENCE_INCOMPLETE",
                 "anchor_in_code_pins": "APPROVAL_ANCHOR_IS_SEPARATE"}
        for case, expected in cases.items():
            with self.subTest(case=case), fixture() as subject:
                spec, root = subject["spec"], subject["root"]
                if case == "missing_block":
                    spec["blocks"].pop()
                elif case == "unknown_block":
                    spec["blocks"][0]["factory"] = "unreviewed-python-module"
                elif case == "missing_evaluator":
                    spec["evaluator"]["factory"] = "same-process-is-not-isolation"
                elif case == "draft_protocol":
                    path = root / spec["protocol"]["path"]
                    path.write_text(json.dumps(dict(status="DRAFT", plan_sha256=digest(PLAN))), encoding="utf-8")
                    spec["protocol"]["sha256"] = sha(path)
                elif case == "code_changed":
                    with (root / "MAG_REAL/scripts/outcome_core.py").open("ab") as stream:
                        stream.write(b"\n# changed scientific metric path\n")
                elif case in ("evidence_changed", "pilot_evidence"):
                    row = spec["evidence"][0]
                    record = row["records"]["implementation"]
                    record["sha256" if case == "evidence_changed" else "scope"] = (
                        "0" * 64 if case == "evidence_changed" else "CALIBRATION_ONLY")
                    row["review_sha"] = digest(row["records"])
                else:
                    relative = "MAG_REAL/scripts/full_study_approval.py"
                    spec["code_pins"][relative] = sha(root / relative)
                with self.assertRaises(loader.ReleaseBlocked) as caught:
                    load(subject)
                self.assertEqual(caught.exception.code, expected)

    def test_factory_runtime_errors_are_typed_loader_failures(self):
        for error in (RuntimeError("R01_UNSUPPORTED_METHOD"), ImportError("optional reviewed runtime missing")):
            with self.subTest(error=type(error).__name__), fixture() as subject:
                def unavailable(*args, **kwargs):
                    raise error
                with patch.object(loader, "BLOCK_FACTORIES", {"control-block": unavailable}):
                    with self.assertRaises(loader.ReleaseBlocked) as caught:
                        load(subject)
                self.assertEqual(caught.exception.code, "SCIENTIFIC_RELEASE_INVALID")
                self.assertEqual(caught.exception.details["error_type"], type(error).__name__)

    def test_actual_study_binding_preserves_existing_state_and_reports_blocked(self):
        with tempfile.TemporaryDirectory(prefix="study_bind_control_", dir=ROOT / "logs") as folder:
            study = Study(Path(folder), SCOPE, dict(control=True))
            try:
                with study.db() as db:
                    db.execute("insert into run values('existing','original-signature','PAUSED')")
                    db.execute("insert into progress values('existing',0)")
                    before = db.execute("select * from run").fetchall()
                with patch.object(loader, "REVIEWED_RELEASE_SHA256", None):
                    study.bind_full_inputs(InputControl())
                self.assertIsNone(study.release)
                self.assertEqual(study.release_load["code"], "SCIENTIFIC_RELEASE_NOT_REVIEWED")
                self.assertFalse(study.allowed())
                with study.db() as db:
                    self.assertEqual(db.execute("select * from run").fetchall(), before)
                    self.assertEqual(db.execute("select count(*) from results").fetchone(), (0,))
                snapshot = study.snapshot()
                self.assertEqual((snapshot["state"], snapshot["qualified"], snapshot["total"]), ("BLOCKED", 0, 1214))
                self.assertFalse(snapshot["admission"]["component_evidence"]["scientific_admission"])
            finally:
                study.close()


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
    log_path = ROOT / "logs" / ("full_study_release_controls_" + stamp + ".log")
    with log_path.open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            print("PURPOSE: synthetic reviewed-release loader controls; no scientific data/model execution")
            print("LIMIT: test-only registries/evidence do not establish OS isolation or method qualification")
            print("START_UTC:", datetime.now(timezone.utc).isoformat())
            print("LOG:", log_path.relative_to(ROOT))
            suite = (unittest.TestSuite(FullReleaseChecks(name) for name in sys.argv[1:]) if len(sys.argv) > 1
                     else unittest.defaultTestLoader.loadTestsFromTestCase(FullReleaseChecks))
            outcome = unittest.TextTestRunner(verbosity=2).run(suite)
            code = 0 if outcome.wasSuccessful() else 1
            print("FINISH_UTC:", datetime.now(timezone.utc).isoformat(), "STATUS:", "PASS" if code == 0 else "FAIL", "EXIT:", code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
