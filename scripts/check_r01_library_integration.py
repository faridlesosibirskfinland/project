"""Four library routes through the real R01 block; synthetic engineering cases.

This verifies the new integration, not the previously accepted seven native
groups. Fixture numbers do not register a scientific configuration.
"""
import argparse
import builtins
from contextlib import closing
import copy
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--dependency-path", action="append", default=[])
options, remainder = parser.parse_known_args()
sys.path[:0] = [str(Path(p).resolve()) for p in options.dependency_path]
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in
                ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")]

import torch
import executor_core
import library_engine
import r01_library_contract as contract
import r01_registered_block as registered
from r01_block import R01Block, digest
from full_study_executor import R01_SPEC_FIELDS
from check_r01_block import PAST, VALID, TRUTH, arguments, validate, outcomes
from check_r01_library_contract import control_parameters

GO = lambda: False
LIBRARY = tuple(sorted(contract.METHODS))


def configurations():
    return {method: {"fixture": dict(epochs=1, batch=4,
        params=control_parameters(method), gpu=False)} for method in LIBRARY}


class LibraryIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r01_library_integration_", dir=ROOT / "logs")
        self.root = Path(self.tmp.name)
        self.previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.holder = {}
        self.reads = []
        self.past = PAST + [(2, 6, 9, 0)]  # Known item without positive training signal.
        self.truth = TRUTH + [(5, 1, 9, 1)]
        self.kw = arguments(self.root, self.holder, self.reader)
        baseline = self.kw["grids"]["MostPopular"]
        grids = {"MostPopular": baseline, **configurations()}
        self.kw.update(validation_events=self.past + VALID, final_training=self.past + VALID,
            expected_truth_sha=digest(self.truth), grids=grids,
            validation_seeds={method: 3 for method in grids},
            final_seeds={method: [7] for method in grids},
            analysis=dict(baseline="MostPopular", contrasts=list(LIBRARY),
                          alpha=0.05, draws=100, seed=5),
            resources=dict(max_events=100, max_users=20, max_items=20,
                           max_seconds=90.0, max_bytes=16 * 2**20))

    def tearDown(self):
        os.chdir(self.previous_cwd)
        self.tmp.cleanup()

    def reader(self, rid):
        files = list(self.root.glob("runs/*/predictions/*.sqlite"))
        self.assertEqual(len(files), len(self.kw["grids"]))
        for path in files:
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("select done from checkpoint").fetchone()[0], 6)
                self.assertEqual(db.execute("select count(*) from predictions").fetchone()[0], 6)
        self.reads.append(rid)
        return self.truth

    def test_complete_block_truth_barrier_cached_results_and_changed_library_refusal(self):
        block = R01Block(**self.kw)
        self.assertEqual(set(block.design["library_requests"]), set(LIBRARY))
        self.assertIn("r01_library_contract.py", block.design["sources"])
        trials = validate(block, self.holder)
        self.assertEqual(self.reads, [])
        for record in trials:
            self.assertEqual([trial["status"] for trial in record["trials"]], ["OK"], record)
        values = outcomes(block, self.holder)
        self.assertEqual(self.reads, ["control"])
        self.assertEqual({value["key"][2] for value in values}, set(self.kw["grids"]))
        report = block.analyze(values, GO)
        self.assertEqual(set(report["quality"]), set(self.kw["grids"]))
        with patch.object(library_engine, "Worker", side_effect=AssertionError("RETRAINED_COMPLETED_RESULTS")):
            self.assertEqual(outcomes(block, self.holder), values)
            self.assertEqual(block.analyze(values, GO), report)
        self.assertEqual(self.reads, ["control"])

        _, directory = block._session("control")
        key = ["R01", "CONTROL", "DiffRec"]
        freeze = digest(self.holder["lock"])
        path = directory / (digest(["control", key, freeze, 7]) + ".sqlite")
        params = dict(self.kw["grids"]["DiffRec"]["fixture"], seed=7)
        original_release = contract.release_binding

        def changed_release():
            value = copy.deepcopy(original_release())
            for entry in value["sources"]:
                if entry[0] == "properties/overall.yaml":
                    entry[1] = "0" * 64
                    return value
            raise AssertionError("Missing pinned official library configuration")

        with patch.object(contract, "release_binding", side_effect=changed_release), \
             patch.object(library_engine, "Worker", side_effect=AssertionError("TRAINED_AFTER_SOURCE_CHANGE")):
            with self.assertRaisesRegex(RuntimeError, "CHANGED_REQUEST"):
                executor_core.predict_catalog(path, self.kw["final_training"], 5,
                    "DiffRec", params, 2, lambda: True, read_stop=GO)
            with self.assertRaisesRegex(RuntimeError, "R01_LIBRARY_RELEASE_CHANGED"):
                block.evaluate("control", key, "fixture", freeze, GO)
            with self.assertRaisesRegex(RuntimeError, "R01_LIBRARY_RELEASE_CHANGED"):
                block.analyze(values, GO)

    def test_invalid_library_parameters_refused_before_any_event_read(self):
        class NoRead:
            def __iter__(self):
                raise AssertionError("OPENED_DATA_BEFORE_VALIDATING_PARAMETERS")

        for method in LIBRARY:
            kwargs = dict(self.kw)
            kwargs["grids"] = copy.deepcopy(self.kw["grids"])
            kwargs["validation_events"] = kwargs["final_training"] = NoRead()
            del kwargs["grids"][method]["fixture"]["params"]["learning_rate"]
            with self.subTest(method=method), self.assertRaisesRegex(RuntimeError, "EXPLICIT_LIBRARY_INNER"):
                R01Block(**kwargs)

    def test_registered_factory_parameter_validation_uses_no_ml_import_or_package_discovery(self):
        settings = {key: copy.deepcopy(self.kw[key]) for key in R01_SPEC_FIELDS}
        actual_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".", 1)[0] in {"torch", "recbole"}:
                raise AssertionError("ML_IMPORT_DURING_SCHEMA_VALIDATION")
            return actual_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=guarded), \
             patch.object(contract, "release_binding", side_effect=AssertionError("PACKAGE_DISCOVERY_DURING_SCHEMA_VALIDATION")):
            self.assertEqual(registered.validate_settings(settings), settings)
            bad = copy.deepcopy(settings)
            del bad["grids"]["NeuMF"]["fixture"]["params"]["learning_rate"]
            with self.assertRaisesRegex(RuntimeError, "EXPLICIT_LIBRARY_INNER"):
                registered.validate_settings(bad)


if __name__ == "__main__":
    (ROOT / "logs").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    print("PURPOSE: real R01 library integration, prediction/truth barrier and changed-library cache refusal; synthetic controls", flush=True)
    unittest.main(argv=[sys.argv[0], *remainder])
