#!/usr/bin/env python3
"""Tiny real-format MovieLens archive controls. No real data or study run."""

from __future__ import annotations

from copy import deepcopy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import pilot_workload as pilot


ROWS = [
    (1, 1, 5, 10), (1, 2, 2, 11), (2, 2, 4, 12), (2, 3, 5, 13),
    (3, 1, 1, 14), (3, 3, 4, 15), (1, 1, 5, 16),
    (99, 99, 5, 100), (2, 1, 5, 17), (4, 4, 5, 18),
    (99, 99, 1, 110), (99, 99, 5, 5184099),
]


def fixture(root, profile="ML1"):
    path = root / "data/mag_verified_cache" / (profile + ".zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        if profile == "ML1":
            data = "".join("::".join(map(str, row)) + "\n" for row in ROWS)
            member = "ml-1m/ratings.dat"
        else:
            data = "userId,movieId,rating,timestamp\n" + "".join(
                ",".join(map(str, row)) + "\n" for row in ROWS)
            member = "ml-20m/ratings.csv"
        archive.writestr(member, data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    registry = {"files": {path.name: {"sha": digest, "size": path.stat().st_size}},
                "profiles": {profile: [path.name]}}
    (root / "checked").mkdir(exist_ok=True)
    (root / "checked/inputs.json").write_text(json.dumps(registry))
    (root / "MAG_REAL/science").mkdir(parents=True, exist_ok=True)
    (root / "MAG_REAL/science/windows.json").write_text(json.dumps(
        {profile: {"sha256": digest, "rows": len(ROWS), "end": 5184100}}))
    return dict(schema="MAG_PILOT_JOB_1", job_id="fixture", profile=profile,
                source_sha256=digest, method="MostPopular", prefix_train_events=100,
                max_users=10, max_items=10, positive_rating=4.0,
                selection="source_order_train_prefix_first_seen_caps",
                cutoff_policy="calibration_windows_end_minus_60_days", cutoff_timestamp=100,
                params=dict(seed=17, k=2, rank=2, alpha=10.0, reg=0.1, steps=1, lr=0.01),
                requests=dict(count=3, warmup=1, repeats=2, seed=17, top_k=2),
                limits=dict(seconds=30.0, rss_bytes=2**30, model_bytes=64*2**20,
                            reserve_bytes=2**20, threads=1, rss_poll_seconds=0.02))


class Controls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mag_pilot_controls_")
        self.root = Path(self.temp.name)
        self.job = fixture(self.root)
        self.stop = self.root / "stop"

    def tearDown(self):
        self.temp.cleanup()

    def run_job(self, job=None, name="result", **kwargs):
        output = io.StringIO()
        with redirect_stdout(output):
            result = pilot.run_job(job or self.job, self.root / (name + ".json"), self.stop,
                                   root=self.root, **kwargs)
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(events[0]["event"], "phase")
        self.assertEqual(events[-1]["event"], "complete")
        return result

    def test_known_train_statistics_and_popularity_scores(self):
        result = self.run_job()
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["counts"]["source_rows_read"], 12)
        self.assertEqual(result["counts"]["after_cutoff"], 3)
        self.assertEqual(result["counts"]["train_prefix_events"], 9)
        self.assertEqual(result["counts"]["accepted_events"], 9)
        self.assertEqual(result["counts"]["positive_events"], 7)
        self.assertEqual({k: result["matrix"][k] for k in ("users", "items", "nnz", "history_nnz")},
                         dict(users=4, items=4, nnz=6, history_nnz=8))
        # Independent count: item frequencies among distinct positive user pairs.
        expected = hashlib.sha256(struct.pack("<4d", 2., 1., 2., 1.) * 6).hexdigest()
        self.assertEqual(result["requests"]["score_sha256"], expected)
        self.assertEqual(result["requests"]["executed"], 6)
        self.assertFalse(result["scientific_admission"])
        self.assertFalse(result["heldout_metrics"])
        self.assertGreater(result["timings"]["fit_seconds"], 0)
        self.assertGreater(result["rss"]["sampled_peak_bytes"], 0)

    def test_all_five_real_model_fits_and_scores_on_ml20_format(self):
        job = fixture(self.root, "ML20")
        for method in sorted(pilot.METHODS):
            case = deepcopy(job)
            case["method"] = method
            case["params"]["steps"] = 3
            result = self.run_job(case, method)
            self.assertEqual(result["method"], method)
            self.assertEqual(result["requests"]["executed"], 6)
            self.assertGreater(result["timings"]["fit_seconds"], 0)
            self.assertGreater(result["timings"]["score_requests_seconds"], 0)

    def test_nested_prefixes_and_explicit_caps(self):
        first = deepcopy(self.job)
        first["prefix_train_events"] = 6
        result = self.run_job(first, "small")
        self.assertEqual(result["counts"]["accepted_events"], 6)
        self.assertEqual(result["matrix"]["nnz"], 4)
        self.assertEqual(result["matrix"]["users"], 3)
        self.assertTrue(result["counts"]["prefix_satisfied"])
        self.assertFalse(result["counts"]["source_reader_exhausted"])
        capped = deepcopy(self.job)
        capped["max_users"] = 2
        capped["max_items"] = 2
        result = self.run_job(capped, "capped")
        self.assertEqual(result["counts"]["train_prefix_events"], 9)
        self.assertEqual(result["counts"]["accepted_events"], 5)
        self.assertEqual(result["counts"]["excluded_by_caps"], 4)
        self.assertEqual(result["matrix"]["nnz"], 3)
        self.assertEqual(result["matrix"]["users"], 2)
        self.assertEqual(result["matrix"]["items"], 2)

    def test_source_receipt_reuses_only_unchanged_identity(self):
        receipt = self.root / "source.json"
        first = self.run_job(name="first", source_receipt=receipt)
        self.assertFalse(first["source"]["checksum_receipt_reused"])
        second = self.run_job(name="second", source_receipt=receipt)
        self.assertTrue(second["source"]["checksum_receipt_reused"])
        # Touching the unchanged archive forces checksum verification again.
        import os
        path = self.root / "data/mag_verified_cache/ML1.zip"
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1000000000))
        third = self.run_job(name="third", source_receipt=receipt)
        self.assertFalse(third["source"]["checksum_receipt_reused"])

    def test_stale_sha_and_changed_source_rejected_without_result(self):
        bad = deepcopy(self.job)
        bad["source_sha256"] = "0" * 64
        with self.assertRaisesRegex(pilot.PilotError, "SOURCE_PIN_MISMATCH"):
            self.run_job(bad, "bad-pin")
        self.assertFalse((self.root / "bad-pin.json").exists())
        path = self.root / "data/mag_verified_cache/ML1.zip"
        original = path.read_bytes()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with self.assertRaisesRegex(pilot.PilotError, "SOURCE_SHA_CHANGED"):
            self.run_job(name="bad-bytes")
        self.assertFalse((self.root / "bad-bytes.json").exists())

    def test_stop_time_rss_and_model_guards_publish_no_result(self):
        self.stop.write_text("stop")
        with self.assertRaises(pilot.PilotError) as found:
            self.run_job(name="stopped")
        self.assertEqual(found.exception.status, "INTERRUPTED")
        self.stop.unlink()
        short = deepcopy(self.job)
        short["limits"]["seconds"] = 1e-12
        with self.assertRaises(pilot.PilotError) as found:
            self.run_job(short, "timeout")
        self.assertEqual(found.exception.status, "TIMEOUT")
        with self.assertRaises(pilot.PilotError) as found:
            self.run_job(name="rss", rss=lambda: (2**31, 2**31, "CONTROL"))
        self.assertEqual(found.exception.status, "RESOURCE_LIMIT")
        ease = deepcopy(self.job)
        ease["method"] = "EASE"
        ease["limits"]["model_bytes"] = 1
        _, _, ranking = pilot.runtime(1)
        with patch.object(ranking, "fit", side_effect=AssertionError("allocation must not start")):
            with self.assertRaisesRegex(pilot.PilotError, "MODEL_ALLOCATION_ESTIMATE"):
                self.run_job(ease, "model")
        for name in ("stopped", "timeout", "rss", "model"):
            self.assertFalse((self.root / (name + ".json")).exists())

    def test_changed_during_train_read_is_rejected(self):
        original = pilot.raw_ratings

        def altered(path, profile):
            for row in original(path, profile):
                yield row
            import os
            st = path.stat()
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1000000000))

        with patch.object(pilot, "raw_ratings", altered):
            with self.assertRaisesRegex(pilot.PilotError, "SOURCE_CHANGED_DURING_READ"):
                self.run_job(name="race")
        self.assertFalse((self.root / "race.json").exists())

    def test_cli_stop_receipt_and_exit_code(self):
        self.stop.write_text("stop")
        job_path = self.root / "job.json"
        job_path.write_text(json.dumps(self.job))
        result_path = self.root / "cli-result.json"
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = pilot.main(["--job", str(job_path), "--result", str(result_path),
                                    "--stop-file", str(self.stop)])
        self.assertEqual(exit_code, 130)
        receipt = json.loads(output.getvalue())
        self.assertEqual(receipt["status"], "INTERRUPTED")
        self.assertFalse(receipt["result_written"])
        self.assertFalse(result_path.exists())

    def test_native_allocation_failure_is_resource_limit(self):
        job_path = self.root / "job.json"
        job_path.write_text(json.dumps(self.job))
        result_path = self.root / "memory-result.json"
        output = io.StringIO()
        with patch.object(pilot, "run_job", side_effect=MemoryError("CONTROL_NATIVE_ALLOCATION")):
            with redirect_stdout(output):
                exit_code = pilot.main(["--job", str(job_path), "--result", str(result_path),
                                        "--stop-file", str(self.stop)])
        self.assertEqual(exit_code, 137)
        receipt = json.loads(output.getvalue())
        self.assertEqual(receipt["status"], "RESOURCE_LIMIT")
        self.assertEqual(receipt["code"], "ALLOCATION_MEMORY_ERROR")
        self.assertFalse(result_path.exists())

    def test_queue_memory_reason_precedes_cooperative_exit(self):
        import pilot_queue as queue

        class Store:
            def list(self, prefix):
                return []

            def put(self, key, value):
                pass

        class Child:
            scope, pid = "CONTROL_NO_PROCESS", 0

            def __init__(self, *args):
                pass

            def memory_exceeded(self):
                return True

            def poll(self):
                return 130

            def terminate(self):
                pass

            def close(self):
                pass

        worker = pilot.ROOT / "scripts/pilot_workload.py"
        job = dict(id="memory130", argv=[sys.executable, "unused", "{result_file}", "{stop_file}"],
                   cwd=".", timeout_seconds=10,
                   inputs=[dict(path="scripts/pilot_workload.py", sha256=hashlib.sha256(worker.read_bytes()).hexdigest())])
        with patch.object(queue, "PosixChild", Child), patch.object(queue, "WindowsChild", Child):
            with redirect_stdout(io.StringIO()):
                result = queue.run_attempt(Store(), job, "review", self.root,
                                           time.monotonic()+10, 1, lambda: None, None, lambda *_: None)
        self.assertEqual(result["reason"], "JOB_MEMORY_LIMIT")
        self.assertEqual(result["exit"], 130)
        self.assertEqual(result["status"], "RESOURCE_LIMIT")


if __name__ == "__main__":
    print("PURPOSE: bounded MovieLens TRAIN calibration controls, not research metrics", flush=True)
    unittest.main(verbosity=2)
