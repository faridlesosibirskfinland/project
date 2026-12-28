#!/usr/bin/env python3
"""Exercise the actual controller, queue and five real fits on a tiny ML fixture.

This is an integration control, not a dataset benchmark or a Windows acceptance.
Only the fixture registry and the controller's fixture source pin are substituted.
Worker, queue and ranking implementation files are copied without modification.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")]
import pilot_control


class Integration(unittest.TestCase):
    def test_controller_queue_worker_and_archive(self):
        with tempfile.TemporaryDirectory(prefix="pilot_integrated_", dir=ROOT / "logs") as folder:
            root = Path(folder)
            for name in ("scripts/pilot_queue.py", "scripts/pilot_workload.py",
                         "MAG_REAL/scripts/ranking_core.py", "MAG_REAL/scripts/boot.py"):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            source = root / "data/mag_verified_cache/ML1.zip"
            source.parent.mkdir(parents=True)
            rows = [(1, 1, 5, 10), (1, 2, 2, 11), (2, 2, 4, 12), (2, 3, 5, 13),
                    (3, 1, 1, 14), (3, 3, 4, 15), (1, 1, 5, 16), (4, 4, 5, 18),
                    (2, 1, 5, 19), (99, 99, 5, 110)]
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("ml-1m/ratings.dat", "".join("::".join(map(str, row)) + "\n" for row in rows))
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            (root / "checked").mkdir()
            (root / "checked/inputs.json").write_text(json.dumps({
                "files": {"ML1.zip": {"sha": sha, "size": source.stat().st_size}},
                "profiles": {"ML1": ["ML1.zip"]}}), encoding="utf-8")
            (root / "MAG_REAL/science").mkdir()
            (root / "MAG_REAL/science/windows.json").write_text(json.dumps({
                "ML1": {"sha256": sha, "rows": len(rows), "end": 100 + 60 * 86400}}), encoding="utf-8")
            control = pilot_control.Pilot(root, root / "state")
            try:
                with patch.object(pilot_control, "SOURCE_SHA", {"ML1": sha}), \
                     patch.object(pilot_control, "PREFIXES", (100,)):
                    control.command(dict(action="start", id="", hours=1, parts=1))
                    deadline = time.monotonic() + 55
                    while control.busy() and time.monotonic() < deadline:
                        time.sleep(.05)
                    self.assertFalse(control.busy(), "Tiny integration fixture exceeded 55 seconds")
                    snap = control.snapshot()
                    self.assertEqual(snap["state"], "ALL_COMPLETE", snap)
                    self.assertEqual((snap["done"], snap["total"]), (5, 5))
                    self.assertIsInstance(snap["jobs"], list)
                    self.assertEqual({row["status"] for row in snap["jobs"]}, {"COMPLETE"})
                    self.assertTrue(all(row["elapsed_seconds"] > 0 for row in snap["jobs"]))
                    area = root / "logs/study_pilot" / snap["id"]
                    results = [json.loads(p.read_text(encoding="utf-8"))
                               for p in (area / "queue/attempts").glob("*/result.json")]
                    self.assertEqual({r["method"] for r in results}, set(pilot_control.METHODS))
                    self.assertTrue(all(r["status"] == "COMPLETE" and not r["heldout_metrics"] for r in results))
                    self.assertTrue(all(r["source"]["sha256"] == sha for r in results))
                    self.assertTrue(all(r["timings"]["fit_seconds"] > 0 for r in results))
                    package = control.export(snap["id"])
                    with zipfile.ZipFile(io.BytesIO(package)) as archive:
                        manifest = json.loads(archive.read("archive_manifest.json"))
                        self.assertEqual(set(archive.namelist()) - {"archive_manifest.json"}, set(manifest["files"]))
                        for name, expected in manifest["files"].items():
                            self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected)
                        self.assertFalse(any("ML1.zip" in name for name in archive.namelist()))
                    before = sorted(p.name for p in (area / "queue/attempts").iterdir())
                    summary = area / "reuse.json"
                    replay = subprocess.run([sys.executable, "-I", "-B", "-u", "scripts/pilot_queue.py",
                        "--plan", str(area / "plan.json"), "--state", str(area / "queue"),
                        "--budget-seconds", "5", "--grace-seconds", "0.1", "--summary", str(summary)],
                        cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
                    self.assertEqual(replay.returncode, 0, replay.stdout)
                    receipt = json.loads(summary.read_text(encoding="utf-8"))
                    self.assertEqual(receipt["status"], "ALL_COMPLETE")
                    self.assertEqual(receipt["attempts"], [])
                    self.assertEqual(before, sorted(p.name for p in (area / "queue/attempts").iterdir()))
                    restarted = pilot_control.Pilot(root, root / "state")
                    self.assertEqual(restarted.snapshot()["state"], "ALL_COMPLETE")
                    print("REAL_PIPELINE: controller -> subprocess queue -> five real fit/rank jobs -> ZIP -> reuse PASS")
            finally:
                control.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
