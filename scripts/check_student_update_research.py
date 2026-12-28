#!/usr/bin/env python3
"""Check the new site-updater delivery using two existing isolated Git controls."""
from __future__ import annotations

import hashlib
import importlib.util
import argparse
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path,
                        default=ROOT.parent / "delivery_FULL_STUDY/STUDENT_UPDATE_RESEARCH.py")
    options = parser.parse_args()
    helper = load("student_research_under_test", "scripts/student_update_research.py")
    old = load("student_prior_delivery", "scripts/student_update_pilot.py")
    helper.verify_installed(ROOT)
    assert len(helper.PINS) == 22
    assert helper.COMPLETED == old.COMPLETED and len(helper.COMPLETED) == 37
    assert helper.PLAN_SHA == old.PLAN_SHA and helper.MINIMUM_BASE == old.MINIMUM_BASE
    delivery = options.delivery.resolve()
    raw = (ROOT / "scripts/student_update_research.py").read_bytes()
    assert delivery.read_bytes() == raw
    assert b"select 3 hours" not in raw
    assert b"after the part stops" not in raw
    assert b'scientific_launch="NOT_REQUESTED"' in raw
    assert b'PASS_SITE_UPDATED' in raw
    print("PASS: 22 actual installed file pins; all 37 native results retained; site update does not request training")
    controls = load("research_git_controls", "scripts/check_student_update_pilot.py")
    controls.update = helper
    suite = unittest.TestSuite(controls.StudentUpdateChecks(name) for name in (
        "test_fast_forward_preserves_state_and_starts_only_after_checks",
        "test_modified_published_pin_refuses_launch_after_safe_fast_forward",
    ))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("DELIVERY_SHA256:", hashlib.sha256(raw).hexdigest())
    print("SCOPE: local fixture Git only; no external push, Windows launch or scientific run")


if __name__ == "__main__":
    main()
