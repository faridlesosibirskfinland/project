"""Integration with existing registered R01 storage controls. Linux only."""

from check_r01_registered_storage import RegisteredStorage, GO, outcomes
from check_r01_block import validate
from r01_worker import run
from unittest.mock import patch
import unittest


class Isolation(unittest.TestCase):
    def test_isolated_fit_predict(self):
        fixture = RegisteredStorage()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        block = fixture.block()

        def isolated(rid, key, grid, split, stop):
            return run(block, rid, stop, validation=[key, grid, split])

        with patch.object(block, "validate_trial_set", isolated):
            trials = validate(block, fixture.holder)
        self.assertTrue(all(t["status"] == "OK" for r in trials for t in r["trials"]))
        sealed = run(block, "control", GO, frozen=fixture.holder["lock"])
        self.assertEqual(len(sealed["outputs"]), 4)
        self.assertNotIn("truth", block._stores)
        with patch("executor_core.fit", side_effect=AssertionError("RETRAIN")):
            results = outcomes(block, fixture.holder)
            self.assertEqual(len(results), 3)
            self.assertIn("truth", block._stores)
            self.assertEqual(block.analyze(results, GO)["users"], 5)
        directory = block.root / "validation"
        cache = fixture.root / "old_cache"
        cache.write_bytes(b"denied")
        (directory / "alias").hardlink_to(cache)
        with self.assertRaisesRegex(RuntimeError, "R01_LINKED_WORKSPACE"):
            run(block, "control", GO, validation=[])
        (directory / "linked_truth").hardlink_to(fixture.root / fixture.spec["truth"]["path"])
        with self.assertRaisesRegex(RuntimeError, "FULL_EVENT_CHANGED"):
            run(block, "control", GO, validation=[])


if __name__ == "__main__":
    unittest.main(defaultTest="Isolation")
