"""Engineering test with raw archives and actual worker processes. No admission."""

from dataclasses import asdict
import math
from pathlib import Path
import tempfile
import unittest
from check_ctr_full_block import fixtures, archive, full_rows
from ctr_study import CTRStudy, PARAMETERS, score
from thesis import digest


def block_for(state, profile):
    rows, split, features, *_ = fixtures(profile)
    path = state / (profile + ".archive")
    source = archive(path, profile, rows)
    params = {
        name: {
            "trial": {k: {"batch": 2, "lr": 0.05, "min_leaf": 1, "clip_norm": 1.0}.get(k, 2) for k in keys}
        }
        for name, keys in PARAMETERS.items()
    }
    spec = dict(
        source=asdict(source),
        split=asdict(split),
        features=asdict(features),
        validation_seed=17,
        final_seeds=[29],
        grids=params,
        max_model_bytes=10**7,
        shard_rows=3,
    )
    block = CTRStudy(state, spec, digest("control"))
    result = block.prepare_full("run", full_rows(path, profile, lambda: False), lambda: False)
    return block, result


class Checks(unittest.TestCase):
    def test_training(self):
        for profile in ("AV", "CR"):
            with tempfile.TemporaryDirectory() as work:
                block, split = block_for(Path(work), profile)
                stop = lambda: False
                folder, parts = block.inputs("run", split, stop)
                for method, grid in block.grids.items():
                    with self.subTest(method=method, profile=profile):
                        key = block.key + [method]
                        trial = block.validate_trial_set("run", key, grid, split, stop)["trials"][0]
                        self.assertTrue(math.isfinite(trial["value"]))
                        self.assertEqual(trial["metrics"]["rows"], 3)
                        print(profile, method, trial["prediction"]["mode"], flush=True)
                        if method == "PriorCTR":
                            self.assertAlmostEqual(trial["value"], math.log(2))
                            self.assertEqual(trial["metrics"]["roc_auc"], 0.5)
                        if method == "FM":
                            path, saved = block.predict("run", key, "trial", 17, split, None, stop)
                            (path.parent / "receipt.json").unlink()
                            _, again = block.predict("run", key, "trial", 17, split, None, stop)
                            self.assertEqual(saved, again)
                            path.write_bytes(b"changed")
                            with self.assertRaisesRegex(RuntimeError, "CTR_CACHE"):
                                block.predict("run", key, "trial", 17, split, None, stop)
                # Independent AUC example, labels 0,1,0. A tie counts half.
                path = Path(work) / "scores"
                path.write_bytes(b"[6,0.2]\n[7,0.8]\n[8,0.8]\n")
                from boot import sha

                self.assertEqual(score(folder, parts["validation"], path, sha(path), stop)["roc_auc"], 0.75)
                path.write_bytes(b"[0,0.5]\n")
                with self.assertRaisesRegex(RuntimeError, "CTR_PREDICTION_ROW"):
                    score(folder, parts["validation"], path, sha(path), stop)


if __name__ == "__main__":
    unittest.main()
