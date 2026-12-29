"""X07 data, isolation, held-out independence and DR influence oracle."""

from pathlib import Path
import tempfile
import zipfile
import unittest
import numpy as np
from study_inventory import digest
from x07_study import BASE
from bandit_core import evaluate
from full_study_release import x07_factory
from boot import sha


def go():
    return False


class Policy(unittest.TestCase):
    def make(self, root, flip=0, probability=0.5):
        path = root / "data/mag_verified_cache/OB.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                BASE + "item_context.csv",
                "item_id,item_feature_0,item_feature_1,item_feature_2,item_feature_3\n0,0,f,1,a\n1,1,d,2,b\n",
            )
            rows = ["timestamp,item_id,position,click,propensity_score"]
            for t in range(20):
                for i in [0, 1]:
                    click = int(i == 1 and t % 3 == 0) ^ (flip if t >= 18 else 0)
                    rows.append(f"2020-01-01 01:00:{t:02d},{i},1,{click},{probability}")
                    rows.append(f"2020-01-01 01:00:{t:02d},{i},2,1,1")
            archive.writestr(BASE + "men.csv", "\n".join(rows))
        g = {
            "UniformPolicy": {"fixed": {}},
            "GreedyPolicy": {"fixed": {}},
            "SoftmaxPolicy": {"a": {"temperature": 0.5}, "b": {"temperature": 1.0}},
            "LinUCB": {"a": {"alpha": 0.3}, "b": {"alpha": 0.5}},
        }
        return x07_factory(
            root,
            root / "state",
            dict(grids=g, sha256=sha(path), campaign="random/men", position=1),
            plan=[],
            signature=digest("fixture"),
            history_path=None,
        )

    def test_policies(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            block = self.make(root)
            split = block.prepare("r", go)
            self.assertEqual(split["counts"], dict(train=32, valid=4, test=4))
            results = []
            for m, grid in block.grids.items():
                key = ["X07", "OB", m]
                trials = block.validate_trial_set("r", key, grid, split, go)["trials"]
                best = max(trials, key=lambda t: t["value"])["config"]
                out = block.predict("r", key, best, split, "freeze", go)
                metrics = block.score("r", split, out, True, go)
                a = np.array([0, 1, 0, 1])
                y = np.array([0, 1, 0, 0])
                pi = np.array(out["pi"])
                mu = np.array(out["mean"])
                ref = evaluate(pi, mu, a, y, np.full(4, 0.5))
                for k, v in ref.items():
                    self.assertAlmostEqual(metrics[k], v)
                scores = pi @ mu + 2 * pi[a] * (y - mu[a])
                self.assertAlmostEqual(
                    metrics["dr_interval"][1], scores.mean() + 1.959963984540054 * scores.std(ddof=1) / 2
                )
                results.append(dict(key=key, run="r", split=digest(split), freeze="f", metrics=metrics))
                print("PASS", m, "IPW, SNIPW, DR, ESS, interval")
            self.assertEqual(len(block.analyze(results, go)["results"]), 4)
            alt = self.make(root, flip=1)
            other = alt.prepare("r", go)
            self.assertEqual(alt.predict("r", key, best, other, "freeze", go), out)
            self.assertNotEqual(split["files"]["test"], other["files"]["test"])
            with self.assertRaisesRegex(RuntimeError, "OB_PROPENSITY"):
                self.make(root, probability=0.9).prepare("r", go)


if __name__ == "__main__":
    unittest.main()
