"""Small independent R11 checks on the production reader, worker and metrics."""

from pathlib import Path
import tempfile
import zipfile
import sqlite3
import unittest
import numpy as np
from scipy import sparse
from study_inventory import digest
from r11_study import GRIDS, orders, partition
from full_study_release import r11_factory
from basket_worker import estimator
from boot import sha


def go():
    return False


class Baskets(unittest.TestCase):
    def test_numeric(self):
        x = np.array([[1.0, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 1], [0, 1, 1, 0]])
        seen = [0, 3]
        count = x.sum(0)
        for method in GRIDS:
            matrix = x.T @ x
            np.fill_diagonal(matrix, 0)
            if method == "ItemKNN":
                matrix /= np.sqrt(np.outer(count, count))
                matrix[np.arange(4), np.argsort(-matrix, kind="stable")[:, 3]] = 0
            elif method == "Apriori-Lift":
                matrix *= len(x) / np.outer(count, count)
            score = count.copy() if method == "MostPopular" else matrix[seen].sum(0)
            expected = sorted([1, 2], key=lambda i: (-score[i], i))
            f = estimator(sparse.csr_matrix(x), method, {"k": 3} if method == "ItemKNN" else {}, 1048576)
            self.assertEqual(f(seen), expected)

    def test_ic(self):
        with sqlite3.connect(":memory:") as db, tempfile.TemporaryDirectory() as work:
            records = []
            for oid in range(1, 5):
                records.append(
                    (
                        "orders.csv",
                        dict(
                            order_id=oid,
                            user_id="A",
                            order_number=oid,
                            eval_set="prior" if oid < 4 else "train",
                        ),
                    )
                )
            for oid in range(1, 5):
                for item in range(3):
                    records.append(
                        (
                            "order_products__" + ("prior" if oid < 4 else "train") + ".csv",
                            dict(product_id=str(item), order_id=oid),
                        )
                    )
            self.assertEqual(orders(db, "IC", records, go)["folds"], {"0": 2, "1": 1, "2": 1})
            self.assertEqual(partition(db, 2, Path(work) / "part", "IC", go)["queries"], 1)

    def test_tf(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "data/mag_verified_cache/TF.zip"
            path.parent.mkdir(parents=True)
            data = ["date,CUSTOMER_ID,x,x,x,PRODUCT_ID,qty"]
            for d in range(1, 21):
                for u in range(3):
                    for i in range(5):
                        data.append(f"01/{d:02d}/2001,{u},a,b,c,{(i + d + u) % 12},1")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("ta_feng_all_months_merged.csv", "\n".join(data))
            block = r11_factory(
                root,
                root / "state",
                dict(profile="TF", grids=GRIDS, archive_sha256=sha(path), max_bytes=2**24),
                plan=[],
                signature=digest("fixture"),
                history_path=None,
            )
            split = block.prepare("run", go)
            self.assertEqual(split["metadata"]["folds"], {"0": 48, "1": 6, "2": 6})
            results = []
            for m, grid in GRIDS.items():
                key = ["R11", "TF", m]
                trials = block.validate_trial_set("run", key, grid, split, go)["trials"]
                choice = max(trials, key=lambda t: t["value"])["config"]
                pred, saved = block.predict("run", key, choice, split, "freeze", go)
                metrics = block.score(pred, saved, split, go)
                self.assertEqual(metrics["customers"], 3)
                results.append(
                    dict(key=key, run="run", freeze="freeze", split=digest(split), metrics=metrics)
                )
                self.assertEqual(block.predict("run", key, choice, split, "freeze", go)[1], saved)
                print("PASS R11", m, flush=True)
            self.assertEqual(len(block.analyze(results, go)["vs_popular"]), 3)
            pred.write_bytes(b"bad")
            with self.assertRaisesRegex(RuntimeError, "R11_CACHE"):
                block.predict("run", key, choice, split, "freeze", go)


if __name__ == "__main__":
    unittest.main(verbosity=2)
