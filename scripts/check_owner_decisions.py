"""No release is manufactured. Independently validate the applied subset and rejection cases."""

import math
import unittest
from copy import deepcopy
from pathlib import Path
import tempfile
import zipfile
import io
import csv
import numpy as np
from study_inventory import ROOT, read, sha, compile_plan, digest
from approved_design import effective
from decision_guard import verify_design
from outcome_core import analyze
from study_proposal import proposal
from ctr_study import CTRStudy
from windows_isolation import checked_tree, copy_inputs, publish, Startup
import ctypes
from thesis import Study


class Checks(unittest.TestCase):
    def test_owner(self):
        file = ROOT / "project/STUDY_PROPOSAL.json"
        design = read(file)
        decision = ROOT / "project/DECISIONS_20261229.md"
        source = ROOT / "TASK_CODEX_HIGH_CLOSE_FULL_STUDY_20261229.md"
        if source.exists():
            text = source.read_text().split("## 3. ", 1)[1].split("## 4. ", 1)[0].strip()
            self.assertIn(text, decision.read_text())
            self.assertIn(sha(source), decision.read_text())
        self.assertEqual(len(design["blocks"]), 68)
        self.assertEqual(sum(len(x["methods"]) for x in design["blocks"].values()), 538)
        r = design["R01"]
        self.assertEqual(len(r["grids"]), 26)
        self.assertEqual(sum(len(g) for g in r["grids"].values()) * 5, 250)
        self.assertEqual(sum(map(len, r["final_seeds"].values())) * 5, 450)
        self.assertEqual(sum(len(g) for x in design["X05"].values() for g in x["grids"].values()), 34)
        self.assertEqual(sum(len(x["grids"]) * len(x["final_seeds"]) for x in design["X05"].values()), 90)
        self.assertEqual(design["X05"]["AV"]["features"]["categorical_columns"], list(range(2, 23)))
        self.assertEqual(design["X05"]["AV"]["features"]["ignored_columns"], [1])
        rec = effective("RecVAE", next(iter(r["grids"]["RecVAE"].values())))
        self.assertNotIn("beta", rec["params"])
        diff = effective("DiffRec", next(iter(r["grids"]["DiffRec"].values())))
        self.assertEqual(
            diff["inference"], dict(initial_noise_steps=0, reverse_steps=diff["params"]["steps"])
        )
        changed = deepcopy(design["X05"]["AV"])
        changed["features"].update(ignored_columns=[], categorical_columns=list(range(1, 23)))
        with self.assertRaisesRegex(RuntimeError, "AV_HOUR_SPLIT_ONLY"):
            CTRStudy(ROOT, changed, digest("control"))
        inputs = read(ROOT / "checked/scope.json")
        plan = compile_plan(inputs)
        contract = dict(decision_sha256=sha(decision), design_sha256=sha(file))
        blocks = {}
        for job, t, p in plan[:68]:
            spec = {}
            if t == "X05":
                spec = design[t][p]
            if t in ("R01", "R02"):
                spec = {"settings": dict(r, profile=p, resources=dict(max_bytes=8 * 2**30))}
                if t == "R01":
                    spec["settings"].update(r["windows"][p])
                else:
                    from r02_sources import FOLDS

                    spec["settings"].update(FOLDS)
            blocks[t, p] = dict(factory=t.lower() + "-v1", spec=spec)
        grid = {("R01", "ML1", "ItemKNN"): deepcopy(r["grids"]["ItemKNN"])}
        verify_design(ROOT, plan, blocks, grid, contract)
        next(iter(grid.values()))["primary"]["k"] = 13
        with self.assertRaisesRegex(RuntimeError, "CANDIDATES"):
            verify_design(ROOT, plan, blocks, grid, contract)
        with self.assertRaisesRegex(RuntimeError, "DECISION_ANCHOR"):
            verify_design(ROOT, plan, blocks, grid, dict(contract, design_sha256="changed"))
        print("PASS original 824 calls R01/X05, AV hour, RecVAE, DiffRec, changed design rejected")

    def test_inference(self):
        def row(name, values):
            return dict(
                key=["R01", "ML1", name],
                window="fixture",
                freeze="fixture",
                repeats=[
                    dict(seed=i, units=[[j, x, 0.0] for j, x in enumerate(v)]) for i, v in enumerate(values)
                ],
            )

        args = proposal()["R01"]["analysis"]
        values = [
            row("MostPopular", [[0.5, 0.5, 0.5]]),
            row("ItemKNN", [[0.3, 0.6, 0.9]]),
            row("EASE", [[0.8, 0.8, 0.8]]),
            row("iALS", [[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]]),
        ]
        result = analyze(values, lambda: False, **args)
        self.assertTrue(result["confirmatory"])
        self.assertAlmostEqual(result["vs_baseline"]["iALS"]["difference"], 0.0)
        self.assertEqual(len(result["per_seed"]["iALS"]), 2)
        rng = np.random.default_rng(17)
        d = np.array([0.3, 0.6, 0.9]) - 0.5
        means = np.sort(d[rng.integers(3, size=(100000, 3))].mean(1))
        expected = []
        for q in [0.05 / 30, 1 - 0.05 / 30]:
            t = q * (len(means) - 1)
            expected.append(means[math.floor(t)] * (1 - t % 1) + means[math.ceil(t)] * (t % 1))
        np.testing.assert_allclose(result["vs_baseline"]["ItemKNN"]["interval"], expected)
        values[-1]["repeats"][0]["units"].pop()
        with self.assertRaisesRegex(RuntimeError, "UNITS"):
            analyze(values, lambda: False, **args)
        print("PASS 100000 user draws, seed averaging, Bonferroni, missing pair rejected")

    def test_windows_staging(self):
        self.assertEqual(ctypes.sizeof(Startup), 112)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            state = folder / "state"
            writable = state / "validation"
            writable.mkdir(parents=True)
            data = folder / "train"
            data.write_bytes(b"past")
            (state / "truth").write_bytes(b"private")
            base = folder / "stage"
            scratch = base / "work"
            scratch.mkdir(parents=True)
            request = dict(
                root=str(state), writable=[str(writable)], history=[[str(data), {"file_sha256": sha(data)}]]
            )
            staged = copy_inputs(request, base, scratch)
            self.assertFalse(any(f.name == "truth" for f in base.rglob("*")))
            (staged[0][0] / "receipt").write_bytes(b"done")
            publish(staged)
            self.assertEqual((writable / "receipt").read_bytes(), b"done")
            (staged[0][0] / "linked").hardlink_to(state / "truth")
            with self.assertRaises(RuntimeError):
                publish(staged)
            with self.assertRaises(RuntimeError):
                checked_tree(staged[0][0])
        print("PASS Windows staging paths on Linux; NT token and ACL not exercised")

    def test_tables(self):
        with tempfile.TemporaryDirectory() as work, io.BytesIO() as data:
            q = Study(Path(work), read(ROOT / "checked/scope.json"), {})
            q.plan = [["test", "X07", "OB", "UniformPolicy"]]
            body = dict(config="fixed", metrics=dict(dr=0.5, dr_interval=[0.1, 0.9], units={"no": "export"}))
            with zipfile.ZipFile(data, "w") as archive:
                q._tables(archive, [{"body": body}])
            with zipfile.ZipFile(data) as archive:
                table = list(csv.reader(io.StringIO(archive.read("metrics.csv").decode("utf-8-sig"))))
                self.assertEqual([x[-2] for x in table[1:]], ["dr", "dr_interval_lower", "dr_interval_upper"])
            q.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
