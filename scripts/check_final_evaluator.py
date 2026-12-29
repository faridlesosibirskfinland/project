"""Cross-check queue, committed freeze, real X05 fit and independent scoring."""

from pathlib import Path
import tempfile
import unittest
from check_ctr_study import block_for
from check_full_study_executor import PLAN, validation, result, SIGNATURE, ROOT
from executor_core import freeze
from thesis import Study, read, encode, digest
from final_evaluator import FinalEvaluator, seal


class Checks(unittest.TestCase):
    def test_barrier(self):
        stop = lambda: False
        with tempfile.TemporaryDirectory() as work:
            state = Path(work)
            q = Study(state, read(ROOT / "checked/scope.json"), {})
            block, split = block_for(state, "AV")
            block.signature = SIGNATURE
            evaluator = FinalEvaluator(state, {tuple(block.key): block}, PLAN, SIGNATURE)
            key = [*block.key, "PriorCTR"]
            with self.assertRaises(RuntimeError):
                evaluator.evaluate("run", key, "trial", "x", stop)
            rows = []
            for job in PLAN[:606]:
                if job[0] == "split":
                    body = split if job[1:] == block.key else {"control": True}
                elif job[1:3] == block.key:
                    body = block.validate_trial_set("run", job[1:], block.grids[job[3]], split, stop)
                else:
                    body = validation(job[1:])
                rows.append(result(job, body, "run"))
            frozen = freeze(PLAN, [r["body"] for r in rows[68:]], SIGNATURE)
            rows.append(result(["freeze"], frozen, "run"))

            def save(db, pos):
                payload = encode(rows[pos])
                db.execute(
                    "INSERT OR REPLACE INTO results VALUES(?,?,?,?)",
                    ("run", pos, payload, digest(["run", pos, PLAN[pos], payload])),
                )

            with q.db() as db:
                db.execute("INSERT INTO progress VALUES('run',607)")
                for i in range(len(rows)):
                    save(db, i)
            path = state / "seals" / digest(["run", SIGNATURE]) / "freeze.json"
            with self.assertRaises(FileNotFoundError):
                evaluator.evaluate("run", key, "trial", digest(frozen), stop)
            seal(path, frozen)
            with self.assertRaisesRegex(RuntimeError, "SEAL_CHANGED"):
                seal(path, {"choices": []})
            with self.assertRaisesRegex(RuntimeError, "FINAL_PARAMETERS"):
                evaluator.evaluate("run", key, "other", digest(frozen), stop)
            results = []
            for m in block.grids:
                print("Evaluating", m, flush=True)
                results.append(evaluator.evaluate("run", [*block.key, m], "trial", digest(frozen), stop))
            self.assertEqual(len(block.analyze(results, stop)["summary"]), 9)
            prior = next(r for r in results if r["key"] == key)
            self.assertEqual(prior["repeats"][0]["metrics"]["roc_auc"], 0.5)
            self.assertEqual(prior, evaluator.evaluate("run", key, "trial", digest(frozen), stop))
            frozen["choices"][0]["config"] = "second"
            rows[606]["sha"] = digest(rows[606]["body"])
            with q.db() as db:
                save(db, 606)
            with self.assertRaises(RuntimeError):
                evaluator.evaluate("run", key, "trial", digest(frozen), stop)


if __name__ == "__main__":
    unittest.main()
