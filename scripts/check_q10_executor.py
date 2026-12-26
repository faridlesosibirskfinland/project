"""Protocol isolation test only. Does not grant qualification."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / p) for p in ("MAG_REAL/scripts", "MAG_Handoff/app")]
from thesis import read, compile_plan
from study_executor import StudyExecutor

plan = compile_plan(read(root / "checked/scope.json"))


class Control:
    def split(self, rid, k, inputs, stop):
        return list(k)

    def validation(self, rid, k, model, split, stop):
        assert model == k[-1] and split == list(k[:2])
        return {"model": model}

    def test(self, rid, k, model, split, selection, stop):
        assert selection == {"model": k[-1]} and list(k[:2]) == split
        return list(k)

    def analysis(self, rid, k, results, stop):
        assert all(v == [*k, m] for m, v in results.items())
        return len(results)

    def report(self, rid, groups, stop):
        assert len(groups) == 68
        return sum(groups.values())

    def validate(self, j, r):
        return r is not None


e = StudyExecutor(
    plan,
    None,
    {j[3]: j[3] for j in plan if j[0] == "test"},
    {},
    Control(),
    "control",
    False,
)
history = []
for job in plan:

    def run():
        return e.execute_interruptible("control", job, history, lambda: False)

    if job == ["test", *e.keys[0]]:
        h = history[-1]["value"][0]
        good = h["sha256"]
        h["sha256"] = "0" * 64
        try:
            run()
        except Exception as exc:
            assert "FREEZE_MISMATCH" in str(exc)
        else:
            raise AssertionError("freeze ignored")
        h["sha256"] = good
    result = run()
    assert e.validate(job, result)
    history.append(result)
assert history[-1]["value"] == 538 and not e.approved
print(
    "PASS 1214 control operations, frozen selection, 538 keys, 68 separate analysis blocks, tamper rejected"
)
