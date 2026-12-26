import os, sys, sqlite3, tempfile, copy
from pathlib import Path

sys.path[:0] = [
    str(Path(x).resolve())
    for x in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")
]
from executor_core import freeze, predict_catalog, digest, np
from thesis import compile_plan, read
from ks_checks import compare

plan = compile_plan(read(Path("checked/scope.json")))
assert __debug__


def refuses(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError("not denied")


def row(k):
    return dict(
        key=k,
        phase="validation",
        code="unit",
        split="a",
        queries="b",
        pool="c",
        metric="unit",
        direction="max",
        configs=["x", "y", "z"],
        trials=[
            dict(config=c, status="OK" if c != "x" else "FAILED", seconds=1, value=i)
            for i, c in enumerate("xyz")
        ],
    )


v = [row(j[1:]) for j in plan if j[0] == "validation"]
assert all(c["config"] == "z" for c in freeze(plan, v, "unit")["choices"])
refuses(lambda: freeze(plan, v[:-1], "unit"))
for k, val in [
    ("queries", "changed"),
    ("pool", "other"),
    ("code", "different"),
    ("phase", "test"),
]:
    r = copy.deepcopy(v)
    r[0][k] = val
    refuses(lambda: freeze(plan, r, "unit"))
print(
    "PASS 538 choices, missing row, query drift, catalog drift, code drift, test injection rejected"
)
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "q"
    events = [
        (1, 1, 1, 1),
        (2, 1, 2, 0),
        (1, 2, 2, 1),
        (2, 2, 3, 1),
        (1, 3, 3, 1),
        (1, 4, 4, 1),
    ]
    run = lambda stop: predict_catalog(p, events, 3, "MostPopular", {}, 2, stop)
    count = iter([False, False, True])
    try:
        run(lambda: next(count))
    except InterruptedError:
        pass
    else:
        raise AssertionError
    with sqlite3.connect(p) as db:
        assert db.execute("select done from checkpoint").fetchone() == (1,)
    result = run(lambda: False)
    assert result == [[1, [3, 4]], [2, [1, 4]], [3, [1, 2]], [4, [3, 1]]]
    assert run(lambda: True) == result
    refuses(lambda: predict_catalog(p, events, 2, "MostPopular", {}, 2, lambda: False))
    refuses(lambda: predict_catalog(p, events, 3, "MostPopular", {}, 1, lambda: False))
    with sqlite3.connect(p) as db:
        db.execute("delete from predictions where pos=3")
    refuses(lambda: run(lambda: False))
print(
    "PASS catalog ties, unseen filtering, interrupt/resume, future inputs and corrupted tail"
)
x = np.eye(3)
assert (
    len(compare(dict(state=x, action=x, immediate=x, reward=np.ones(3), nextstate=x)))
    == 2
)
print("PASS fixture only X08, no real KS result")

from executor_core import Execution


class Control:
    def prepare(self, rid, stop):
        return dict(unit=True)

    def validate_trial_set(self, rid, k, method, split, stop):
        assert split == dict(unit=True) and k[2] == method
        return row(k)

    def evaluate(self, rid, key, config, lock, stop):
        assert config == "z"
        return dict(key=key, config=config, freeze=lock)

    def analyze(self, values, stop):
        assert len({tuple(v["key"][:2]) for v in values}) == 1
        return dict(count=len(values))


ctrl = Control()
run = Execution(
    plan,
    "unit",
    {tuple(j[1:]): ctrl for j in plan if j[0] == "split"},
    {r["key"][2]: r["key"][2] for r in v},
    {},
    ctrl,
    lambda values, stop: dict(total=sum(z["count"] for z in values)),
)
assert not run.approved
history = []
for job in plan:
    if job[0] == "test" and history[-1]["job"] == ["freeze"]:
        bad = copy.deepcopy(history)
        bad[-1]["body"]["choices"][0]["config"] = "x"
        bad[-1]["sha"] = digest(bad[-1]["body"])
        refuses(lambda: run.execute_interruptible("unit", job, bad, lambda: False))
    record = run.execute_interruptible("unit", job, history, lambda: False)
    assert run.validate(job, record)
    history.append(record)
assert history[-1]["body"] == {"total": 538}
print(
    "PASS executor 1214 dispatches with control markers only, altered selection denied"
)

from validation_core import R01Validation, evaluate
from unittest.mock import patch

with tempfile.TemporaryDirectory() as tmp:
    past = [(1, 1, 1, 1), (1, 2, 2, 1), (1, 2, 3, 1), (2, 3, 2, 1)]
    valid = [(3, 1, 3, 1), (4, 1, 4, 1), (4, 2, 1, 1), (4, 3, 2, 1)]
    go = lambda: False
    refuses(lambda: R01Validation(tmp, past + valid + [(5, 1, 2, 1)], 3, 5, 2, "unit"))
    block = R01Validation(tmp, past + valid, 3, 5, 2, "unit")

    def check(method):
        return block.validate_trial_set(
            "unit",
            ["R01", "ML1", method],
            {"a": {"rank": 1}},
            block.prepare("unit", go),
            go,
        )["trials"][0]["metrics"]

    result = check("MostPopular")
    assert (
        abs(result["ndcg"] - (1 + 1 / np.log2(3)) / 2) < 1e-14
        and result["eligible"] == 2
        and result["excluded"] == 1
        and result["recall"] == 1
    )
    with patch("executor_core.fit", side_effect=AssertionError):
        assert check("MostPopular") == result
    for method in ("ItemKNN", "UserKNN", "PureSVD", "EASE", "BPR-MF", "iALS"):
        assert 0 <= check(method)["ndcg"] <= 1
    refuses(lambda: evaluate([[1, [1, 3]], [2, [1]], [3, [1, 3]]], past, valid, 2, go))
    print(
        "R01 VALIDATION 7 paths, independent metrics, restart, leakage and seen exclusions PASS"
    )

from outcome_core import R01Outcome, analyze

with tempfile.TemporaryDirectory() as tmp:
    methods = ["MostPopular", "ItemKNN", "UserKNN", "PureSVD", "EASE", "BPR-MF", "iALS"]
    keys = [["R01", "ML1", m] for m in methods]
    params = {"rank": 1}
    lock = dict(
        choices=[dict(key=k, config="one", params_sha=digest(params)) for k in keys]
    )
    seeds = {m: [17, 29] if m in ["BPR-MF", "iALS"] else [17] for m in methods}
    grids = {m: dict(one=params) for m in methods}
    calls = []

    def private():
        calls.append(True)
        return valid

    worker = R01Outcome(tmp, past, private, 3, 5, 2, grids, seeds, lock)
    refuses(lambda: worker.evaluate("unit", keys[0], "one", "changed", go))
    refuses(lambda: worker.evaluate("unit", keys[0], "other", digest(lock), go))
    grids[methods[0]]["one"] = {"rank": 2}
    refuses(lambda: worker.evaluate("unit", keys[0], "one", digest(lock), go))
    assert not calls
    grids[methods[0]]["one"] = params
    results = [worker.evaluate("unit", key, "one", digest(lock), go) for key in keys]

    def analysis():
        return analyze(
            results,
            go,
            baseline="MostPopular",
            contrasts=["ItemKNN", "iALS", "EASE"],
            alpha=0.05 / 15,
            draws=2000,
            seed=42,
        )

    a = analysis()
    assert (
        a == analysis()
        and a["users"] == 2
        and a["quality"]["MostPopular"]["ndcg"] == result["ndcg"]
    )
    results[-1]["repeats"][0]["units"].pop()
    refuses(analysis)
    print(
        "R01 controlled outcome: seven scorers, seed aggregation, paired comparisons, parameter drift and missing unit PASS"
    )

class Feed:
    sources={"IC":{"sha":"a"*64}}
    keys=[["R10","IC","MostPopular"]]
    def ready(self):
        return True
    def rows(self,key,stop):
        yield from range(10001)

class Basket:
    def prepare_full(self,rid,rows,stop):
        return dict(value=sum(rows))

class Cut(Basket):
    def prepare_full(self,rid,rows,stop):
        return dict(value=next(rows))

run.full_inputs=Feed()
def split(b):
    return run.split_full(b,"control",["R10","IC"],lambda:False)
refuses(lambda:split(Cut()))
assert split(Basket())==dict(value=50005000,source_records=10001,source_sha256="a"*64)
print("PASS full stream consumed, shortened stream refused")
