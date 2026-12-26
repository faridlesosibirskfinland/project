"""Join typed records to exact scope keys. Never issue an admission."""

import json, hashlib
from pathlib import Path

p = Path("MAG_REAL/science")


def load(f):
    return json.loads((p / f).read_text(encoding="utf8"))


cells = json.loads(Path("checked/scope.json").read_text(encoding="utf8"))["cells"]
keys = {(r["task"], r["dataset"], r["method"]) for r in cells}
assert len(keys) == len(cells) == 538
joined = {}
for fn in ["blind.json", "coreq.json"]:
    for r in load(fn):
        d = r["profile"]
        key = (
            "R01" if fn == "coreq.json" else "R20" if d == "MI" else "X05",
            d,
            r["method"],
        )
        assert key in keys and key not in joined
        if fn == "coreq.json":
            assert 0 <= r["max_error"] < r["limit"] <= 1.0e-8
        else:
            assert r["hidden_labels"] == "INVARIANT" and min(r["groups"]) > 0
        joined[key] = fn
assert len(joined) == 60 and len(set(k[2] for k in joined)) == 23
extra = [
    "content.json", "factors.json", "seq3.json",
    "graph.json",
    "ratings.json",
    "prefix.json",
    "lists.json",
    "policy.json",
    "neural.json",
    "bandit.json",
    "target.json",
]
for fn in extra:
    for r in load(fn):
        key = (r["task"], r["profile"], r["method"])
        assert key in keys and key not in joined, key
        assert r.get("invariant") is True or r.get("check") or r.get("checks")
        joined[key] = fn
calls = load("contracts538.json")
contracts = {(r["task"], r["profile"], r["method"]): r for r in calls}
assert len(calls) == 538 and set(contracts) == keys
assert all("error" not in r and len(r["output"]) == 64 for r in calls)
assert len(load("origins.json")) == 8
for d, r in load("windows.json").items():
    assert 0 < r["validation"]["eligible"] <= r["validation"]["active_positive"]
    assert 0 < r["test"]["eligible"] <= r["test"]["active_positive"]
    path = Path("data/mag_verified_cache") / (
        d + dict(AB=".csv", GO=".gz").get(d, ".zip")
    )
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == r["sha256"]
    print(d, r["rows"], r["validation"]["eligible"], r["test"]["eligible"])
files = [
    p / n for n in ("blind.json", "coreq.json", "windows.json", "origins.json")
] + [p.parent / "scripts" / n for n in ("heldout.py", "ranking_core.py")]
files += [p / n for n in extra + ["contracts538.json"]]
files += sorted(f for f in (p.parent / "scripts").glob("*_core.py") if f not in files)
files += sorted((p.parent / "scripts").glob("*_checks.py"))
import csv

with (p / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(
        [
            "task",
            "profile",
            "method",
            "contract",
            "component",
            "split_technical",
            "boundary_ties",
            "empty",
            "remaining_method_check",
            "admission",
        ]
    )
    methods = {r["method"]: r for r in load("methods.json")}
    for key in sorted(keys):
        call = contracts[key]
        w.writerow(
            [
                *key,
                "OUTPUT_CHECKED",
                joined.get(key, ""),
                call["split"],
                call.get("boundary_ties", ""),
                call.get("empty", ""),
                methods[key[2]]["check"],
                methods[key[2]]["admission"],
            ]
        )
record = dict(
    status="COMPONENT_ONLY",
    pins={f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    cells=[
        dict(task=t, dataset=d, method=m, component=joined.get((t, d, m)))
        for t, d, m in sorted(keys)
    ],
)
(p / "stage.json").write_text(
    json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
)
print(
    "COMPONENT_ONLY",
    len(joined),
    len(set(k[2] for k in joined)),
    "tasks",
    len(set(k[0] for k in joined)),
    "profiles",
    len(set(k[1] for k in joined)),
)
