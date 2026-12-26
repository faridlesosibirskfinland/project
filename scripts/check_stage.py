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
    "content.json",
    "factors.json",
    "seq3.json",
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


def by_key(rows):
    indexed = {(r["task"], r["profile"], r["method"]): r for r in rows}
    assert len(indexed) == len(rows)
    return indexed


audit = by_key(load("q4_audit.json"))
fix = by_key(load("q4_corrected.json"))
assert set(audit) == keys - set(joined) == set(map(tuple, load("q4_scope.json")))
assert len(audit) == 98 and len(fix) == 22 and fix.keys() <= audit.keys()
for key, r in audit.items():
    if r["status"] == "INPUT_MISSING":
        assert key[:2] == ("X08", "KS")
        continue
    assert r["input"] == contracts[key]["input"] and len(r["output"]) == 64
    if r["output"] != contracts[key]["output"]:
        print("CHANGED_BYTES", key)
    if r["status"] in ("RANKING_ONLY", "PROTOTYPE_ONLY"):
        continue
    if key in fix:
        assert fix[key]["check"] and fix[key]["check"] != "COLLISION_SUFFIX_ONLY"
        joined[key] = "q4_corrected.json"
    elif r["status"] == "REPLAY" and r.get("check"):
        joined[key] = "q4_audit.json"
    else:
        raise ValueError(key)
extra += ["q4_scope.json", "q4_audit.json", "q4_corrected.json", "q4_sources.json"]
q5 = by_key(load("q5.json"))
assert set(q5) == keys - joined.keys() and len(q5) == 10
for key, r in q5.items():
    assert (
        len(r["input"]) == 64
        if key[1] == "KS"
        else r["input"] and all(len(a[2]) == 64 for a in r["input"].values())
    )
    if key[1] == "KS":
        assert r["raw_replay"] is False and r["controls"] == 2112
        assert r["check"] == (
            "PROPERTY_ONLY_NO_RAW_REPLAY"
            if key[2] == "MyopicPolicy"
            else "WINDOWS_SCORE_HASH_AND_FORMULA"
        )
    elif key[1] == "RD":
        assert r["dialogs"] == 8 and r["check"] in {
            "AUTHOR_RGCN_ATTENTION_CE",
            "MASKED_ATTENTION_GCN_GATE",
        }
    else:
        assert r["candidates"] >= 3 and r["check"] in {
            "AUTHOR_ENCODER_CE_PREFIX",
            "RQ_VAE_NN_SUFFIX_T5_PREFIX",
        }
    joined[key] = "q5.json"
extra.append("q5.json")
ks = load("ks_windows.json")
assert ks["admission"] is False and ks["status"] == "COMPONENT_ONLY"
assert (
    ks["dimensions"] == [32, 64]
    and ks["source"]
    == json.loads(Path("checked/inputs.json").read_text())["files"]["KS.gz"]["sha"]
)
assert len(ks["checks"]) == 2 and {c["method"] for c in ks["checks"]} == {
    "UniformPolicy",
    "MyopicPolicy",
}
for check in ks["checks"]:
    key = ("X08", "KS", check["method"])
    assert check["check"] == "FORMULA_AND_HIDDEN_REWARD" and len(check["output"]) == 64
    assert q5[key]["input"] == ks["combined_sha"]
    joined[key] = "ks_windows.json"
extra.append("ks_windows.json")
numeric = by_key(load("q6.json"))
assert len(numeric) == 35 and numeric.keys() <= keys
for (t, d, m), row in numeric.items():
    assert t == "R01" and row["source"] == load("windows.json")[d]["sha256"]
    assert row["scope"] == "TRAIN_SCORE_ONLY" and 0 <= row["max_error"] < 1e-9
extra.append("q6.json")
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
files.append(p.parent / "scripts" / "full_sources.json")
files.extend(p.parent/"scripts"/f for f in ("library_catalog.py","library_engine.py","online_ddpg.py"))
files.append(p/"engine_controls.json")
files.append(p/"q10.json")
files.extend(p.parent/"scripts"/f for f in ("q10_models.py","q10_solvers.py","kuai_control.py","generative_inputs.py","semantic_control.py"))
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
