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
print("COMPONENT_ONLY 60/538 23/122 qualified=0")
