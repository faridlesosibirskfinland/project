"""Maintainer-only. Attach optional compatibility evidence without changing admission."""

from pathlib import Path
import json, sys, hashlib
from importlib.metadata import version
from check_q9_inputs import verify


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


verify(sys.argv[1])
root = Path("MAG_REAL")
dst = root / "science"
methods = read(dst / "methods.json")
queue = read("checked/scope.json")["cells"]
records = read(sys.argv[2])
keys = {(c["dataset"], c["method"]) for c in queue}
by_name = {r["method"]: r for r in methods}
assert len(records) == len({(r["profile"], r["method"]) for r in records}) == 16
assert len({r["method"] for r in records}) == 15
for r in records:
    assert (
        (r["profile"], r["method"]) in keys
        and by_name[r["method"]]["tier"] == "REDUCED"
        and r["scope"] == "TRAINING_CONTROL_ONLY"
    )
    assert r["train_rows"] > 0 and r["resume_max_abs"] == 0 and len(r["source"]) == 64
registry = []
for m in methods:
    name = m["method"]
    if m["tier"] == "CORE":
        continue
    rows = [r for r in records if r["method"] == name]
    status = (
        "TRAINING_REPLAY"
        if rows
        else ("CONTROL_ENVIRONMENT_ONLY" if name == "DDPG" else "OPEN")
    )
    registry.append(
        dict(
            method=name,
            original=m["tier"],
            status=status,
            profiles=[r["profile"] for r in rows],
            remaining=m["check"],
            admission=m["admission"],
        )
    )
assert len(registry) == 43
d = dict(
    scope="ENGINE_CONTROLS_ONLY",
    operator_report_sha256=sha(Path(sys.argv[1])),
    full_inputs=35,
    versions={
        n: version(n)
        for n in "torch recbole numpy scipy pandas scikit-learn colorlog colorama tqdm pyyaml tensorboard thop tabulate plotly texttable psutil setuptools".split()
    },
    registry=registry,
    records=records,
)
(dst / "engine_controls.json").write_text(
    json.dumps(d, ensure_ascii=False, indent=2) + "\n"
)
p = dst / "stage.json"
s = read(p)
for n in [
    "MAG_REAL/scripts/executor_core.py",
    "MAG_REAL/scripts/library_engine.py",
    "MAG_REAL/scripts/library_catalog.py",
    "MAG_REAL/scripts/online_ddpg.py",
    "MAG_REAL/science/engine_controls.json",
]:
    s["pins"][n] = sha(Path(n))
p.write_text(json.dumps(s, ensure_ascii=False, indent=2) + "\n")
print("REGISTRY 43 TRAINING_REPLAY 15 RECORDS 16 DDPG CONTROL ONLY ADMISSION UNCHANGED")
