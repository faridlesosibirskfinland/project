from check_q9_inputs import verify, read
import sys, json, hashlib
from collections import Counter
from pathlib import Path

p = Path("MAG_REAL/science")
out = Path("data/controls10")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(f, d):
    f.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require(b):
    if not b:
        raise ValueError("Q10 scope or evidence")


verify(sys.argv[1])
a = read(sys.argv[2])
keys = {
    (c["task"], c["dataset"], c["method"]) for c in read("checked/scope.json")["cells"]
}
require(
    a["state"] == "DONE"
    and a["purpose"] == "INPUT_INTEGRITY_ONLY"
    and len(a["cells"]) == len(keys) == 538
    and keys
    == {
        tuple(c["key"])
        for c in a["cells"]
        if c["inputs_ok"] is True and c["blocked"] == []
    }
)
require(len(a["files"]) == 54)
meta = set()
for k, f in a["files"].items():
    require(f["status"] == "OK" and len(f["expected"]) == 64)
    if "sha256" not in f:
        require(f["source"] == "GZIP_UCSD_SHA256" and f["actual"] == Path(k).name)
        meta.add(f["actual"])
    else:
        require(f["sha256"] == f["expected"])
require(meta == {"AB_meta.gz", "AS_meta.gz", "AT_meta.gz"})
print("538/538 FILES=54 DIRECT=51 GZIP_STATUS_ONLY=3")
records = sum(
    [read(out / (n + ".json")) for n in ("replay", "models", "solvers", "ddpg")], []
)
registry = read(p / "engine_controls.json")["registry"]
required = {r["method"] for r in registry if r["status"] != "TRAINING_REPLAY"}
missing = {"TIGER", "P5", "KBRD", "KGSF"}
require(len(records) == 24 and {r["method"] for r in records} == required - missing)
require(
    Counter(r["scope"] for r in records)
    == dict(
        BATCH_REPLAY=21,
        LIBRARY_SCORE_AND_REPEAT=1,
        INDEPENDENT_BINARY_COVERAGE=1,
        RESPONSE_CONTROL=1,
    )
)
for r in records:
    require((r["profile"], r["method"]) in {(d, m) for t, d, m in keys})
    if r["scope"] == "BATCH_REPLAY":
        require(len(r["sha256"]) == 64 and min(r["shape"]) > 0)
prefix = read(out / "prefix.json")
require(set(prefix) == {"AB", "AS", "AT", "RD"} and min(prefix.values()) > 0)
save(
    p / "q10.json",
    dict(
        scope="COMPONENT_ONLY",
        reports=[digest(f) for f in sys.argv[1:3]],
        records=records,
        prefix_counts=prefix,
        tiger_ab_control=read(out / "semantic.json"),
        open_models=sorted(missing),
    ),
)
stage = read(p / "stage.json")
for f in [p / "q10.json"] + [
    p.parent / "scripts" / n
    for n in (
        "q10_models.py",
        "q10_solvers.py",
        "kuai_control.py",
        "generative_inputs.py",
        "semantic_control.py",
    )
]:
    stage["pins"][f.as_posix()] = digest(f)
save(p / "stage.json", stage)
print("COMPONENT_ONLY", Counter(r["scope"] for r in records), prefix)
