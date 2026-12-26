"""Cross-check Q6 Windows metadata against the frozen scope and earlier technical report."""

import json, sys, hashlib, zipfile, collections
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from fetch_data import alternate


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


path, archive, out = map(Path, sys.argv[1:])
report = load(path)
reg = load("checked/inputs.json")
names = load("MAG_REAL/scripts/names.json")
sources = load("MAG_REAL/scripts/sources52.json")
plan = load("checked/scope.json")["cells"]
keys = {(r["task"], r["dataset"], r["method"]) for r in plan}
require(
    report["state"] == "DONE" and report["purpose"] == "INPUT_INTEGRITY_ONLY", "PURPOSE"
)
require(
    len(keys) == len(report["cells"]) == 538
    and keys == {tuple(r["key"]) for r in report["cells"]},
    "KEYS",
)
require(
    all(r["inputs_ok"] is True and r["blocked"] == [] for r in report["cells"]),
    "BLOCKED",
)
needed = {
    "data/mag_verified_cache/" + n
    for t, p, m in keys
    for n in reg["profiles"].get(p, [])
}
needed.update("data/verified52/" + p + "/" + n for p in names for n in names[p])
require(
    set(report["files"]) == needed and report["total"] == len(needed) == 54, "FILES"
)
require(
    hashlib.sha256(archive.read_bytes()).hexdigest()
    == "cd61ef1bff58291e1e97cc3addb2f73c2f1be3f473291af3bf3eb98aaaf4d2b9",
    "PRIOR",
)
prior = json.loads(zipfile.ZipFile(archive).read("cells.json"))
for file, v in report["files"].items():
    n = file.split("/")[-1]
    require(v["status"] == "OK" and v["stamp"][0] > 0, file)
    if file.startswith("data/mag_verified_cache/"):
        meta = reg["files"][n]
        require(v["expected"] == meta["sha"], file)
        if v["source"] == "REGISTERED":
            require(v["sha256"] == meta["sha"] and v["stamp"][0] == meta["size"], file)
        else:
            alt = alternate(meta)
            require(
                v["source"] == "GZIP_UCSD_SHA256"
                and v["actual"] == n
                and "payload_sha" in alt
                and v["stamp"][0] == alt["size"],
                file,
            )
    else:
        p = file.split("/")[2]
        old = {
            r["manual_sha"][n]
            for r in prior
            if r["profile"] == p
            and n in r.get("manual_sha", {})
            and r["run"] == "556e725912524645"
        }
        require(
            v["source"] == "LOCAL_MANIFEST"
            and v["expected"] == v["sha256"]
            and old == {v["sha256"]},
            file,
        )
        if p in ("CR", "AV"):
            require(v["sha256"] == next(iter(sources[p].values()))["prefix"], file)
        if p == "MP":
            require(v["sha256"] == sources[p]["MP"]["sha"], file)
        if p == "MI":
            require(
                [v["stamp"][0], v["sha256"]] == sources[p]["MI2"]["members"][n], file
            )
issues = {
    "AV": "1024 записи Avazu",
    "CR": "1024 записи Criteo",
    "IC": "Первые 10 000 заказов и связанные строки",
    "MP": "Один фрагмент плейлистов 0–999",
    "KS": "Техническая траектория из 32 решений KuaiSim",
}
flagged = [(t, p, m, issues[p]) for t, p, m in sorted(keys) if p in issues]
counts = collections.Counter(r[1] for r in flagged)
print(
    "SCOPE",
    len(keys),
    "METHODS",
    len({m for t, p, m in keys}),
    "PROFILES",
    len({p for t, p, m in keys}),
    "FILES",
    len(needed),
)
print(
    "SOURCES", dict(collections.Counter(v["source"] for v in report["files"].values()))
)
print("LIMITED", dict(counts), len(flagged), len(set(r[2] for r in flagged)))
print("WINDOWS_REPORT_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
print("PRIOR_LOCAL_MANIFEST_MATCH=16/16 METADATA_ONLY")
import csv

with out.open("x", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Задача", "Профиль", "Метод", "Ограничение входа"])
    w.writerows(flagged)
