"""Generate review evidence without changing eligibility or input data."""

import json, csv, io, collections, hashlib, sys, zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "MAG_REAL/science"
read = lambda p: json.loads(p.read_bytes())
scope = read(root / "checked/scope.json")
tiers = read(root / "checked/tiers.json")
old = read(root / "project/research/MAG_SCOPE_V2_AUDIT_TABLES.json")
notes = dict(
    r.split("|", 1)
    for r in (folder / "review.txt").read_text(encoding="utf8").splitlines()
)
eq = read(folder / "equations.json")
runs = read(folder / "diagnostics.json")
delta = read(folder / "cross.json")


def require(test):
    if not test:
        raise RuntimeError("invalid review evidence")


def key(c):
    return c["task"], c.get("dataset", c.get("profile")), c["method"]


require(len(runs) == 538 and set(map(key, runs)) == set(map(key, scope["cells"])))
require(
    set(tiers) == set(notes) == set(c["method"] for c in runs) and len(notes) == 122
)
require(
    {x["num"] for x in delta}
    == {x["num"] for x in runs if x["same_input"] and not x["same_windows_output"]}
)


def loc(m):
    out = []
    for base, files in [
        ("checked/scripts", "core neural special sequence"),
        ("MAG_REAL/scripts", "exposure"),
    ]:
        for file in files.split():
            if file == "exposure" and m not in (
                "FFM",
                "LambdaMART",
                "NRMS",
                "LSTUR",
                "NAML",
            ):
                continue
            for i, line in enumerate(
                (root / base / (file + ".py")).read_text(encoding="utf8").splitlines(),
                1,
            ):
                if (
                    repr(m) in line
                    or json.dumps(m, ensure_ascii=False) in line
                    or (file == "exposure" and m == "FFM" and "def ffm(" in line)
                ):
                    out.append(f"{base}/{file}.py#L{i}")
                    break
    require(out)
    return " ".join(out)


refs = {r["code"]: r["url"] for r in scope["sources"]}
papers = dict(
    EASE="1905.03375",
    LightGCN="2002.02126",
    P5="2203.13366",
    TIGER="2305.05065",
    DDPG="1509.02971",
)
papers.update({"BPR-MF": "1205.2618", "DCN-V2": "2008.13535"})
rows = []
for m, tier in tiers.items():
    cases = [r for r in runs if r["method"] == m]
    source = old["methods"][m]
    gr = scope["groups"][source["group"]]
    resources = [refs[k] for k in gr["sources"] if k in refs]
    if source["source"] in old["references"]:
        resources.insert(0, old["references"][source["source"]])
    if m in papers:
        resources.insert(0, "https://arxiv.org/abs/" + papers[m])
    rows.append(
        dict(
            method=m,
            tier=tier,
            group=source["group"],
            family=gr["label"],
            tasks=" ".join(sorted(set(x["task"] for x in cases))),
            cells=len(cases),
            repeat=sum(x["repeat"] for x in cases),
            metric_cells=sum(bool(x["metrics"]) for x in cases),
            same_input=sum(x["same_input"] for x in cases),
            different_output=sum(
                x["same_input"] and not x["same_windows_output"] for x in cases
            ),
            changed_labels=sum(x.get("label_sensitive", False) for x in cases),
            formula_error=eq.get(m),
            check=notes[m],
            code=loc(m),
            references=" ".join(dict.fromkeys(resources)),
            admission="PENDING",
        )
    )


def table(name, records):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    (folder / name).write_bytes(f.getvalue().encode("utf-8-sig"))


table("methods.csv", rows)
table(
    "cells.csv",
    [
        dict(
            task=c["task"],
            dataset=c["dataset"],
            method=c["method"],
            role=c["role"],
            metrics=scope["blocks"][c["task"]]["metrics"],
            condition=scope["blocks"][c["task"]]["conditions"],
            admission="PENDING",
        )
        for c in scope["cells"]
    ],
)
table(
    "tasks.csv",
    [
        dict(
            task=k,
            task_name=v["label"],
            profiles=" ".join(v["datasets"]),
            metrics=v["metrics"],
            controls=" ".join(v["controls"]),
            condition=v["conditions"],
            audit=old["tasks"][k]["reason"],
        )
        for k, v in scope["blocks"].items()
    ],
)
(folder / "methods.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
)
print(
    "METHODS",
    len(rows),
    "GROUPS",
    len({x["group"] for x in rows}),
    "FORMULAS",
    len(eq),
    "CELLS",
    len(runs),
    "TASKS",
    len(scope["blocks"]),
)
print(
    "METRIC_DELTAS",
    collections.Counter(
        "NONE"
        if not x["metric_difference"]
        else "GT_1e-6"
        if max(x["metric_difference"].values()) > 1e-6
        else "LE_1e-6"
        for x in delta
    ),
)
print(
    "LARGEST",
    sorted(
        [
            (max(x["metric_difference"].values()), x["method"], x["profile"])
            for x in delta
            if x["metric_difference"]
        ],
        reverse=True,
    )[:5],
)
