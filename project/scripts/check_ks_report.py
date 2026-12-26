"""Reconcile operator-supplied Q6 checks with the earlier Windows series."""

import json, sys, hashlib, zipfile, struct
from pathlib import Path


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def reconcile(x, files, prior):
    expected = load("checked/inputs.json")["files"]["KS.gz"]
    require(
        x["admission"] is False
        and x["status"] == "COMPONENT_ONLY"
        and x["task"] == "X08"
        and x["profile"] == "KS"
        and x["rows"] == 32,
        "BOUNDARY",
    )
    require(
        files["state"] == "DONE" and files["purpose"] == "INPUT_INTEGRITY_ONLY", "FILES"
    )
    raw = files["files"]["data/mag_verified_cache/KS.gz"]
    require(
        raw["status"] == "OK"
        and x["source"] == raw["sha256"] == expected["sha"]
        and raw["stamp"][0] == expected["size"],
        "SOURCE",
    )
    manual = {}
    for name in ("kuaisim.json", "transitions.csv"):
        f = files["files"]["data/verified52/KS/" + name]
        require(f["status"] == "OK" and f["sha256"] == f["expected"], "MANIFEST")
        manual[name] = f["sha256"]
    pin = sha(
        json.dumps(
            ["KS", x["input"], manual], sort_keys=True, separators=(",", ":")
        ).encode()
    )
    methods = {"UniformPolicy", "MyopicPolicy"}
    require(
        len(x["checks"]) == 2 and {c["method"] for c in x["checks"]} == methods,
        "METHODS",
    )
    for c in x["checks"]:
        (r,) = [
            v
            for v in prior
            if v["task"] == "X08"
            and v["profile"] == "KS"
            and v["method"] == c["method"]
            and v["track"] == "V2"
        ]
        require(
            r["run"] == "556e725912524645"
            and r["status"] == "OK"
            and r["dimensions"] == [32, 64]
            and r["manual_sha"] == manual
            and r["input"] == pin,
            "BINDING",
        )
        require(
            c["check"] == "FORMULA_AND_HIDDEN_REWARD" and c["output"] == r["scores"],
            "SCORES",
        )
        if c["method"] == "UniformPolicy":
            require(c["output"] == sha(struct.pack("<d", 1 / 64) * 2048), "UNIFORM")
    return dict(
        task="X08",
        profile="KS",
        status="COMPONENT_ONLY",
        source=x["source"],
        array_sha=x["input"],
        combined_sha=pin,
        dimensions=[32, 64],
        checks=x["checks"],
        admission=False,
    )


if __name__ == "__main__":
    import copy

    ks, files, old, out = map(Path, sys.argv[1:])
    require(
        sha(old.read_bytes())
        == "cd61ef1bff58291e1e97cc3addb2f73c2f1be3f473291af3bf3eb98aaaf4d2b9",
        "PRIOR",
    )
    x = load(ks)
    f = load(files)
    prior = json.loads(zipfile.ZipFile(old).read("cells.json"))
    result = reconcile(x, f, prior)
    for field in ("input", "source", "rows", "admission", "duplicate", "output"):
        y = copy.deepcopy(x)
        if field == "duplicate":
            y["checks"][1] = y["checks"][0]
        elif field == "output":
            y["checks"][1]["output"] = "0" * 64
        else:
            y[field] = True if field == "admission" else "invalid"
        try:
            reconcile(y, f, prior)
        except ValueError:
            continue
        raise AssertionError(field)
    result.update(
        report_sha=sha(ks.read_bytes()),
        inputs_sha=sha(files.read_bytes()),
        prior_sha=sha(old.read_bytes()),
    )
    with out.open("x", encoding="utf8") as fp:
        json.dump(result, fp, indent=2)
        fp.write("\n")
    print(
        "KS WINDOWS MATCH source, two manual hashes, combined input, both output hashes, 6 negative controls PASS"
    )
