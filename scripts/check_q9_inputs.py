from pathlib import Path
import sys, json, hashlib


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def verify(p):
    d = read(p)
    src = read("MAG_REAL/scripts/full_sources.json")
    keys = {
        (c["task"], c["dataset"], c["method"])
        for c in read("checked/scope.json")["cells"]
        if c["dataset"] in src
    }
    if not (
        d["state"] == "DONE"
        and d["purpose"] == "FULL_INPUTS_ONLY"
        and len(keys) == len(d["cells"]) == 35
        and {tuple(c["key"]) for c in d["cells"] if c["inputs_ok"] is True} == keys
        and d["files"].keys() == src.keys()
    ):
        raise ValueError("SCOPE")
    for k, v in src.items():
        f = d["files"][k]
        counts = v.get(
            "counts",
            {
                "log_standard_4_08_to_4_21_pure.csv": 1141112,
                "log_standard_4_22_to_5_08_pure.csv": 295497,
                "log_random_4_22_to_5_08_pure.csv": 1186059,
            },
        )
        if (f["status"], f["sha256"], f["size"], f["counts"]) != (
            "OK",
            v["sha"],
            v["size"],
            counts,
        ):
            raise ValueError(k)
    print(
        "REPORT_ONLY",
        d["id"],
        hashlib.sha256(Path(p).read_bytes()).hexdigest(),
        "35/35",
        sum(v["size"] for v in src.values()),
    )


if __name__ == "__main__":
    verify(sys.argv[1])
