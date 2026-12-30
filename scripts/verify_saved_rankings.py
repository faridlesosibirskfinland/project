"""Optional Windows audit of existing private A1/A2 files. No trainer, download or series writes."""

from collections import defaultdict
from contextlib import closing
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "A1": "6c919f7349613a22a5ea36d31204edb55edc7077cfffa01e829725a8942a7841",
    "A2": "3248cfcd6952f1a4e3c9b7c19af936ad8e66145417bffdceb357012f9ca3d7af",
}


def require(ok, code):
    if not ok:
        raise RuntimeError(code)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def content(root, name, expected):
    path = root / name
    require(path.is_file() and path.resolve() == path and path.is_relative_to(root), "MISSING_FILE")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "CHANGED_FILE")
    return data


def population(history, targets):
    seen = defaultdict(set)
    items = set()
    active = set()
    for _, u, i, p in history:
        seen[u].add(i)
        items.add(i)
        if p:
            active.add(u)
    users = sorted(active)
    catalog = sorted(items)
    labels = defaultdict(set)
    for _, u, i, p in targets:
        if p and u in active and i in items and i not in seen[u]:
            labels[u].add(i)
    require(labels and all(type(v) is str for v in users + catalog), "AXES")
    return users, catalog, seen, labels


def measure(pop, ranks):
    users, items, seen, labels = pop
    require(len(ranks) == len(users), "INCOMPLETE")
    gains = [1 / math.log2(k + 2) for k in range(10)]
    units = {}
    recalls = []
    for user, row in zip(users, ranks, strict=True):
        require(
            len(row) == len(set(row)) == min(10, len(items) - len(seen[user]))
            and all(type(i) is int and 0 <= i < len(items) and items[i] not in seen[user] for i in row),
            "INVALID_RANKS",
        )
        if user in labels:
            truth = labels[user]
            hits = [gain for i, gain in zip(row, gains) if items[i] in truth]
            units[user] = math.fsum(hits) / math.fsum(gains[: len(truth)])
            recalls.append(len(hits) / len(truth))
    return {
        "nDCG@10": math.fsum(units.values()) / len(units),
        "Recall@10": math.fsum(recalls) / len(recalls),
    }, units


def close(actual, expected):
    require(
        set(actual) == set(expected) and all(abs(v - expected[k]) <= 1e-12 for k, v in actual.items()),
        "METRIC_MISMATCH",
    )


def paired(a, b, spec):
    import numpy as np

    keys = sorted(a[0])
    require(all(set(v) == set(keys) for v in a + b), "UNPAIRED")
    differences = np.array(
        [math.fsum(v[u] for v in a) / len(a) - math.fsum(v[u] for v in b) / len(b) for u in keys]
    )
    rng = np.random.default_rng(spec["seed"])
    samples = []
    remaining = spec["draws"]
    while remaining:
        size = min(128, remaining)
        samples.extend(differences[rng.integers(len(keys), size=(size, len(keys)))].mean(axis=1))
        remaining -= size
    tail = spec["alpha"] / 2
    return dict(
        n=len(keys),
        difference=float(differences.mean()),
        interval=np.percentile(samples, [tail * 100, (1 - tail) * 100], method="linear").tolist(),
    )


def ledger(state, rid, expected):
    db = state / "thesis.sqlite3"
    require(db.is_file() and db.resolve() == db, "MISSING_DB")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        require(conn.execute("SELECT state FROM run WHERE id=?", (rid,)).fetchone() == ("DONE",), "NOT_DONE")
        rows = conn.execute("SELECT pos,payload FROM results WHERE id=? ORDER BY pos", (rid,)).fetchall()
    results = [json.loads(v) for _, v in rows]
    require([i for i, _ in rows] == list(range(len(rows))) and digest(results) == expected, "LEDGER")
    return results


def verify(name):
    from completed_release import summary

    s = summary(name)
    rid = s["verification"]["study_id"]
    state = ROOT / "MAG_Handoff/state/studies" / s["technical_sha256"][:16]
    results = ledger(state, rid, PINS[name])
    p = json.loads(content(ROOT, "MAG_REAL/science/" + name + "_protocol.json", s["protocol_sha256"]))
    pins = p["pins"]

    def events(role):
        ref = pins[role]
        for line in content(ROOT, ref["path"], ref["sha256"]).splitlines():
            yield json.loads(line)

    cut = p["windows"]["validation_cut"]
    pop = population(
        (r for r in events("final_training") if r[0] < cut),
        (r for r in events("final_training") if r[0] >= cut),
    )
    repeats = defaultdict(list)
    validations = defaultdict(list)
    artifacts = 0
    svd = []
    finals = iter(s["report"]["repeats"])
    for pos, row in enumerate(results):
        phase = row["job"][0]
        if phase == "freeze":
            for m, choices in validations.items():
                require(max(choices, key=lambda v: v[1])[0] == s["freeze"]["selected"][m], "SELECTION")
            pop = population(events("final_training"), events("truth"))
        if phase not in ("validation", "predict"):
            continue
        body = row["body"]
        artifact = f"private/{rid}/{pos}.json"
        require(body["artifact"] == artifact, "ARTIFACT_PATH")
        scores, units = measure(pop, json.loads(content(state, artifact, body["artifact_sha256"])))
        artifacts += 1
        method = body["method"]
        if phase == "validation":
            close(scores, body["metrics"])
            validations[method].append((body["config"], scores["nDCG@10"]))
        else:
            exp = next(finals)
            require(all(body[k] == exp[k] for k in ("method", "config", "seed")), "SEED")
            close(scores, exp["metrics"])
            repeats[method].append(units)
            if method == "PureSVD":
                svd.append(body["artifact_sha256"])
    require(next(finals, None) is None and (name != "A2" or len(set(svd)) == 5), "FINAL_COUNT")
    spec = p["analysis"]
    for m in spec["contrasts"]:
        got = paired(repeats[m], repeats[spec["baseline"]], spec)
        expected = s["report"]["comparisons"][m]
        require(
            got["n"] == expected["n"]
            and abs(got["difference"] - expected["difference"]) <= 1e-12
            and max(abs(a - b) for a, b in zip(got["interval"], expected["interval"], strict=True)) <= 1e-12,
            "BOOTSTRAP",
        )
    return dict(
        status="PASS_LOCAL_RECHECK",
        release=s["release_id"],
        archive=s["archive_sha256"],
        artifacts=artifacts,
        bootstrap_draws=spec["draws"],
        contrasts=len(spec["contrasts"]),
        owners_decision=False,
    )


def main():
    if sys.platform != "win32":
        raise SystemExit("Windows only")
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "MAG_REAL/scripts")]
    if sys.argv[1:] != ["--local"]:
        from check_q10_windows import installed_python

        py, _ = installed_python(ROOT)
        return subprocess.call([str(py), "-I", "-B", "-X", "utf8", __file__, "--local"], cwd=ROOT)
    now = lambda: datetime.now().astimezone()
    folder = ROOT / "logs"
    folder.mkdir(exist_ok=True)
    file = folder / f"saved_rankings_{now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex}.log"
    rc = 0
    with file.open("x", encoding="utf-8") as out:

        def log(message):
            print(message, flush=True)
            print(message, file=out, flush=True)

        log(
            f"PURPOSE=local_read_only_recheck START={now().isoformat()} COMMAND=verify_saved_rankings.py --local"
        )
        for edition in PINS:
            try:
                log(json.dumps(verify(edition)))
            except Exception as exc:
                rc = 1
                code = (
                    str(exc) if type(exc) is RuntimeError and str(exc).isidentifier() else type(exc).__name__
                )
                log(edition + " ERROR=" + code)
        log(f"END={now().isoformat()} STATUS={'PASS' if not rc else 'FAILED'} EXIT={rc}")
    print("SEND_LOG", file.name)
    return rc


if __name__ == "__main__":
    sys.exit(main())
