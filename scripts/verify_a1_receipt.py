"""Read-only A1/A2/A3 receipt consistency check. No extraction, label access or automatic acceptance."""

from pathlib import Path
import csv, hashlib, io, json, math, re, subprocess, sys, zipfile
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
A1 = "40bb0c8a1c917364d8df49e6cbfce2c8da4a0c96"
TECH = "A1_win203.json"
SCIENCE = ROOT / "MAG_REAL/science"


def check(ok, code):
    if not ok:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    )


@lru_cache(maxsize=32)
def commit_pin(commit, filename="A1.json"):
    check(re.fullmatch("[0-9a-f]{40}", commit), "COMMIT_FORMAT")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL)

    git("merge-base", "--is-ancestor", A1, commit)
    git("merge-base", "--is-ancestor", commit, "origin/main")
    check(
        git("show", commit + ":MAG_REAL/science/" + filename) == (SCIENCE / filename).read_bytes()
        and sha((SCIENCE / filename).read_bytes()).encode()
        in git("show", commit + ":MAG_REAL/scripts/full_study_approval.py"),
        "COMMIT_RELEASE",
    )
    return sha(git("show", commit + ":SHA256SUMS"))


def quality(row):
    check(
        set(row) == {"nDCG@10", "Recall@10"}
        and all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 for v in row.values()),
        "QUALITY",
    )


def coverage(row, expected):
    if "eligible_targets" in expected:
        check(
            all(row[k] == v for k, v in expected.items())
            and re.fullmatch("[a-f0-9]{64}", row["query_sha256"]),
            "COVERAGE",
        )
        return
    check(
        row["eligible_users"] == expected["eligible"]
        and row["eligible_targets"] == expected["pairs"]
        and row["catalog"] == 3706
        and row["train_users"] == 6038,
        "COVERAGE",
    )


def inspect(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        check(
            len(names) == len(set(names)) <= 100
            and sum(f.file_size for f in archive.infolist()) <= 16 * 2**20,
            "ZIP_LIMITS",
        )
        check(all(Path(name).name == name and "\\" not in name for name in names), "ZIP_PATH")

        check(archive.testzip() is None, "CRC")

        def read(name):
            return json.loads(archive.read(name))

        if "failure.json" in names:
            return dict(status="BOOT_FAILED", run="NOT_CONFIRMED")
        if "export_error.json" in names:
            return dict(status="EXPORT_FAILED", run="NOT_CONFIRMED")
        active = [f for f in ("A3.json", "A3B.json", "A3C.json") if f in names]
        if active:
            check(
                len(active) == 1
                and {n for n in names if n.startswith(("A1", "A2", "A3"))}
                == {active[0], active[0].replace(".json", "_protocol.json")},
                "MIXED_RELEASES",
            )
        filename = (
            active[0] if active else "A2.json" if "A2.json" in names else TECH if TECH in names else "A1.json"
        )
        if filename == "A2.json":
            check(not any(n.startswith("A1") for n in names), "MIXED_RELEASES")
        raw = (SCIENCE / filename).read_bytes()
        manifest = json.loads(raw)
        signature = sha(raw)
        protocol = manifest["protocol"]["sha256"]
        protocol_file = Path(manifest["protocol"]["path"]).name
        check(
            archive.read(filename) == raw and sha(archive.read(protocol_file)) == protocol,
            "RELEASE_CHANGED",
        )
        p = read(protocol_file)
        s = read("state.json")
        rid = s["id"]
        native = s["native"]
        if filename != "A1.json":
            check(read("native_diagnostics.json")["native"] == native, "NATIVE_DIAGNOSTICS")
        if not rid:
            if not native["ready"]:
                check(
                    s["done"] == 0
                    and s["state"] == "BLOCKED"
                    and not s["admission"]["gate"]["launch_allowed"],
                    "BLOCKED_STATE",
                )
                return dict(
                    status="BLOCKED",
                    run="NOT_CONFIRMED",
                    winerror=native.get("winerror"),
                    operation=native.get("failure", {}).get("operation"),
                    commit=native.get("commit"),
                )
            return dict(status="NO_STUDY_ID", run="NOT_CONFIRMED")
        env = read("environment.json")

        def technical(item):
            check(
                re.fullmatch("[0-9a-f]{32}", item["run_id"])
                and item["ready"] is True
                and item["status"] == "PASS_NATIVE_RELEASE"
                and item["release"] == signature
                and item["release_id"] == p["release_id"]
                and item["protocol_sha256"] == protocol
                and item["environment_sha256"] == digest(env)
                and item["runtime_signature"] == env["runtime"]
                and item["source"] == p["source"]["sha256"]
                and item["isolation"]["denied"] == 6
                and item["isolation"]["mode"] == "appcontainer-no-capabilities"
                and item["manifest_sha256"] == commit_pin(item["commit"], filename),
                "TECHNICAL_BINDING",
            )

        if filename != "A1.json":
            technical(native)
        check(
            re.fullmatch("[0-9a-f]{32}", rid)
            and s["release_id"] == p["release_id"]
            and s["protocol_sha256"] == protocol
            and native["ready"] is True
            and native["status"] == "PASS_NATIVE_RELEASE"
            and native["release"] == signature
            and native["source"] == p["source"]["sha256"]
            and native["isolation"]["mode"] == "appcontainer-no-capabilities"
            and native["isolation"]["denied"] >= 6
            and native["isolation"]["numpy"] == "2.2.6"
            and native["isolation"]["scipy"] == "1.15.3"
            and env["platform"] == "Windows"
            and env["code"] == signature
            and env["runtime"] == native["runtime_signature"]
            and re.fullmatch("[a-f0-9]{64}", env["runtime"])
            and native["manifest_sha256"] == commit_pin(native["commit"], filename),
            "NATIVE_BINDING",
        )
        queue = read("queue.json")
        check(
            queue == manifest["queue"]
            and s["plan_sha256"] == digest(queue)
            and "verification_error.json" not in names,
            "PLAN_OR_VERIFICATION",
        )
        events = read("events.json")
        results = read("results.json")
        check(s["done"] == len(results) <= len(queue) == s["total"], "PROGRESS")
        phases = [job[0] for job in queue[: len(results)]]
        check(
            s["validation_metrics"] == phases.count("validation")
            and s["final_metrics"] is ("test" in phases)
            and s["state"] != "BLOCKED"
            and (s["state"] != "DONE" or (len(results) == len(queue) and events[-1][2] == "DONE"))
            and all((name + ".json" in names) == (name in phases) for name in ("freeze", "report")),
            "PHASES",
        )
        index = 0
        started = False
        bound = False
        for _, pos, kind, value in events:
            if kind == "RELEASE":
                event = json.loads(value)
                check(
                    event["study_id"] == rid
                    and event["release_id"] == p["release_id"]
                    and event["protocol_sha256"] == protocol
                    and event["release_sha256"] == signature
                    and event["versions"] == env,
                    "RELEASE_EVENT",
                )
                commit_pin(event["commit"], filename)
                if filename != "A1.json":
                    check(
                        event["native_run_id"] == event["native"]["run_id"]
                        and event["native_sha256"] == digest(event["native"])
                        and event["commit"] == event["native"]["commit"],
                        "EVENT_NATIVE",
                    )
                    technical(event["native"])
                bound = True
            elif kind == "OPERATION_STARTED":
                check(bound and index == pos < len(queue) and json.loads(value) == queue[pos], "START_ORDER")
                started = True
            elif kind == "COMMITTED":
                check(
                    started and index == pos < len(results) and digest(results[pos]) == value, "COMMIT_ORDER"
                )
                index += 1
                started = False
        check(bound and index == len(results), "LEDGER")
        check(len({row["operation"] for row in results}) == len(results), "DUPLICATE_OPERATION")
        trials = {}
        selected = {}
        stage = "NO_METRICS"
        table = [["task", "profile", "method", "config", "seed", "metric", "value"]]
        analyses = []

        def append_scores(prefix, row):
            for name, score in row["metrics"].items():
                table.append(
                    [
                        *p["block"],
                        row["method"],
                        row["config"],
                        str(row["seed"]),
                        prefix + "/" + name,
                        str(score),
                    ]
                )

        for i, value in enumerate(results):
            job = queue[i]
            b = value["body"]
            check(
                value["job"] == job
                and value["sha"] == digest(b)
                and value["run"] == rid
                and value["release"] == signature
                and value["operation"]
                == digest([signature, job, b.get("config"), b.get("params"), p["pins"]["binding"]]),
                "RESULT_BINDING",
            )
            if job[0] == "split":
                check(
                    b
                    == dict(
                        counts=p["pins"]["counts"], inputs=p["pins"]["binding"], source=p["source"]["sha256"]
                    ),
                    "SOURCE",
                )
            if job[0] in ("validation", "predict"):
                method = job[3]
                config = job[4] if job[0] == "validation" else selected[method]
                check(
                    b["method"] == method
                    and b["config"] == config
                    and b["seed"] == job[-1]
                    and b["params"] == p["methods"][method]["effective"][config]
                    and b["worker"]["mode"] == "appcontainer-no-capabilities"
                    and b["worker"]["denied"]
                    == 4 + phases[:i].count("validation") + phases[:i].count("predict")
                    and all(b["worker"][k] == native["isolation"][k] for k in ("numpy", "scipy"))
                    and 0 < b["worker"]["peak_bytes"] <= 8 * 2**30
                    and re.fullmatch("[a-f0-9]{64}", b["artifact_sha256"]),
                    "FIT_CONTRACT",
                )
                if job[0] == "validation":
                    coverage(b["coverage"], p.get("coverage", p["source"])["validation"])
                    quality(b["metrics"])
                    append_scores("validation", b)
                    if active or filename == "A2.json":
                        check(
                            all(q["coverage"] == b["coverage"] for group in trials.values() for q in group),
                            "QUERY_DRIFT",
                        )
                    trials.setdefault(method, []).append(b)
                    stage = "VALIDATION_ONLY"
            if job[0] == "freeze":
                selected = {
                    m: max(rows, key=lambda t: t["metrics"]["nDCG@10"])["config"]
                    for m, rows in trials.items()
                }
                check(
                    b
                    == read("freeze.json")
                    == dict(selected=selected, protocol=protocol, validation_sha256=digest(results[:i])),
                    "FREEZE",
                )
            if job[0] == "test":
                check(b["result_type"] == "INDEPENDENT_FINAL", "TEST_TYPE")
                analyses.append(dict(key=job[1:], analysis=b))
                coverage(b["coverage"], p.get("coverage", p["source"])["test"])
                expected = [(j[3], selected[j[3]], j[-1]) for j in queue if j[0] == "predict"]
                check(
                    [(r["method"], r["config"], r["seed"]) for r in b["repeats"]] == expected, "FINAL_SEEDS"
                )
                for row in b["repeats"]:
                    quality(row["metrics"])
                    append_scores("final", row)
                for m in p["methods"]:
                    quality(b["means"][m])
                    for k, v in b["means"][m].items():
                        values = [r["metrics"][k] for r in b["repeats"] if r["method"] == m]
                        check(abs(sum(values) / len(values) - v) < 1e-12, "SEED_MEAN")
                check(
                    set(b["comparisons"]) == set(p["analysis"]["contrasts"])
                    and set(b["means"]) == set(p["methods"]),
                    "REGISTERED_COMPARISONS",
                )
                for m in p["analysis"]["contrasts"]:
                    a = b["comparisons"][m]
                    lo, hi = a["interval"]
                    diff = b["means"][m]["nDCG@10"] - b["means"]["MostPopular"]["nDCG@10"]
                    check(
                        a["n"] == p["source"]["test"]["eligible"]
                        and -1 <= lo <= hi <= 1
                        and abs(diff - a["difference"]) < 1e-12,
                        "PAIRED_RESULT",
                    )
                stage = "INDEPENDENT_FINAL"
            if job[0] == "report":
                check(
                    read("report.json")
                    == b
                    == dict(
                        results[i - 1]["body"],
                        limitations=p["limitations"],
                        citation=p["citation"],
                        protocol_sha256=protocol,
                    ),
                    "REPORT",
                )
        actual = list(csv.reader(io.StringIO(archive.read("metrics.csv").decode("utf-8-sig"))))
        check(actual and actual[0] == table[0] and sorted(actual[1:]) == sorted(table[1:]), "METRICS_CSV")
        check(read("analysis.json") == analyses, "ANALYSIS")
        return dict(
            study_id=rid,
            state=s["state"],
            commit=native["commit"],
            committed=index,
            run="STARTED" if index else "NOT_CONFIRMED",
            result_type=stage,
            status="CONSISTENT_REQUIRES_OWNER_REVIEW",
            owner_accepted=False,
        )


if __name__ == "__main__":
    try:
        print(json.dumps(inspect(Path(sys.argv[1]))))
    except Exception as error:
        print("RECEIPT_REJECTED", type(error).__name__)
        raise SystemExit(1)
