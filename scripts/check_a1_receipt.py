"""In-memory consistency fixtures. No native claims, no student data."""

import io, json, zipfile, sys, subprocess
from types import SimpleNamespace
from verify_a1_receipt import digest, sha, SCIENCE, commit_pin, inspect

sys.path.insert(0, str(SCIENCE.parent / "scripts"))
sys.path.insert(1, str(SCIENCE.parents[1] / "MAG_Handoff/app"))
from thesis import Study

edition = sys.argv[1] if len(sys.argv) > 1 else "A3"
TECH = edition + ".json"
commit = subprocess.check_output(["git", "rev-parse", "origin/main"], cwd=SCIENCE, text=True).strip()
raw = (SCIENCE / TECH).read_bytes()
manifest = json.loads(raw)
protocol = (SCIENCE / (edition + "_protocol.json")).read_bytes()
p = json.loads(protocol)
queue = manifest["queue"]
rid = "a" * 32
env = dict(platform="Windows", fixture=True, code=sha(raw), runtime=digest("fixture"))
native = dict(
    ready=True,
    status="PASS_NATIVE_RELEASE",
    release=sha(raw),
    source=p["source"]["sha256"],
    commit=commit,
    manifest_sha256=commit_pin(commit, TECH),
    run_id="b" * 32,
    release_id=p["release_id"],
    protocol_sha256=sha(protocol),
    environment_sha256=digest(env),
    runtime_signature=env["runtime"],
    isolation=dict(mode="appcontainer-no-capabilities", denied=6, numpy="2.2.6", scipy="1.15.3"),
)
s = dict(
    id="",
    native=native,
    done=0,
    state="RUNNING",
    total=len(queue),
    plan_sha256=digest(queue),
    release_id=p["release_id"],
    protocol_sha256=sha(protocol),
)
events = []
rows = []


def sample(bad_csv=False):
    b = io.BytesIO()
    phases = [row["job"][0] for row in rows]
    s.update(validation_metrics=phases.count("validation"), final_metrics="test" in phases)
    with zipfile.ZipFile(b, "w") as archive:
        Study._tables(
            SimpleNamespace(plan=queue, selected=True, release=None), archive, [] if bad_csv else rows
        )
        archive.writestr(TECH, raw)
        archive.writestr("native_diagnostics.json", json.dumps(dict(native=native, failures=[])))
        archive.writestr((edition + "_protocol.json"), protocol)
        for key, value in (
            ("state", s),
            ("events", events),
            ("results", rows),
            ("environment", env),
            ("queue", queue),
        ):
            archive.writestr(key + ".json", json.dumps(value))
    return inspect(b)


assert sample()["run"] == "NOT_CONFIRMED"
s["id"] = rid
events.append(
    [
        "",
        0,
        "RELEASE",
        json.dumps(
            dict(
                study_id=rid,
                versions=env,
                release_id=p["release_id"],
                protocol_sha256=sha(protocol),
                release_sha256=sha(raw),
                commit=commit,
                native=native,
                native_run_id=native["run_id"],
                native_sha256=digest(native),
            )
        ),
    ]
)
events.append(["", 0, "OPERATION_STARTED", json.dumps(queue[0])])
assert sample()["run"] == "NOT_CONFIRMED"
body = dict(counts=p["pins"]["counts"], inputs=p["pins"]["binding"], source=p["source"]["sha256"])
rows.append(
    dict(
        job=queue[0],
        run=rid,
        release=sha(raw),
        body=body,
        sha=digest(body),
        operation=digest([sha(raw), queue[0], None, None, p["pins"]["binding"]]),
    )
)
s["done"] = 1
events.append(["", 0, "COMMITTED", digest(rows[0])])
assert sample()["run"] == "STARTED" and sample()["result_type"] == "NO_METRICS"
body["counts"] = []
try:
    sample()
except ValueError as exc:
    assert str(exc) == "COMMIT_ORDER"
else:
    raise AssertionError
print(
    "PASS in-memory fixture only, no Windows receipt. BOOT and start event alone insufficient. Committed split distinguished from quality, tamper rejected."
)
body["counts"] = p["pins"]["counts"]
selected = {m: v["candidate_order"][0] for m, v in p["methods"].items()}
metrics = {"nDCG@10": 0.25, "Recall@10": 0.2}
for pos, job in enumerate(queue[1:], 1):
    phase = job[0]
    if phase in ("validation", "predict"):
        method = job[3]
        config = job[4] if phase == "validation" else selected[method]
        data = dict(
            method=method,
            config=config,
            seed=job[-1],
            params=p["methods"][method]["effective"][config],
            artifact_sha256=digest(["test-only", job]),
            worker=dict(
                native["isolation"],
                peak_bytes=100,
                denied=4 + sum(r["job"][0] in ("validation", "predict") for r in rows),
            ),
        )
        if phase == "validation":
            data.update(
                metrics=metrics,
                coverage=dict(p["coverage"]["validation"], query_sha256=digest("validation")),
            )
    elif phase == "freeze":
        data = dict(selected=selected, protocol=sha(protocol), validation_sha256=digest(rows))
    elif phase == "test":
        data = dict(
            result_type="INDEPENDENT_FINAL",
            coverage=dict(p["coverage"]["test"], query_sha256=digest("test")),
            repeats=[
                dict(method=j[3], config=selected[j[3]], seed=j[-1], metrics=metrics)
                for j in queue
                if j[0] == "predict"
            ],
            means={m: metrics for m in selected},
            comparisons={
                m: dict(n=p["coverage"]["test"]["eligible_users"], difference=0, interval=[0, 0])
                for m in p["analysis"]["contrasts"]
            },
        )
    elif phase == "report":
        data = dict(
            rows[-1]["body"],
            limitations=p["limitations"],
            citation=p["citation"],
            protocol_sha256=sha(protocol),
        )
    rows.append(
        dict(
            job=job,
            run=rid,
            release=sha(raw),
            body=data,
            sha=digest(data),
            operation=digest([sha(raw), job, data.get("config"), data.get("params"), p["pins"]["binding"]]),
        )
    )
    events.extend([["", pos, "OPERATION_STARTED", json.dumps(job)], ["", pos, "COMMITTED", digest(rows[-1])]])
    s["done"] += 1
    if phase == "freeze":
        assert sample()["result_type"] == "VALIDATION_ONLY"
        try:
            sample(bad_csv=True)
        except ValueError as exc:
            assert str(exc) == "PHASES"
        else:
            raise AssertionError
    if pos == 1:
        try:
            sample(bad_csv=True)
        except ValueError as exc:
            assert str(exc) == "METRICS_CSV"
        else:
            raise AssertionError
s["state"] = "DONE"
events.append(["", len(queue), "DONE", ""])
assert sample()["result_type"] == "INDEPENDENT_FINAL" and sample()["owner_accepted"] is False
print(
    "PASS synthetic ledger only: validation, first-candidate tie, freeze, all seeds, paired summaries, report"
)
