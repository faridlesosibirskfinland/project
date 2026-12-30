"""One-way import of the exact completed A2 receipt. No model or raw data access."""

from pathlib import Path
import json, statistics, zipfile, csv, io
from datetime import datetime
from verify_a1_receipt import inspect, check, sha, ROOT, SCIENCE

EXPECTED = "3463e166b83ff5febb7e54f74e1196be26118bb49afb4d39f84c6cd646f1899a"


from record_a1 import immutable


def main():
    local = ROOT / "logs/private" / (EXPECTED + ".zip")
    local.parent.mkdir(exist_ok=True, mode=0o700)
    original = Path.home() / "Downloads/MAG_A2_AUDIT.zip"
    raw = (local if local.exists() else original).read_bytes()
    check(sha(raw) == EXPECTED, "A2_RECEIPT_SHA")
    immutable(local, raw)
    receipt = inspect(io.BytesIO(raw))
    check(
        receipt["study_id"] == "ec9b3a8f777d407fac77c3272cfe87f0"
        and receipt["state"] == "DONE"
        and receipt["committed"] == 29
        and receipt["result_type"] == "INDEPENDENT_FINAL",
        "A2_INCOMPLETE",
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as z:

        def get(name):
            return json.loads(z.read(name + ".json"))

        check(z.testzip() is None and not get("native_diagnostics")["failures"], "A2_ARCHIVE")
        rows = get("results")
        data = get("report")
        events = get("events")
        state = get("state")
        native = state["native"]
        check(
            len(set(r["operation"] for r in rows)) == 29
            and state["validation_metrics"] == 11
            and state["final_metrics"],
            "A2_PROGRESS",
        )
        metrics = list(csv.reader(io.StringIO(z.read("metrics.csv").decode("utf-8-sig"))))
        check(len(metrics) == 51 and all(len(r) == 7 for r in metrics), "A2_METRICS")
        sd = statistics.stdev(r["metrics"]["nDCG@10"] for r in data["repeats"] if r["method"] == "iALS")
        start, end = events[0][0], events[-1][0]
        svd = [r["body"] for r in rows if r["job"][0] == "predict" and r["job"][3] == "PureSVD"]
        hashes = [v["artifact_sha256"] for v in svd]
        check(
            [v["seed"] for v in svd] == [17, 29, 43, 61, 89]
            and len(set(hashes)) == 5
            and len({v["artifact"] for v in svd}) == 5,
            "SVD_SEEDS",
        )
        check(
            get("A2")["source_commit"] == "d6aea8e279703f3f06bfd0223884a6d880fe356e"
            and len(z.namelist()) == 55
            and receipt["commit"] == "5b2bb6ce6e825d147c2524e476c61211810a005a",
            "A2_ORIGIN",
        )
        print("PureSVD five distinct artifact hashes, verify locally on Windows", hashes)
        report = dict(
            prediction_hashes=[
                dict(method=r["body"]["method"], seed=r["body"]["seed"], sha256=r["body"]["artifact_sha256"])
                for r in rows
                if r["job"][0] == "predict"
            ],
            native_receipt={
                k: native[k]
                for k in (
                    "commit",
                    "manifest_sha256",
                    "runtime_signature",
                    "environment_sha256",
                    "source",
                    "run_id",
                )
            },
            source_commit=get("A2")["source_commit"],
            status="A2_EXECUTION_COMPLETE",
            audit_verified=True,
            owner_acceptance="PENDING_OWNER_REVIEW",
            archive_sha256=EXPECTED,
            local_original=local.relative_to(ROOT).as_posix(),
            crc_entries=len(z.namelist()),
            verification=receipt,
            release_id=state["release_id"],
            technical_sha256=native["release"],
            protocol_sha256=state["protocol_sha256"],
            native_status=native["status"],
            isolation=native["isolation"]["mode"],
            cells=get("A2")["cells"],
            counts=rows[0]["body"]["counts"],
            validation_coverage=rows[1]["body"]["coverage"],
            validation_operations=11,
            final_predictions=len(data["repeats"]),
            metrics_csv=metrics,
            freeze=get("freeze"),
            report=data,
            ials_ndcg_sample_sd=sd,
            intervals_include_zero=all(
                a["interval"][0] <= 0 <= a["interval"][1] for a in data["comparisons"].values()
            ),
            timing=dict(
                start=start,
                end=end,
                elapsed_seconds=(datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(),
                sum_operation_seconds=sum(r["seconds"] for r in rows),
                max_worker_peak_bytes=max(
                    r["body"]["worker"]["peak_bytes"] for r in rows if "worker" in r["body"]
                ),
            ),
            limits="Archive consistency only. Private predictions and truth absent. No unit-level or bootstrap recomputation. All three registered OR contrasts vs MostPopular have positive reported bounds. Conditional on masks, seeds and selection. No other comparisons inferred. Later OR additions exploratory.",
        )
        immutable(
            SCIENCE / "A2_completed.json", (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode()
        )
        print(report["status"], report["verification"], report["timing"])
        print(
            "SHA256",
            EXPECTED,
            "CRC",
            report["crc_entries"],
            "11 validation, 14 predictions, 50 scores, 29 unique commits, iALS SD",
            sd,
        )
        print(data["means"], data["comparisons"])


if __name__ == "__main__":
    main()
