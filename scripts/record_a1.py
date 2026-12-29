"""One-way import of the exact completed A1 receipt. No model or raw data access."""

from pathlib import Path
import json, statistics, zipfile, csv, io
from datetime import datetime
from verify_a1_receipt import inspect, check, sha, ROOT, SCIENCE

EXPECTED = "901cd8d8d8f3a198c863ffb4857a7eff192faf663c4e2a92f8fdfbbbcd5ad08f"


def immutable(path, content):
    if not path.exists():
        with path.open("xb") as out:
            out.write(content)
    check(path.read_bytes() == content, "IMMUTABLE")


def main():
    local = ROOT / "logs/private" / (EXPECTED + ".zip")
    local.parent.mkdir(exist_ok=True, mode=0o700)
    original = Path.home() / "Downloads/MAG_VKR_AUDIT (1).zip"
    raw = (local if local.exists() else original).read_bytes()
    check(sha(raw) == EXPECTED, "A1_RECEIPT_SHA")
    immutable(local, raw)
    receipt = inspect(io.BytesIO(raw))
    check(
        receipt["study_id"] == "b1aea65fbbf245b99ac62522546333ba"
        and receipt["state"] == "DONE"
        and receipt["committed"] == 19
        and receipt["result_type"] == "INDEPENDENT_FINAL",
        "A1_INCOMPLETE",
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as z:

        def get(name):
            return json.loads(z.read(name + ".json"))

        check(z.testzip() is None and not get("native_diagnostics")["failures"], "A1_ARCHIVE")
        rows = get("results")
        data = get("report")
        events = get("events")
        state = get("state")
        native = state["native"]
        check(
            len(set(r["operation"] for r in rows)) == 19
            and state["validation_metrics"] == 7
            and state["final_metrics"],
            "A1_PROGRESS",
        )
        metrics = list(csv.reader(io.StringIO(z.read("metrics.csv").decode("utf-8-sig"))))
        check(len(metrics) == 31 and all(len(r) == 7 for r in metrics), "A1_METRICS")
        sd = statistics.stdev(r["metrics"]["nDCG@10"] for r in data["repeats"] if r["method"] == "iALS")
        start, end = events[0][0], events[-1][0]
        report = dict(
            status="A1_EXECUTION_COMPLETE",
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
            cells=get("A1_win203")["cells"],
            counts=rows[0]["body"]["counts"],
            validation_coverage=rows[1]["body"]["coverage"],
            validation_operations=7,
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
            limits="Archive consistency only. Private predictions and truth absent. No unit-level or bootstrap recomputation. Intervals neither establish superiority nor equivalence. Later ML1 additions exploratory.",
        )
        immutable(
            SCIENCE / "A1_completed.json", (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode()
        )
        print(report["status"], report["verification"], report["timing"])
        print(
            "SHA256",
            EXPECTED,
            "CRC",
            report["crc_entries"],
            "7 validation, 8 predictions, 30 scores, 19 unique commits, iALS SD",
            sd,
        )
        print(data["means"], data["comparisons"])


if __name__ == "__main__":
    main()
