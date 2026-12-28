#!/usr/bin/env python3
"""Read-only delta audit of the first completed native pilot part.

No model execution, extraction of raw databases, or mutation of source ZIPs.
Run with scripts/log_task.sh and pass the new and previous archives explicitly.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import sqlite3
import subprocess
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FIX = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
EXPECTED = "afb2cb06a8a92619a0d64c1a617d5dea68e19cea30a7c8b22871afa03dc490cc"
PREVIOUS = "e3ba0de5322137df2abbf7de4e4b8ce01c8f65038157d62bbdd812e2835153f0"
PLAN = "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb"
RUN = "ae2c9d06ced84851a9ff6e7bc8e1645e"
PART = "20261228T044210Z_602bfe1bc2f0"
SUMMARY = "20261228T044209Z_8c2d4ca6_part01.json"
CHECKS = []


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode())


def check(condition, name):
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)


def published(path):
    return subprocess.check_output(["git", "show", FIX + ":" + path], cwd=ROOT)


def records(z):
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(z.read("queue/queue.sqlite"))
        db.execute("pragma query_only=ON")
        check(db.execute("pragma quick_check").fetchall() == [("ok",)], "sqlite_quick_check")
        rows = {name: (payload, stored) for name, payload, stored in
                db.execute("select name,payload,sha256 from receipts")}
        check(all(digest(json.loads(payload)) == stored for payload, stored in rows.values()),
              "all_sqlite_canonical_receipt_hashes")
        return rows, {name: json.loads(payload) for name, (payload, _) in rows.items()}
    finally:
        db.close()


def events(data):
    result = []
    for line in data.decode("utf-8").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            result.append(value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    print("PURPOSE: independent read-only delta audit of the third Windows pilot ZIP")
    print("START_UTC:", started)
    check(sha(args.archive.read_bytes()) == EXPECTED, "new_archive_identity")
    check(sha(args.previous.read_bytes()) == PREVIOUS, "previous_archive_identity")
    with zipfile.ZipFile(args.archive) as z, zipfile.ZipFile(args.previous) as old:
        load = lambda name: json.loads(z.read(name))
        old_rows, old_rec = records(old)
        rows, rec = records(z)
        check(len(old_rows) == 17 and len(rows) == 132, "receipt_counts_17_to_132")
        check(all(rows.get(name) == value for name, value in old_rows.items()), "all_previous_receipt_bytes_preserved")
        frozen = ["plan.json", "sources/ML1.json"] + [name for name in old.namelist() if name.startswith("jobs/")]
        check(all(z.read(name) == old.read(name) for name in frozen), "plan_40_recipes_and_prior_source_receipt_preserved")
        plan = load("plan.json")
        check(digest(plan) == PLAN and digest(rec["plan"]["plan"]) == PLAN, "unchanged_canonical_plan")
        old_complete = {v["job_id"]: v for n, v in old_rec.items()
                        if n.startswith("attempt_finish:") and v.get("status") == "COMPLETE"}
        check(len(old_complete) == 3, "three_previous_complete_results")
        for job, finish in old_complete.items():
            folder = "queue/attempts/" + finish["attempt_id"] + "/"
            check(all(z.read(folder + name) == old.read(folder + name)
                      for name in ("result.json", "worker.log", "receipt.json")), "preserved_complete_bytes:" + job)

        policy_bytes = published("scripts/pilot_queue_compat.json")
        policy = json.loads(policy_bytes)
        key = "queue_io_compat/" + policy["from"] + "/" + policy["to"]
        migration = rec[key]
        check([n for n in rec if n.startswith("queue_io_compat/")] == [key], "one_exact_queue_code_migration")
        check(policy["to"] == sha(published("scripts/pilot_queue.py"))
              and policy["from"] == rec["plan"]["queue_sha256"], "migration_matches_original_and_published_queue")
        check(migration == dict(schema=1, purpose="WINDOWS_PILOT_ATOMIC_IO_FIX",
            from_queue_sha256=policy["from"], to_queue_sha256=policy["to"], plan_sha256=PLAN,
            original_plan_receipt_sha256=digest(rec["plan"]), compatibility_file_sha256=sha(policy_bytes)),
            "append_only_migration_fields_match_publication")
        recovery = rec["attempt_finish:dd16a52ed77443a2812c0e0deab01452"]
        check(recovery["job_id"] == "ML1_10000_EASE" and recovery["status"] == "INTERRUPTED"
              and recovery["reason"] == "RECOVERED_UNFINISHED_ATTEMPT"
              and recovery["elapsed_seconds"] is None and recovery["exit"] is None,
              "old_unfinished_ease_recovered_without_invented_timing")

        summary = load(SUMMARY)
        progress = SUMMARY.replace(".json", ".progress.json")
        check(z.read(progress) == z.read(SUMMARY), "final_progress_and_summary_identical")
        check(digest(rec["part_finish:" + PART]) == digest(summary), "sqlite_final_summary_matches_external_json")
        check(summary["status"] == summary["state"] == "PART_COMPLETE" and summary["exit"] == 0
              and summary["done"] == 37 and summary["total"] == 40 and summary["active"] is None
              and summary["plan_sha256"] == PLAN, "final_part_contract")
        check(Counter(summary["jobs"].values()) == {"COMPLETE": 37, "TIMEOUT": 3}, "job_states_37_complete_3_timeout")
        check(summary["budget_seconds"] == 5400 and summary["grace_seconds"] == 15
              and summary["elapsed_seconds"] < 5400 and summary["remaining_seconds"] > 1000,
              "part_ended_before_overall_budget")
        ui, batch = load("ui_state.json"), load("20261228T044209Z_8c2d4ca6_batch.json")
        check(ui["state"] == "PART_COMPLETE" and ui["done"] == 37 and ui["total"] == 40
              and ui["parts_completed"] == 1 and ui["can_resume"] and not ui["active"] and not ui["error"],
              "controller_ui_contract")
        check(batch["status"] == "PART_COMPLETE" and batch["done"] == 37 and not batch["error"]
              and batch["parts"] == [dict(done=37, exit=0, number=1, status="PART_COMPLETE", summary=SUMMARY)],
              "batch_accepts_durable_part_summary")
        check(digest(ui["batches"][:-1]) == digest(json.loads(old.read("ui_state.json"))["batches"]),
              "previous_controller_batches_preserved")
        controller = z.read("20261228T044209Z_8c2d4ca6_controller.log").decode()
        part_log = z.read("20261228T044209Z_8c2d4ca6_part01.log").decode()
        check("STATUS: PART_COMPLETE EXIT: 0" in controller and "QUEUE_EXIT: 0" in part_log
              and "Traceback" not in part_log and "UnicodeEncodeError" not in part_log
              and "WinError 5" not in part_log, "observed_io_failure_absent_and_normal_finalization")

        jobs = {job["id"]: job for job in plan["jobs"]}
        expected_attempted = set(jobs) - set(old_complete)
        attempts = summary["attempts"]
        check(len(attempts) == 37 and {a["job_id"] for a in attempts} == expected_attempted,
              "exactly_one_attempt_per_remaining_job_no_retraining_of_previous_three")
        registry = json.loads(published("checked/inputs.json"))["files"]
        worker_sha = sha(published("scripts/pilot_workload.py"))
        core_sha = sha(published("MAG_REAL/scripts/ranking_core.py"))
        native_root = PureWindowsPath(rec["plan"]["root"]) / "logs" / "study_pilot" / RUN
        completed_metrics, timeout_metrics, cohorts = [], [], defaultdict(list)
        all_complete = {v["job_id"]: v for n, v in rec.items()
                        if n.startswith("attempt_finish:") and v.get("status") == "COMPLETE"}
        check(len(all_complete) == 37, "sqlite_confirms_37_complete")
        for finish in attempts:
            job = finish["job_id"]
            aid = finish["attempt_id"]
            folder = "queue/attempts/" + aid + "/"
            check(digest(finish) == digest(rec["attempt_finish:" + aid]) == digest(load(folder + "receipt.json")),
                  "new_attempt_receipts_agree:" + job)
            log_bytes = z.read(folder + "worker.log")
            check(sha(log_bytes) == finish["log_sha256"] and finish["part_id"] == PART
                  and PureWindowsPath(finish["log_file"]) == native_root / folder / "worker.log",
                  "new_attempt_log_binding:" + job)
            check(not finish["forced_termination"], "no_forced_termination:" + job)
            ev = events(log_bytes)
            if finish["status"] == "TIMEOUT":
                check(job in {"ML20_100000_EASE", "ML20_500000_EASE", "ML20_1000000_EASE"}
                      and finish["reason"] == "JOB_BUDGET" and finish["exit"] == 130
                      and finish["result_file"] is None and finish["result_sha256"] is None
                      and folder + "result.json" not in z.namelist(), "timeout_without_false_result:" + job)
                fit = [v for v in ev if v.get("phase") == "fit" and v.get("state") == "complete"]
                prep = [v for v in ev if v.get("phase") == "prepare" and v.get("state") == "complete"]
                check(len(fit) == len(prep) == 1 and any(v.get("phase") == "score" for v in ev)
                      and ev[-1].get("code") == "STOP_FILE" and ev[-1].get("status") == "INTERRUPTED"
                      and not ev[-1].get("result_written"), "successful_fit_then_cooperative_score_timeout:" + job)
                check(885 <= finish["elapsed_seconds"] < 900 and jobs[job]["timeout_seconds"] == 900,
                      "observed_900_second_job_cap_with_15_second_grace:" + job)
                timeout_metrics.append(dict(job_id=job, status="TIMEOUT", reason="JOB_BUDGET",
                    queue_seconds=finish["elapsed_seconds"], worker_exit=finish["exit"], fit_seconds=fit[0]["seconds"],
                    peak_workingset_bytes=max(v.get("kernel_peak_rss_bytes", 0) for v in ev),
                    last_score_wall_seconds=max(v.get("wall_seconds", 0) for v in ev if v.get("phase") == "score"),
                    users=prep[0]["users"], items=prep[0]["items"], matrix_sha256=prep[0]["sha256"],
                    completed_request_count="not reported before timeout"))
        for job, finish in all_complete.items():
            folder = "queue/attempts/" + finish["attempt_id"] + "/"
            result_bytes = z.read(folder + "result.json")
            r = json.loads(result_bytes)
            recipe_bytes = z.read("jobs/" + job + ".json")
            recipe = json.loads(recipe_bytes)
            check(sha(result_bytes) == finish["result_sha256"] and finish["exit"] == 0
                  and r["status"] == "COMPLETE" and r["job_id"] == job, "complete_result_hash_and_status:" + job)
            check(r["job_sha256"] == sha(recipe_bytes) and digest(r["recipe"]) == digest(recipe)
                  and r["implementation_sha256"] == worker_sha and r["ranking_core_sha256"] == core_sha,
                  "complete_recipe_and_code_binding:" + job)
            check(r["calibration_only"] and not r["heldout_metrics"] and not r["scientific_admission"]
                  and r["requests"]["executed"] == 1000 and r["requests"]["warmup_executed"] == 16,
                  "complete_request_contract_and_calibration_scope:" + job)
            source = registry[recipe["profile"] + ".zip"]
            check(r["source"]["sha256"] == source["sha"] and r["source"]["bytes"] == source["size"],
                  "registered_source_binding:" + job)
            check(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in r["timings"].values()),
                  "finite_nonnegative_timings:" + job)
            cohorts[(recipe["profile"], recipe["prefix_train_events"])].append(r)
            completed_metrics.append(dict(job_id=job, result_sha256=finish["result_sha256"],
                queue_seconds=finish["elapsed_seconds"], timings=r["timings"],
                peak_workingset_bytes=r["rss"]["kernel_peak_bytes"], counts=r["counts"], matrix=r["matrix"],
                runtime=r["runtime"], preserved_from_previous=job in old_complete))
        for key, group in cohorts.items():
            reference = group[0]
            check(all(r["matrix"] == reference["matrix"] and r["counts"] == reference["counts"]
                      and r["train_prefix_sha256"] == reference["train_prefix_sha256"] for r in group),
                  "identical_training_input_within_cohort:" + str(key))
        for t in timeout_metrics:
            profile, prefix, _ = t["job_id"].split("_", 2)
            reference = cohorts[(profile, int(prefix))][0]
            check(t["matrix_sha256"] == reference["matrix"]["sha256"], "timeout_uses_same_cohort_matrix:" + t["job_id"])

        evidence = dict(schema="MAG_THIRD_PILOT_NATIVE_AUDIT_1", purpose="Sanitized evidence audit, no model recomputation",
            review_started_utc=started, review_finished_utc=datetime.now(timezone.utc).isoformat(),
            status="PASS_OBSERVED_NATIVE_CONTINUATION_AND_NORMAL_FINALIZATION",
            archive=dict(sha256=EXPECTED, bytes=args.archive.stat().st_size, members=len(z.namelist()),
                         crc_and_full_manifest="Root checked separately; not repeated here"),
            previous_archive_sha256=PREVIOUS, plan_sha256=PLAN, published_fix=FIX,
            receipt_counts=dict(previous=len(old_rows), current=len(rows), previous_preserved=len(old_rows)),
            queue_io_compat=migration, checks_passed=len(CHECKS), checks=CHECKS,
            queue_part=dict(status=summary["status"], exit=summary["exit"], done=37, total=40,
                            elapsed_seconds=summary["elapsed_seconds"], budget_seconds=5400,
                            remaining_budget_seconds=summary["remaining_seconds"], requested_parts=1,
                            memory_limit_mib=8192, forced_terminations=0, failed_jobs=0,
                            started_utc=summary["started_utc"], finished_utc=summary["finished_utc"]),
            new_attempts=dict(total=37, completed=34, timeouts=3, old_complete_not_repeated=3),
            complete_results=sorted(completed_metrics, key=lambda x:x["job_id"]),
            timeouts=sorted(timeout_metrics, key=lambda x:x["job_id"]),
            continuation_assessment=dict(ui_allows_three_hours=True, old_job_cap_seconds=900,
                three_hours_alone_fixes_timeouts=False,
                reason="All three remaining jobs hit their own unchanged budget during scoring; the overall part retained 1071 seconds.",
                no_linear_timeout_completion_estimate="Per-request completion counts were not reported before STOP_FILE."),
            scientific_scope="Five checked methods on capped TRAIN prefixes; no held-out comparison or full-122 admission",
            native_acceptance_scope="Observed same-plan resume, code migration, preserved results and graceful finalization passed; not exhaustive Windows fault injection or user acceptance",
            privacy="No raw archives, SQLite, absolute machine paths, process IDs, or source-file identity metadata copied into this evidence")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        target = ROOT / "logs" / ("pilot_third_archive_review_" + stamp + ".json")
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print("CHECKS_PASS:", len(CHECKS))
        print("SQLITE_RECEIPTS:", len(rows), "PREVIOUS_PRESERVED:", len(old_rows))
        print("COMPLETE: 37 TOTAL: 40; NEW_COMPLETE: 34; TIMEOUT: 3; FAILED: 0")
        print("PART_SECONDS:", summary["elapsed_seconds"], "BUDGET_SECONDS: 5400")
        print("QUEUE_MIGRATION:", policy["from"], "->", policy["to"])
        for item in timeout_metrics:
            print("TIMEOUT:", item["job_id"], "FIT_SECONDS:", item["fit_seconds"],
                  "QUEUE_SECONDS:", item["queue_seconds"], "PEAK_WORKINGSET_BYTES:", item["peak_workingset_bytes"])
        print("EVIDENCE:", target.relative_to(ROOT))
        print("FINISH_UTC:", evidence["review_finished_utc"])
        print("STATUS:", evidence["status"], "EXIT: 0")


if __name__ == "__main__":
    main()
