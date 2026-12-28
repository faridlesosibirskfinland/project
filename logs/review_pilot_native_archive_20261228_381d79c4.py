#!/usr/bin/env python3
"""Read-only evidence review; never extracts private archive contents to Git."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import sqlite3
import subprocess
from datetime import datetime, timezone
import uuid
import zipfile

BASE = "c0e39699264a595f565df1b95a8f10e7a3872de1"
EXPECTED_ARCHIVE = "4b2371cbc7872b260b432ba4e47c1d7973890ada2f4480bc0a4fa8eddf88fe44"
EXPECTED_PLAN = "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb"
ROOT = Path(__file__).resolve().parents[1]
CHECKS = []


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8"))


def check(condition, name):
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)


def published(path):
    return subprocess.check_output(["git", "show", BASE + ":" + path], cwd=ROOT)


def dt(value):
    return datetime.fromisoformat(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    print("PURPOSE: independent read-only review of native Windows calibration evidence")
    print("START_UTC:", started)
    data = args.archive.read_bytes()
    check(sha(data) == EXPECTED_ARCHIVE, "exact_attached_archive_identity")
    with zipfile.ZipFile(args.archive) as z:
        names = set(z.namelist())
        load = lambda name: json.loads(z.read(name))
        plan = load("plan.json")
        ui = load("ui_state.json")
        progress_name = next(n for n in names if n.endswith("_part01.progress.json"))
        progress = load(progress_name)
        batch_name = next(n for n in names if n.endswith("_batch.json"))
        batch = load(batch_name)
        parent_log = z.read(batch_name.replace("_batch.json", "_part01.log")).decode("utf-8")
        db = sqlite3.connect(":memory:")
        db.deserialize(z.read("queue/queue.sqlite"))
        db.execute("pragma query_only=ON")
        check(db.execute("pragma quick_check").fetchall() == [("ok",)], "sqlite_quick_check")
        rows = db.execute("select name,payload,sha256 from receipts").fetchall()
        records = {name: json.loads(payload) for name, payload, _ in rows}
        check(all(digest(json.loads(payload)) == stored for _, payload, stored in rows),
              "all_sqlite_receipt_canonical_hashes")
        binding = records["plan"]
        check(digest(plan) == EXPECTED_PLAN == ui["plan_sha256"] == progress["plan_sha256"],
              "shared_plan_hash_in_plan_ui_progress")
        check(binding["plan"] == plan, "sqlite_embedded_plan_equal_archive_plan")
        check(binding["queue_sha256"] == sha(published("scripts/pilot_queue.py")),
              "sqlite_queue_code_matches_published_base")
        check(PureWindowsPath(binding["root"]).is_absolute(), "original_windows_root_binding")
        check(len(plan["jobs"]) == 40 and plan["purpose"] == "CALIBRATION_ONLY",
              "fixed_40_job_calibration_scope")

        code_paths = ["scripts/pilot_workload.py", "MAG_REAL/scripts/ranking_core.py",
                      "MAG_REAL/scripts/boot.py", "MAG_REAL/science/windows.json",
                      "checked/inputs.json"]
        code_pins = {path: sha(published(path)) for path in code_paths}
        source_registry = json.loads(published("checked/inputs.json"))["files"]
        windows = json.loads(published("MAG_REAL/science/windows.json"))
        jobs = {job["id"]: job for job in plan["jobs"]}
        recipes, recipe_hashes = {}, {}
        expected_order = []
        for prefix in [10000, 100000, 500000, 1000000]:
            for profile in ["ML1", "ML20"]:
                for method in ["MostPopular", "ItemKNN", "iALS", "EASE", "BPR-MF"]:
                    expected_order.append(f"{profile}_{prefix}_{method.replace('-', '_')}")
        check([j["id"] for j in plan["jobs"]] == expected_order == ui["job_ids"],
              "all_job_order_matches_frozen_controller_recipe")
        for identifier, job in jobs.items():
            arc = f"jobs/{identifier}.json"
            recipe_bytes = z.read(arc)
            recipe = json.loads(recipe_bytes)
            recipes[identifier], recipe_hashes[identifier] = recipe, sha(recipe_bytes)
            recipe_path = f"logs/study_pilot/{ui['id']}/{arc}"
            expected_pins = dict(code_pins, **{recipe_path: sha(recipe_bytes)})
            check({item["path"]: item["sha256"] for item in job["inputs"]} == expected_pins
                  and len(job["inputs"]) == len(expected_pins), f"pins:{identifier}")
            check(job["cwd"] == "." and job["timeout_seconds"] == 900
                  and job["argv"][1:5] == ["-I", "-B", "-u", "scripts/pilot_workload.py"]
                  and job["argv"][5:] == ["--job", recipe_path, "--result", "{result_file}",
                  "--stop-file", "{stop_file}", "--source-receipt",
                  f"logs/study_pilot/{ui['id']}/sources/{recipe['profile']}.json"],
                  f"invocation:{identifier}")
            expected_recipe = {
                "schema": "MAG_PILOT_JOB_1", "job_id": identifier,
                "profile": identifier.split("_")[0],
                "method": identifier.split("_", 2)[2].replace("_", "-"),
                "prefix_train_events": int(identifier.split("_")[1]),
                "max_users": 10000, "max_items": 10000,
                "positive_rating": 4, "selection": "source_order_train_prefix_first_seen_caps",
                "source_sha256": source_registry[recipe["profile"] + ".zip"]["sha"],
                "cutoff_policy": "calibration_windows_end_minus_60_days",
                "cutoff_timestamp": windows[recipe["profile"]]["end"] - 60 * 86400,
                "params": dict(alpha=10.0, k=20, lr=0.01, rank=32, reg=0.1, seed=17, steps=3),
                "requests": dict(count=1000, repeats=1, seed=17, top_k=10, warmup=16),
                "limits": dict(model_bytes=6 * 2**30, reserve_bytes=512 * 2**20,
                               rss_bytes=8 * 2**30, rss_poll_seconds=0.1, seconds=900, threads=4),
            }
            check(recipe == expected_recipe, f"recipe:{identifier}")

        starts = sorted((v for k, v in records.items() if k.startswith("attempt_start:")),
                        key=lambda v: v["sequence"])
        finishes = {k.split(":", 1)[1]: v for k, v in records.items()
                    if k.startswith("attempt_finish:")}
        part = next(v for k, v in records.items() if k.startswith("part_start:"))
        check(len(rows) == 10 and len(starts) == 3 and len(finishes) == 2,
              "three_attempts_two_durable_finishes")
        check([s["job_id"] for s in starts] == expected_order[:3], "first_three_jobs_only")
        check(not any(k.startswith("part_finish:") for k in records), "no_part_finish_receipt")
        check(part["budget_seconds"] == 5400 and part["grace_seconds"] == 15
              and part["memory_limit_mib"] == 8192, "requested_part_budget_and_limits")
        summaries = []
        previous_finish = dt(part["started_utc"])
        for start in starts:
            identifier, attempt = start["job_id"], start["attempt_id"]
            process = records["attempt_process:" + attempt]
            check(start["job_sha256"] == digest(jobs[identifier]), f"attempt_plan_job_binding:{identifier}")
            check(start["part_id"] == part["part_id"] and start["timeout_seconds"] == 900,
                  f"attempt_part_binding:{identifier}")
            check(previous_finish <= dt(start["started_utc"]) <= dt(process["started_utc"]),
                  f"attempt_start_timeline:{identifier}")
            check(process["scope"].startswith("WINDOWS_JOB_OBJECT_OWNED_TREE"),
                  f"reported_windows_owned_process:{identifier}")
            if attempt not in finishes:
                continue
            finish = finishes[attempt]
            folder = f"queue/attempts/{attempt}/"
            result_bytes, log_bytes = z.read(folder + "result.json"), z.read(folder + "worker.log")
            result = json.loads(result_bytes)
            check(finish == load(folder + "receipt.json"), f"sqlite_finish_equal_external_receipt:{identifier}")
            check(finish["job_id"] == identifier and finish["attempt_id"] == attempt
                  and finish["part_id"] == part["part_id"] and finish["status"] == "COMPLETE"
                  and finish["exit"] == 0 and not finish["forced_termination"] and finish["reason"] is None,
                  f"successful_finish:{identifier}")
            check(sha(result_bytes) == finish["result_sha256"] and sha(log_bytes) == finish["log_sha256"],
                  f"completed_result_and_worker_log_hashes:{identifier}")
            base = PureWindowsPath(binding["root"]) / "logs" / "study_pilot" / ui["id"]
            check(PureWindowsPath(finish["result_file"]) == base / folder / "result.json"
                  and PureWindowsPath(finish["log_file"]) == base / folder / "worker.log"
                  and finish["log_file"] == start["log_file"], f"original_result_path_binding:{identifier}")
            check(result["job_id"] == identifier and result["job_sha256"] == recipe_hashes[identifier]
                  and result["recipe"] == recipes[identifier], f"result_recipe_binding:{identifier}")
            check(result["implementation_sha256"] == code_pins["scripts/pilot_workload.py"]
                  and result["ranking_core_sha256"] == code_pins["MAG_REAL/scripts/ranking_core.py"],
                  f"result_code_binding:{identifier}")
            check(result["status"] == "COMPLETE" and result["calibration_only"]
                  and not result["heldout_metrics"] and not result["scientific_admission"],
                  f"result_calibration_only:{identifier}")
            check(dt(process["started_utc"]) <= dt(result["started_utc"])
                  <= dt(result["finished_utc"]) <= dt(finish["finished_utc"]),
                  f"complete_timeline:{identifier}")
            observed = (dt(result["finished_utc"]) - dt(result["started_utc"])).total_seconds()
            check(abs(observed - result["timings"]["wall_seconds"]) < 0.01,
                  f"utc_and_monotonic_worker_duration_agree:{identifier}")
            check(all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0
                      for x in result["timings"].values()), f"finite_timings:{identifier}")
            check(result["requests"]["executed"] == 1000 and result["requests"]["warmup_executed"] == 16,
                  f"all_requested_scores_completed:{identifier}")
            source = result["source"]
            check(source["profile"] == "ML1" and source["sha256"] == source_registry["ML1.zip"]["sha"]
                  and source["bytes"] == source_registry["ML1.zip"]["size"],
                  f"registered_source_binding:{identifier}")
            previous_finish = dt(finish["finished_utc"])
            summaries.append({
                "job_id": identifier, "attempt_id": attempt,
                "result_sha256": finish["result_sha256"], "worker_log_sha256": finish["log_sha256"],
                "status": result["status"], "started_utc": result["started_utc"],
                "finished_utc": result["finished_utc"], "queue_elapsed_seconds": finish["elapsed_seconds"],
                "timings": result["timings"], "rss": result["rss"], "runtime": result["runtime"],
                "counts": result["counts"], "matrix": result["matrix"],
                "requests": {k: result["requests"][k] for k in ["count", "executed", "warmup_executed",
                            "selection", "top_k", "timing_scope"]},
                "train_prefix_sha256": result["train_prefix_sha256"],
                "source_checksum_receipt_reused": source["checksum_receipt_reused"],
            })

        unfinished = starts[-1]
        unfinished_folder = f"queue/attempts/{unfinished['attempt_id']}/"
        check({n[len(unfinished_folder):] for n in names if n.startswith(unfinished_folder)} == {"worker.log"},
              "third_attempt_only_worker_log_no_result_or_receipt")
        third_events = [json.loads(line) for line in z.read(unfinished_folder + "worker.log").splitlines()]
        check([(e["phase"], e["state"]) for e in third_events] == [("verify", "start"), ("verify", "complete")],
              "third_attempt_only_source_verification_reported")
        source = load("sources/ML1.json")
        check(source["expected_sha256"] == source["verified_sha256"] == source_registry["ML1.zip"]["sha"]
              and source["verifier_sha256"] == code_pins["scripts/pilot_workload.py"]
              and source["size"] == source_registry["ML1.zip"]["size"], "source_receipt_published_pins")
        check(summaries[0]["matrix"] == summaries[1]["matrix"]
              and summaries[0]["train_prefix_sha256"] == summaries[1]["train_prefix_sha256"],
              "same_training_prefix_and_matrices_for_two_methods")
        check(ui["done"] == progress["done"] == 2 and batch["done"] == 0 and batch["parts"] == []
              and batch["status"] == ui["state"] == "ERROR", "progress_vs_unfinalized_batch_counts")
        check(progress["attempts"] == [finishes[s["attempt_id"]] for s in starts[:2]],
              "progress_finished_attempts_match_sqlite")
        check(batch_name.replace("_batch.json", "_part01.json") not in names, "missing_final_part_summary")
        check("PermissionError: [WinError 5]" in parent_log and "os.replace(temporary, path)" in parent_log
              and "atomic_json(progress_path, summary)" in parent_log, "primary_failure_progress_replace_access_denied")
        check("UnicodeEncodeError:" in parent_log and "cp1252.py" in parent_log
              and "self.stream.write(text)" in parent_log, "secondary_failure_cp1252_console_error")
        check(ui["scientific_launch"] == "BLOCKED" and not ui["scientific_admission_changed"],
              "scientific_admission_unchanged")
        db.close()

        evidence = {
            "schema": "MAG_NATIVE_PILOT_ARCHIVE_REVIEW_1",
            "purpose": "Sanitized read-only review of an interrupted native Windows calibration",
            "review_started_utc": started,
            "review_finished_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS_EVIDENCE_BINDINGS_CONFIRMED_RUN_INTERRUPTED",
            "archive": {"sha256": EXPECTED_ARCHIVE, "bytes": len(data), "member_count": len(names),
                        "manifest_validation": "Parent independently verified all 56 manifest hashes; not repeated here"},
            "published_base_commit": BASE,
            "plan_sha256": EXPECTED_PLAN,
            "original_queue_sha256": binding["queue_sha256"],
            "code_and_registry_pins": code_pins,
            "checks_passed": len(CHECKS), "checks": CHECKS,
            "sqlite": {"quick_check": "ok", "receipt_count": len(rows), "complete_jobs": 2,
                       "unfinished_attempts": 1, "never_started_jobs": 37, "total_jobs": 40,
                       "part_finish_present": False, "original_absolute_root_omitted": True},
            "part": {"started_utc": part["started_utc"], "controller_finish_utc": batch["finish_utc"],
                     "last_progress_elapsed_seconds": progress["elapsed_seconds"], "requested_budget_seconds": 5400,
                     "batch_finalized_parts": 0, "status": "ERROR"},
            "completed": summaries,
            "unfinished": {"job_id": unfinished["job_id"], "attempt_id": unfinished["attempt_id"],
                           "started_utc": unfinished["started_utc"], "last_reported_phase": "verify_complete",
                           "result_present": False, "finish_receipt_present": False,
                           "algorithm_failure_demonstrated": False},
            "confirmed_failures": [
                {"component": "pilot_queue.atomic_json(progress)", "error": "PermissionError WinError 5",
                 "operation": "os.replace temporary progress JSON onto current progress JSON"},
                {"component": "pilot_queue.TeeLog.write console path", "error": "UnicodeEncodeError cp1252",
                 "operation": "print primary exception message; prevented normal error-summary completion"},
            ],
            "unconfirmed_cause": "Concurrent reader or external process holding the progress destination is consistent with the access denial; the holder is not identified by the archive.",
            "recovery_requirements": [
                "Keep the original plan bytes, canonical plan hash, 40 job recipes, all five code/registry pins and original Windows project root.",
                "Keep SQLite history, both COMPLETE finish receipts and their result/worker-log hashes; do not reset or rerun those two jobs.",
                "A changed queue script requires explicit reviewed append-only compatibility admission; do not overwrite the original queue hash or bypass Store's changed-plan check.",
                "Close the old application and owned queue before updating. Resume in the same project directory using the existing plan.",
                "Record the existing unfinished iALS attempt as INTERRUPTED/RECOVERED_UNFINISHED_ATTEMPT, then run a new iALS attempt under the same plan.",
                "Keep first-part settings at 1 part / 1.5 hours for the resumed calibration; no 12-hour budget inference from these two tiny jobs.",
            ],
            "limits_of_evidence": [
                "This review verifies archived bindings and recorded observations; it does not rerun or independently recompute rankings.",
                "Only two methods on the first 10000 ML1 train events completed: 73 users, 2153 items, 5809 positive interactions, 10000 history interactions.",
                "The 1000 score requests repeat a seeded permutation of available users; they are not 1000 distinct users.",
                "No iALS fit completion, EASE, BPR-MF, ML20 or larger-prefix run is demonstrated by this archive.",
                "The worker records requested 4 CPU threads and runtime versions; this does not independently verify CPU/GPU model or effective BLAS thread count.",
                "WorkingSet peaks are worker observations, not proof of enforcement of the aggregate committed-memory Job Object cap.",
                "No held-out metrics, full-122-method admission, completed 1.5-hour part or total-study runtime estimate follows from this archive.",
            ],
            "privacy": "No raw ZIP, SQLite, absolute machine paths, file identities or unfiltered logs copied into public evidence.",
        }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = ROOT / "logs" / f"pilot_native_archive_review_{stamp}_{uuid.uuid4().hex[:8]}.json"
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print("PUBLISHED_BASE:", BASE)
        print("PLAN_SHA256:", EXPECTED_PLAN)
        print("CHECKS_PASS:", len(CHECKS))
        print("COMPLETE_JOBS: 2 TOTAL_JOBS: 40 UNFINISHED_ATTEMPTS: 1 NEVER_STARTED_JOBS: 37")
        print("PRIMARY_ERROR: PermissionError WinError 5, progress-file os.replace")
        print("SECONDARY_ERROR: UnicodeEncodeError cp1252, console error output")
        for item in summaries:
            print("MEASURED:", item["job_id"], "WALL_SECONDS:", item["timings"]["wall_seconds"],
                  "FIT_SECONDS:", item["timings"]["fit_seconds"], "PEAK_WORKINGSET_MIB:",
                  item["rss"]["kernel_peak_bytes"] / 2**20)
        print("EVIDENCE:", output.relative_to(ROOT).as_posix())
        print("FINISH_UTC:", evidence["review_finished_utc"])
        print("STATUS: PASS_EVIDENCE_REVIEW RUN_STATUS: INTERRUPTED EXIT: 0")


if __name__ == "__main__":
    main()
