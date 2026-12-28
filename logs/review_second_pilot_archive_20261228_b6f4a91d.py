#!/usr/bin/env python3
"""Read-only delta review of the second native pilot ZIP; no model execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
import sqlite3
import subprocess
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "c0e39699264a595f565df1b95a8f10e7a3872de1"
FIX = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"
OLD_SHA = "4b2371cbc7872b260b432ba4e47c1d7973890ada2f4480bc0a4fa8eddf88fe44"
NEW_SHA = "e3ba0de5322137df2abbf7de4e4b8ce01c8f65038157d62bbdd812e2835153f0"
PLAN_SHA = "e86cb86f27ab3994618e33d48f1ebcff3ec25300488403e5149b940a2fbc25fb"
CHECKS = []


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return sha(canonical(value))


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    CHECKS.append(label)


def source(commit, path):
    return subprocess.check_output(["git", "show", commit + ":" + path], cwd=ROOT)


def receipts(archive):
    db = sqlite3.connect(":memory:")
    db.deserialize(archive.read("queue/queue.sqlite"))
    db.execute("pragma query_only=ON")
    rows = {name: (payload, checksum) for name, payload, checksum in
            db.execute("select name,payload,sha256 from receipts")}
    return db, rows, {name: json.loads(item[0]) for name, item in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    started = datetime.now(timezone.utc).isoformat()
    print("PURPOSE: independent delta review of native Windows continuation and code-version evidence")
    print("START_UTC:", started)
    check(sha(args.previous.read_bytes()) == OLD_SHA, "previous_archive_identity")
    check(sha(args.current.read_bytes()) == NEW_SHA, "current_archive_identity")
    with zipfile.ZipFile(args.previous) as old, zipfile.ZipFile(args.current) as new:
        old_db, old_rows, old_records = receipts(old)
        new_db, rows, records = receipts(new)
        check(new_db.execute("pragma quick_check").fetchall() == [("ok",)], "new_sqlite_quick_check")
        check(len(rows) == 17, "17_current_receipts")
        check(all(digest(json.loads(payload)) == stored for payload, stored in rows.values()),
              "all_current_receipt_digests")
        check(all(rows.get(name) == value for name, value in old_rows.items()),
              "all_10_original_receipt_rows_preserved_byte_for_byte")
        load = lambda path: json.loads(new.read(path))
        plan = load("plan.json")
        ui = load("ui_state.json")
        check(old.read("plan.json") == new.read("plan.json"), "plan_file_byte_identical")
        check(digest(plan) == PLAN_SHA == ui["plan_sha256"], "unchanged_plan_canonical_hash")
        check(records["plan"] == old_records["plan"], "original_plan_binding_unchanged")
        names = set(new.namelist())
        job_paths = sorted(n for n in names if n.startswith("jobs/") and n.endswith(".json"))
        check(len(job_paths) == 40 and all(old.read(n) == new.read(n) for n in job_paths),
              "all_40_recipe_files_byte_identical")
        check(old.read("sources/ML1.json") == new.read("sources/ML1.json"), "source_checksum_receipt_unchanged")

        old_finishes = {name.split(":", 1)[1]: body for name, body in old_records.items()
                        if name.startswith("attempt_finish:") and body["status"] == "COMPLETE"}
        check(len(old_finishes) == 2, "two_previously_confirmed_complete_results")
        preserved = []
        starts = sorted((body for name, body in records.items() if name.startswith("attempt_start:")),
                        key=lambda body: body["sequence"])
        for attempt, finish in old_finishes.items():
            folder = "queue/attempts/" + attempt + "/"
            check(all(old.read(folder + suffix) == new.read(folder + suffix)
                      for suffix in ("result.json", "receipt.json", "worker.log")),
                  "original_complete_artifacts_unchanged:" + finish["job_id"])
            check(sum(s["job_id"] == finish["job_id"] for s in starts) == 1,
                  "no_retraining_of_original_complete:" + finish["job_id"])
            preserved.append({"job_id": finish["job_id"], "attempt_id": attempt,
                              "result_sha256": finish["result_sha256"],
                              "worker_log_sha256": finish["log_sha256"]})

        old_unfinished = next(body for name, body in old_records.items()
            if name.startswith("attempt_start:") and "attempt_finish:" + body["attempt_id"] not in old_records)
        recovered = records["attempt_finish:" + old_unfinished["attempt_id"]]
        check(recovered["job_id"] == "ML1_10000_iALS" and recovered["status"] == "INTERRUPTED"
              and recovered["reason"] == "RECOVERED_UNFINISHED_ATTEMPT"
              and recovered["result_sha256"] is None and recovered["elapsed_seconds"] is None,
              "original_unfinished_ials_recovered_without_invented_result_or_time")
        finishes = {name.split(":", 1)[1]: body for name, body in records.items()
                    if name.startswith("attempt_finish:")}
        complete = {attempt: body for attempt, body in finishes.items() if body["status"] == "COMPLETE"}
        check(len(starts) == 5 and len(complete) == 3, "five_attempts_three_complete")
        added = [(attempt, body) for attempt, body in complete.items() if attempt not in old_finishes]
        check(len(added) == 1, "exactly_one_new_complete_result")
        attempt, finish = added[0]
        start = next(body for body in starts if body["attempt_id"] == attempt)
        process = records["attempt_process:" + attempt]
        folder = "queue/attempts/" + attempt + "/"
        result_bytes, log_bytes = new.read(folder + "result.json"), new.read(folder + "worker.log")
        result = json.loads(result_bytes)
        recipe_bytes = new.read("jobs/ML1_10000_iALS.json")
        recipe = json.loads(recipe_bytes)
        job = next(item for item in plan["jobs"] if item["id"] == "ML1_10000_iALS")
        check(finish == load(folder + "receipt.json"), "new_complete_external_and_sqlite_receipt_match")
        check(finish["job_id"] == start["job_id"] == result["job_id"] == "ML1_10000_iALS"
              and finish["status"] == result["status"] == "COMPLETE" and finish["exit"] == 0
              and finish["reason"] is None and not finish["forced_termination"], "new_ials_complete_success")
        check(sha(result_bytes) == finish["result_sha256"] and sha(log_bytes) == finish["log_sha256"],
              "new_result_and_log_hashes")
        check(start["job_sha256"] == digest(job) and result["recipe"] == recipe
              and result["job_sha256"] == sha(recipe_bytes), "new_ials_plan_and_recipe_binding")
        pins = {item["path"]: item["sha256"] for item in job["inputs"]}
        check(result["implementation_sha256"] == pins["scripts/pilot_workload.py"]
              and result["ranking_core_sha256"] == pins["MAG_REAL/scripts/ranking_core.py"],
              "new_ials_frozen_code_binding")
        check(result["calibration_only"] and not result["heldout_metrics"]
              and not result["scientific_admission"], "new_result_calibration_only")
        check(result["requests"]["executed"] == 1000 and result["requests"]["warmup_executed"] == 16,
              "new_ials_all_requested_scores_complete")
        check(all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
                  for value in result["timings"].values()), "new_ials_finite_timings")
        dt = datetime.fromisoformat
        check(dt(start["started_utc"]) <= dt(process["started_utc"]) <= dt(result["started_utc"])
              <= dt(result["finished_utc"]) <= dt(finish["finished_utc"]), "new_ials_event_order")
        check(abs((dt(result["finished_utc"]) - dt(result["started_utc"])).total_seconds()
                  - result["timings"]["wall_seconds"]) < 0.01, "new_ials_utc_and_monotonic_duration_agree")
        first_result = json.loads(old.read("queue/attempts/" + next(iter(old_finishes)) + "/result.json"))
        check(result["matrix"] == first_result["matrix"]
              and result["train_prefix_sha256"] == first_result["train_prefix_sha256"],
              "new_ials_same_training_matrix_and_prefix")
        binding_root = PureWindowsPath(records["plan"]["root"]) / "logs" / "study_pilot" / ui["id"]
        check(PureWindowsPath(finish["result_file"]) == binding_root / folder / "result.json"
              and PureWindowsPath(finish["log_file"]) == binding_root / folder / "worker.log",
              "new_ials_original_directory_binding")

        unfinished = [item for item in starts if item["attempt_id"] not in finishes]
        check(len(unfinished) == 1 and unfinished[0]["job_id"] == "ML1_10000_EASE", "only_ease_attempt_unfinished")
        ease = unfinished[0]
        ease_folder = "queue/attempts/" + ease["attempt_id"] + "/"
        check({name[len(ease_folder):] for name in names if name.startswith(ease_folder)} == {"worker.log"},
              "ease_has_log_but_no_result_or_receipt")
        ease_events = [json.loads(line) for line in new.read(ease_folder + "worker.log").splitlines()]
        fit = next(item for item in ease_events if item.get("phase") == "fit" and item.get("state") == "complete")
        score_progress = [item for item in ease_events if item.get("phase") == "score" and item["event"] == "progress"]
        check(len(score_progress) == 3 and score_progress[-1]["wall_seconds"] > 30
              and not any(item.get("event") == "error" for item in ease_events),
              "ease_fit_complete_scoring_progress_but_no_worker_error_recorded")

        migration = [name for name in records if name.startswith("queue_io_compat/")]
        check(not migration, "no_code_compatibility_migration_receipt")
        parent_name = "20261228T041925Z_89ef312d_part01.log"
        parent = new.read(parent_name).decode("utf-8")
        old_code = source(BASE, "scripts/pilot_queue.py")
        fixed_code = source(FIX, "scripts/pilot_queue.py")
        old_lines, fixed_lines = old_code.decode().splitlines(), fixed_code.decode().splitlines()
        frames = re.findall(r'File "[^"\n]*pilot_queue\.py", line ([0-9]+), in ([^\n]+)\n\s+([^\n]+)', parent)
        check(len(frames) == 8, "eight_queue_traceback_frames")
        check(all(statement.strip() == old_lines[int(number) - 1].strip()
                  for number, function, statement in frames), "all_traceback_lines_match_published_pre_fix_source")
        check(all(statement.strip() != fixed_lines[int(number) - 1].strip()
                  for number, function, statement in frames), "no_traceback_line_matches_fixed_source_at_same_location")
        check("PermissionError: [WinError 5]" in parent and "UnicodeEncodeError" in parent
              and 'encodings\\cp1252.py' in parent and "QUEUE_EXIT: 1" in parent,
              "repeated_pre_fix_permission_and_cp1252_failure")
        check("20261228T041925Z_89ef312d_part01.json" not in names
              and not any(name.startswith("part_finish:") for name in records), "new_final_summary_and_part_finish_absent")
        check(ui["state"] == "ERROR" and ui["done"] == 3 and ui["total"] == 40
              and ui["parts_completed"] == 0 and ui["can_resume"], "ui_three_complete_but_part_failed")
        check(ui["active"] == "ML1_10000_EASE" and ui["report_ready"]
              and next(row["status"] for row in ui["jobs"] if row["id"] == ui["active"]) == "RUNNING",
              "ui_stale_active_marker_matches_pre_fix_controller")
        started_jobs = {item["job_id"] for item in starts}
        check(len(plan["jobs"]) - len(started_jobs) == 36, "36_jobs_never_started_37_incomplete_total")
        part = records["part_start:" + start["part_id"]]
        check(part["budget_seconds"] == 5400 and part["grace_seconds"] == 15
              and part["memory_limit_mib"] == 8192, "same_authorized_budget_and_limits")

        result_summary = {key: result[key] for key in ("job_id", "status", "started_utc", "finished_utc", "timings",
                          "rss", "runtime", "counts", "matrix", "train_prefix_sha256")}
        result_summary.update(result_sha256=finish["result_sha256"], worker_log_sha256=finish["log_sha256"],
                              queue_elapsed_seconds=finish["elapsed_seconds"],
                              requested_scores=result["requests"]["count"], completed_scores=result["requests"]["executed"])
        evidence = {
            "schema": "MAG_SECOND_NATIVE_PILOT_REVIEW_1",
            "review_started_utc": started,
            "review_finished_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS_EVIDENCE_REVIEW_PRE_FIX_QUEUE_EXECUTION_CONFIRMED_BY_TRACE",
            "current_archive": {"sha256": NEW_SHA, "bytes": args.current.stat().st_size, "members": len(names)},
            "previous_archive_sha256": OLD_SHA,
            "scope": "Delta evidence review only; ZIP CRC/manifest checked by parent; no repeated numerical model tests",
            "checks_passed": len(CHECKS), "checks": CHECKS,
            "plan_sha256": PLAN_SHA, "original_receipts_preserved": len(old_rows), "current_receipts": len(rows),
            "prior_complete_artifacts_preserved": preserved,
            "new_complete": result_summary,
            "recovered_previous_attempt": {"job_id": recovered["job_id"], "status": recovered["status"],
                                           "reason": recovered["reason"], "elapsed_seconds": None},
            "unfinished_attempt": {"job_id": ease["job_id"], "fit_seconds": fit["seconds"],
                "last_score_wall_seconds": score_progress[-1]["wall_seconds"],
                "largest_reported_worker_working_set_bytes": max(p["kernel_peak_rss_bytes"] for p in score_progress),
                "result_present": False, "worker_error_recorded": False},
            "counts": {"total_jobs": 40, "complete_jobs": 3, "incomplete_jobs": 37,
                       "unfinished_attempts": 1, "never_started_jobs": 36, "total_attempts": 5},
            "queue_version_evidence": {
                "pre_fix_commit": BASE, "published_fix_commit": FIX,
                "original_plan_queue_sha256": records["plan"]["queue_sha256"],
                "pre_fix_queue_sha256": sha(old_code), "fixed_queue_sha256": sha(fixed_code),
                "compatibility_receipts": len(migration),
                "trace_frames": [{"line": int(number), "function": function, "statement": statement.strip()}
                                 for number, function, statement in frames],
                "all_8_frames_match_pre_fix_source": True, "same_positions_in_fixed_source_match": 0,
                "secondary_cp1252_error": True,
                "stale_ui_active_after_error": True,
                "conclusion": "This captured execution ran the pre-fix queue; it is not native evidence that the e210e36 correction failed.",
                "unresolved": "No student git HEAD/pull/working-file receipt in this ZIP. Why the old copy ran is not established.",
            },
            "next_action": "Update and verify the actual Windows clone before starting MAG, then resume the same plan at 1.5 hours / 1 part. Preserve all three COMPLETE results; repeat only unfinished EASE.",
            "limits": ["No completed 1.5-hour part", "No native acceptance of fixed queue yet", "No EASE completed ranking result",
                       "No ML20 or larger-prefix results", "No full-study runtime estimate", "No full-122-method scientific admission"],
            "privacy": "No raw ZIP/SQLite, Windows root paths, PIDs or source filesystem identity values copied to public evidence.",
        }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        output = ROOT / "logs" / ("pilot_second_archive_review_" + stamp + ".json")
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        report = output.with_suffix(".md")
        report.write_text(f'''# Второй Windows ZIP: продолжение и фактически исполненная версия

## Результат

Проверены {len(CHECKS)} условий согласованности нового архива с предыдущим.
Исходный план, 40 рецептов, проверочная квитанция ML1 и все десять старых SQLite-записей
сохранены. Оба прежних COMPLETE-результата, журналы и внешние квитанции совпадают побайтно.
Повторного обучения MostPopular и ItemKNN не было.

Новая попытка iALS завершилась успешно. Теперь готовы **3 из 40 заданий**.
Остаются 37: незавершённая попытка EASE и 36 ещё не запускавшихся заданий.
Прежняя незавершённая попытка iALS зафиксирована как
`INTERRUPTED / RECOVERED_UNFINISHED_ATTEMPT` без выдуманной длительности.

| Новое наблюдение | Значение |
|---|---:|
| iALS: полное время worker | {result['timings']['wall_seconds']:.6f} с |
| iALS: обучение | {result['timings']['fit_seconds']:.6f} с |
| iALS: выполненные запросы | 1 000 / 1 000 |
| iALS: пик WorkingSet worker | {result['rss']['kernel_peak_bytes'] / 2**20:.4f} МиБ |
| EASE: обучение завершено | {fit['seconds']:.6f} с |
| EASE: последняя отметка выполнения запросов | {score_progress[-1]['wall_seconds']:.6f} с от старта worker |
| EASE: максимальный сообщённый пик WorkingSet | {max(p['kernel_peak_rss_bytes'] for p in score_progress) / 2**20:.4f} МиБ |

Все эти наблюдения относятся к прежнему ML1-префиксу: 10 000 событий, 73 пользователя,
2 153 объекта, 5 809 положительных взаимодействий. Для EASE нет итогового результата
и квитанции завершения. Его успешный fit не равен завершению задания.

## Почему это не натурная проверка опубликованного исправления

Новый запуск состоялся 28.12.2026 в 07:19:25–07:20:06 МСК и снова оборвался при записи
progress с `WinError 5`, затем при выводе сообщения через cp1252.
Итог части и SQLite `part_finish` отсутствуют. Это не исчерпание бюджета 5 400 секунд.

Восемь кадров traceback совпадают с номерами строк и операциями старого
`pilot_queue.py` из `c0e3969`. В `e210e36` на всех восьми местах уже другие строки.
Дополнительно отсутствует обязательная `queue_io_compat`-запись перехода версий;
после ошибки интерфейс сохраняет устаревшее активное EASE, как прежний контроллер.

**В данном запуске исполнялась очередь до исправления.** Причина выбора старой копии
не установлена: архив не содержит Windows HEAD, результата pull или контрольных сумм
файлов действующего клона. Нельзя утверждать, что студент не выполнил конкретную команду.
Публикация исправления владельцем на GitHub сама по себе не подтверждает обновление
той Windows-копии, из которой был выполнен этот запуск.

## Следующее действие

Проверить и обновить фактический Windows-клон перед запуском MAG. Затем продолжить
тот же план: **1,5 часа × 1 часть**. Все три COMPLETE должны сохраниться;
повторяется незавершённая попытка EASE. Новый архив должен подтвердить переход на
исправленную очередь и сохранение итогового JSON части.

По трём малым заданиям нельзя определить срок полного исследования или назначить
12-часовую часть. ML20 и большие префиксы ещё не выполнялись. Научный допуск 122/122
и сравнение качества не меняются.

## Основание

- Новый ZIP SHA-256: `{NEW_SHA}`.
- Предыдущий ZIP SHA-256: `{OLD_SHA}`.
- Неизменный план: `{PLAN_SHA}`.
- Машинное свидетельство: `{output.name}`.
- Исходные ZIP/SQLite не изменялись. Полная CRC/manifest-проверка выполняется родительским агентом.
- Этот разбор проверяет сохранённые свидетельства; повторного обучения и пересчёта рекомендаций нет.
''', encoding="utf-8")
        print("CHECKS_PASS:", len(CHECKS))
        print("CURRENT_RECEIPTS:", len(rows), "ORIGINAL_ROWS_BYTE_PRESERVED:", len(old_rows))
        print("COMPLETE_JOBS: 3 TOTAL_JOBS: 40 INCOMPLETE_JOBS: 37")
        print("ORIGINAL_COMPLETE_RESULTS: 2 BYTE_IDENTICAL; NEW_COMPLETE: ML1_10000_iALS")
        print("COMPATIBILITY_RECEIPTS:", len(migration))
        print("OBSERVED_QUEUE_VERSION: pre-fix c0e3969; EVIDENCE: eight matching traceback frames")
        print("EVIDENCE:", output.relative_to(ROOT).as_posix())
        print("REPORT:", report.relative_to(ROOT).as_posix())
        print("FINISH_UTC:", evidence["review_finished_utc"])
        print("STATUS: PASS_EVIDENCE_REVIEW FIX_NATIVE_ACCEPTANCE: NOT_YET_TESTED EXIT: 0")
        old_db.close()
        new_db.close()


if __name__ == "__main__":
    main()
