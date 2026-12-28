"""Read-only native R01 evidence audit; preserve originals with exclusive writes.

Run from the repository root with scripts/log_task.sh. This script never runs
production code, ML libraries, tests, network operations, Git mutations or a
scientific study. It reads immutable Git blobs for the delivered commit.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import uuid
import zipfile
import zlib


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "49488999e4f2cbd3fe15e0903db3078f323fb960"
MANIFEST_SHA = "82b63c116aece61f01c3d48e6c860f8dc63094faeb303e453c7d855509baf89c"
CAPTURE = "r01_windows_20261228T083429Z_ca92e44a"
NAMES = (CAPTURE + ".json", CAPTURE + ".log", CAPTURE + ".zip",
         "r01_boot_20261228_153429_f78838f0ef66442baf3b501fa3ca2130.log")
DESTINATION = ROOT / "logs/native_r01_4948899_20261228"
GIT_ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
checks = []


def sha(value):
    return hashlib.sha256(value).hexdigest()


def checked(condition, code, detail=None):
    checks.append(dict(code=code, status="PASS" if condition else "FAIL", detail=detail))
    if not condition:
        raise RuntimeError(code + (": " + str(detail) if detail is not None else ""))


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, env=GIT_ENV,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60).stdout


def safe_name(name):
    path = PurePosixPath(name)
    return (bool(path.parts) and not path.is_absolute() and ".." not in path.parts
            and "\\" not in name and ":" not in name and "\0" not in name
            and "\r" not in name and "\n" not in name)


def preserve(source):
    DESTINATION.mkdir(parents=True, exist_ok=True)
    checked(not DESTINATION.is_symlink(), "PRESERVATION_DIRECTORY_ORDINARY")
    data, records = {}, []
    for name in NAMES:
        path = source / name
        checked(path.is_file() and not path.is_symlink(), "SOURCE_ORDINARY_" + name)
        before = path.stat()
        content = path.read_bytes()
        after = path.stat()
        checked((before.st_size, before.st_mtime_ns, before.st_ino)
                == (after.st_size, after.st_mtime_ns, after.st_ino), "SOURCE_STABLE_" + name)
        target = DESTINATION / name
        try:
            with target.open("xb") as stream:
                stream.write(content)
            action = "EXCLUSIVE_COPY_CREATED"
        except FileExistsError:
            checked(target.is_file() and not target.is_symlink(), "EXISTING_COPY_ORDINARY_" + name)
            action = "EXISTING_IDENTICAL_COPY_REUSED"
        checked(target.read_bytes() == content, "PRESERVED_BYTE_EXACT_" + name)
        data[name] = content
        records.append(dict(name=name, bytes=len(content), sha256=sha(content),
            preserved_path=target.relative_to(ROOT).as_posix(), action=action))
        print("PRESERVED", name, "BYTES", len(content), "SHA256", sha(content), action)
    return data, records


def verify_archive(raw, receipt_raw, log_raw):
    checked(raw.startswith(b"PK\x03\x04"), "ZIP_LOCAL_HEADER")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        names = [entry.filename for entry in infos]
        checked(len(infos) == 2 and set(names) == {"result.json", "check.log"}, "ZIP_EXACT_MEMBERS", names)
        checked(len(set(name.casefold() for name in names)) == len(names), "ZIP_NO_DUPLICATE_OR_CASE_COLLISION")
        checked(sum(entry.file_size for entry in infos) <= 16 * 1024**2, "ZIP_BOUNDED_EXPANDED_BYTES")
        members, content = [], {}
        for entry in infos:
            checked(safe_name(entry.filename) and safe_name(entry.orig_filename)
                    and not entry.is_dir(), "ZIP_SAFE_PATH_" + entry.filename)
            checked(not entry.flag_bits & 1, "ZIP_UNENCRYPTED_" + entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            checked(kind in (0, stat.S_IFREG), "ZIP_REGULAR_FILE_" + entry.filename)
            value = archive.read(entry)
            checked(len(value) == entry.file_size and zlib.crc32(value) & 0xFFFFFFFF == entry.CRC,
                    "ZIP_SIZE_CRC_" + entry.filename)
            content[entry.filename] = value
            members.append(dict(name=entry.filename, bytes=entry.file_size,
                compressed_bytes=entry.compress_size, crc32=f"{entry.CRC:08x}", sha256=sha(value)))
        checked(archive.testzip() is None, "ZIP_TESTZIP_CRC")
        checked(content["result.json"] == receipt_raw, "ZIP_RECEIPT_EXACT_SEPARATE_JSON")
        archived_log = content["check.log"]
        checked(log_raw.startswith(archived_log), "ZIP_LOG_EXACT_PREFIX_OF_SEPARATE_LOG")
        checked(archived_log.endswith(b"STATUS=FAIL EXIT=1\r\n"), "ZIP_LOG_ENDS_AT_FAILURE_RECEIPT")
        expected_tail = (
            "SEND_ARCHIVE=logs/" + CAPTURE + ".zip\r\n"
            "RECEIPT=logs/" + CAPTURE + ".json\r\n"
            "SEND_LOG=logs/" + CAPTURE + ".log\r\n"
            "No scientific admission, full-data runtime estimate or researcher acceptance is granted.\r\n"
        ).encode("utf-8")
        checked(log_raw[len(archived_log):] == expected_tail, "SEPARATE_LOG_ONLY_EXPECTED_POST_ARCHIVE_TAIL")
    return dict(member_count=len(members), members=members, extracted=False,
                log_prefix_bytes=len(archived_log), post_archive_tail_bytes=len(expected_tail))


def verify_release(receipt):
    checked(git("rev-parse", COMMIT + "^{commit}").strip().decode() == COMMIT, "DELIVERED_COMMIT_EXISTS")
    manifest = git("show", COMMIT + ":SHA256SUMS")
    checked(sha(manifest) == MANIFEST_SHA == receipt["manifest_sha256"], "DELIVERED_MANIFEST_SHA256")
    entries = []
    for line in manifest.decode("utf-8").splitlines():
        checked(re.fullmatch(r"[0-9a-f]{64}  .+", line) is not None, "MANIFEST_LINE_FORMAT")
        expected, name = line[:64], line[66:]
        checked(safe_name(name), "MANIFEST_PATH_SAFE_" + name)
        entries.append((name, expected))
    checked(len(entries) == len({name for name, _ in entries}) == receipt["checked_source_files"] == 596,
            "MANIFEST_UNIQUE_COUNT_596")
    tree = {}
    for entry in git("ls-tree", "-r", "-z", "--full-tree", COMMIT).split(b"\0"):
        if entry:
            header, name = entry.split(b"\t", 1)
            mode, kind, oid = header.split(b" ")
            tree[name.decode("utf-8")] = (mode.decode(), kind.decode(), oid.decode())
    retained = {"MAG_REAL/scripts/wheels.json", "MAG_REAL/scripts/original.json",
        "checked/scope.json", "MAG_REAL/science/methods.json",
        "MAG_REAL/scripts/full_study_approval.py", "MAG_REAL/scripts/r01_adapters.py",
        "scripts/check_r01_catalog_integration.py", "scripts/check_r01_graph_adapters.py"}
    source_bytes, source_bindings = {}, []
    process = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, env=GIT_ENV,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    total = 0
    try:
        for name, expected in entries:
            checked(name in tree and tree[name][0] in ("100644", "100755") and tree[name][1] == "blob",
                    "MANIFEST_ORDINARY_GIT_BLOB_" + name)
            process.stdin.write((COMMIT + ":" + name + "\n").encode("utf-8"))
            process.stdin.flush()
            header = process.stdout.readline().strip().split()
            checked(len(header) == 3 and header[1] == b"blob", "GIT_BATCH_HEADER_" + name)
            length = int(header[2])
            digest = hashlib.sha256()
            keep, remaining = [], length
            while remaining:
                chunk = process.stdout.read(min(1024**2, remaining))
                checked(bool(chunk), "GIT_BATCH_COMPLETE_" + name)
                digest.update(chunk)
                if name in retained:
                    keep.append(chunk)
                remaining -= len(chunk)
            checked(process.stdout.read(1) == b"\n", "GIT_BATCH_SEPARATOR_" + name)
            checked(digest.hexdigest() == expected, "DELIVERED_BLOB_SHA256_" + name)
            total += length
            if name in retained:
                source_bytes[name] = b"".join(keep)
            if name in retained or name in ("scripts/check_r01_windows.py", "CHECK_R01.cmd",
                    "MAG_REAL/scripts/r01_irgan.py", "MAG_REAL/scripts/r01_sgl.py",
                    "MAG_REAL/scripts/r01_two_tower.py", "MAG_REAL/scripts/r01_event_store.py"):
                source_bindings.append(dict(path=name, bytes=length, sha256=expected, git_blob=tree[name][2]))
        process.stdin.close()
        checked(process.wait(timeout=10) == 0, "GIT_BATCH_EXIT_ZERO")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None and not stream.closed:
                stream.close()
    original = json.loads(source_bytes["MAG_REAL/scripts/original.json"])
    runtime_original = {key: value for key, value in original.items() if key.startswith("runtime/")}
    signature = sha((sha(source_bytes["MAG_REAL/scripts/wheels.json"])
                     + json.dumps(runtime_original, sort_keys=True)).encode("utf-8"))
    checked(signature == receipt["runtime_signature"], "PREPARED_RUNTIME_SIGNATURE_MATCHES_DELIVERED_INPUTS")
    checked(receipt["installed_environment"] == "env313_" + signature[:16], "PREPARED_ENVIRONMENT_NAME")
    wheels = json.loads(source_bytes["MAG_REAL/scripts/wheels.json"])
    wanted = {name: next(row["name"].split("-")[1] for row in wheels if row["name"].startswith(name + "-"))
              for name in ("numpy", "scipy", "torch")}
    for name, version in wanted.items():
        checked(receipt["runtime"][name].split("+", 1)[0] == version, "REPORTED_PACKAGE_BASE_VERSION_" + name)
    scope = json.loads(source_bytes["checked/scope.json"])
    cells = scope["cells"]
    r01 = [row for row in cells if row["task"] == "R01"]
    methods = sorted({row["method"] for row in r01})
    checked(len(methods) == 26 and len(cells) == 538, "DELIVERED_R01_26_AND_TOTAL_538_SCOPE")
    qualification = json.loads(source_bytes["MAG_REAL/science/methods.json"])
    admissions = {}
    for row in qualification:
        admissions[row["admission"]] = admissions.get(row["admission"], 0) + 1
    checked(len(qualification) == 122 and admissions.get("QUALIFIED", 0) == 0,
            "NO_SCIENTIFIC_QUALIFICATION_IN_DELIVERED_METHODS")
    pin = next(ast.literal_eval(node.value) for node in ast.parse(source_bytes["MAG_REAL/scripts/full_study_approval.py"])
        .body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
        and target.id == "REVIEWED_RELEASE_SHA256" for target in node.targets))
    checked(pin is None, "NO_APPROVED_SCIENTIFIC_RELEASE_PIN")
    suite_tree = ast.parse(source_bytes["scripts/check_r01_catalog_integration.py"])
    test_names = sorted(node.name for node in ast.walk(suite_tree)
                        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))
    checked(len(test_names) == 7, "DELIVERED_SUITE_HAS_SEVEN_GROUPS")
    graph_tree = ast.parse(source_bytes["scripts/check_r01_graph_adapters.py"])
    graphs = next([ast.literal_eval(key) for key in node.value.keys] for node in graph_tree.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "CONFIGS"
        for target in node.targets))
    approved = next(ast.literal_eval(node.value) for node in suite_tree.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "APPROVED_MODULES"
        for target in node.targets))
    return dict(commit=COMMIT, manifest_sha256=sha(manifest), verified_blobs=len(entries),
        verified_bytes=total, all_manifest_blobs_match_git=True, source_bindings=source_bindings,
        runtime_signature=signature, runtime_version_receipt=receipt["runtime"],
        runtime_version_evidence="native subprocess probe bound byte-for-byte to uploaded logs; no auditor-side native execution",
        wheel_package_base_versions=wanted,
        scope=dict(total_methods=len(qualification), total_cells=len(cells),
            r01_method_count=len(methods), r01_cells=len(r01), r01_methods=methods,
            admission_counts=admissions, approved_release_pin=pin,
            catalogue_adapters_exercised_by_successful_groups=sorted(graphs + ["KMeans-Pop", "KMeans-UserKNN", "RecentPop",
                "MultiDAE", "MultiVAE", "LightGCN", *approved]),
            additional_baseline="MostPopular", full_26_native_fit_claim=False,
            full_122_scientific_validation_claim=False), test_names=test_names)


def verify_observations(receipt, inner_raw, wrapper_raw, delivered):
    text = inner_raw.decode("utf-8")
    wrapper = wrapper_raw.decode("utf-8-sig")
    checked(inner_raw in wrapper_raw, "BOOT_CONTAINS_EXACT_COMPLETE_INNER_LOG_BYTES")
    checked(wrapper.count(text) == 1, "BOOT_HAS_SINGLE_INNER_LOG")
    before, after = wrapper.split(text)
    checked(before.startswith("TASK=R01_BOOT START=") and before.count("\n") == 2,
            "BOOT_EXPECTED_PREFIX")
    checked(after.startswith("END=") and after.count("\n") == 2, "BOOT_EXPECTED_SUFFIX")
    endings = re.findall(r"END=([^\r\n ]+) STATUS=([^ ]+) EXIT=(-?\d+)", wrapper)
    checked(len(endings) == 2 and all(status == "FAIL" and code == "1" for _, status, code in endings),
            "WRAPPER_AND_INNER_FAILURE_EXIT_AGREE", endings)
    checked(receipt["commit"] == COMMIT and receipt["status"] == "FAIL"
            and receipt["exit"] == receipt["child_exit"] == 1
            and receipt["error"] == "ChildFailure: CONTROL_EXIT 1", "RECEIPT_FAILURE_NOT_MASKED")
    checked(receipt["mode"] == "NATIVE_WINDOWS" and receipt["platform"] == receipt["runtime"]["platform"] == "Windows",
            "NATIVE_WINDOWS_MODE_AND_PLATFORM")
    checked(receipt["controller_python"] == receipt["runtime"]["python"] == "3.13.17"
            and receipt["runtime"] == dict(python="3.13.17", numpy="2.2.6", scipy="1.15.3",
                torch="2.8.0+cpu", platform="Windows", training_device="cpu"), "EXACT_REPORTED_NATIVE_RUNTIME")
    runtime_line = next(line for line in text.splitlines() if line.startswith("CONTROL R01_RUNTIME_JSON="))
    checked(json.loads(runtime_line.split("=", 1)[1]) == receipt["runtime"], "RUNTIME_PROBE_JSON_EQUALS_RECEIPT")
    checked("RELEASE_FILES 596 TEMP_EOL_NORMALIZED 0" in text, "NATIVE_COPY_596_NO_EOL_NORMALIZATION")
    checked(receipt["source_unchanged"] is True
            and "PASS verified source bytes and Git HEAD unchanged" in text, "SOURCE_UNCHANGED_RECEIPT_AND_LOG")
    checked(receipt["scientific_run"] == receipt["speed_measurement"] == "NOT_PERFORMED"
            and receipt["method_qualification"] == "UNCHANGED", "NO_SCIENTIFIC_RUN_OR_SPEED_PILOT_OR_ADMISSION")
    checked(receipt["production_state"] == "LIVE_STATE_DATABASES_NOT_OPENED"
            and receipt["study_datasets"] == "NOT_OPENED_FOR_TRAINING_OR_EVALUATION"
            and receipt["shipped_assets"] == "MANIFEST_BYTES_VERIFIED_AND_COPIED", "PRECISE_DATA_AND_STATE_SCOPE")
    results, active = {}, None
    for line in text.splitlines():
        if line.startswith("CONTROL test_"):
            active = line.split(" ", 2)[1]
            if line.endswith(" ... ok"):
                results[active], active = "OK", None
            elif line.endswith(" ... ERROR"):
                results[active], active = "ERROR", None
        elif line == "CONTROL ok" and active is not None:
            results[active], active = "OK", None
    checked(sorted(results) == delivered["test_names"], "ALL_SEVEN_OBSERVED_GROUPS_MATCH_DELIVERED_SUITE")
    checked(list(results.values()).count("OK") == 6 and list(results.values()).count("ERROR") == 1,
            "SIX_OK_ONE_ERROR_NOT_SEVEN_PASS")
    failed = "test_source_pins_and_interrupted_predictions_preserve_earlier_rows"
    checked(results.get(failed) == "ERROR" and "FAILED (errors=1)" in text,
            "INTERRUPTED_PREDICTIONS_GROUP_NOT_ACCEPTED")
    checked("in tearDown" in text and "self.tmp.cleanup()" in text
            and "PermissionError: [WinError 32]" in text and "partial.sqlite" in text,
            "OBSERVED_FAILURE_IS_PRIVATE_FIXTURE_TEARDOWN_FILE_LOCK")
    checked("COMMAND_ROLE scripts/check_r01_catalog_integration.py --include-neural -v" in text,
            "ONLY_REGISTERED_TINY_INTEGRATION_ENTRY_OBSERVED")
    start = datetime.fromisoformat(receipt["start_utc"])
    end = datetime.fromisoformat(receipt["end_utc"])
    boot_start = datetime.fromisoformat(re.search(r"TASK=R01_BOOT START=([^ ]+)", before).group(1))
    boot_end = datetime.fromisoformat(endings[-1][0])
    checked(abs((start - boot_start).total_seconds()) < 1 and abs((end - boot_end).total_seconds()) < 1,
            "UTC_AND_WRAPPER_PLUS07_CLOCKS_AGREE_TO_RECEIPT_SECOND")
    return dict(status="FAIL", exit=1, child_exit=1, tests=results,
        successful_groups=6, error_groups=1, total_groups=7,
        error_group=failed, error_phase="tearDown", observed_error="PermissionError WinError 32",
        affected_fixture_file="partial.sqlite", affected_scope="private synthetic control database",
        complete_windows_acceptance=False, scientific_run=False, speed_measurement=False,
        timeout_or_cancel_acceptance=False, optimizer_checkpoint_acceptance=False,
        start_utc=receipt["start_utc"], end_utc=receipt["end_utc"],
        start_moscow=start.astimezone(timezone(timedelta(hours=3))).isoformat(),
        end_moscow=end.astimezone(timezone(timedelta(hours=3))).isoformat(),
        no_new_tests_executed_by_auditor=True)


def write_report(result, stem):
    path = ROOT / "logs" / (stem + ".json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    observations = result.get("native_observation", {})
    lines = ["# Натурный R01: независимая проверка свидетельств", "",
        "## Вывод", "",
        "Проверка целостности приложенных свидетельств: **" + result["integrity_audit_status"] + "**.",
        "Натурный запуск выпуска 4948899: **FAIL, exit 1**. Завершились успешно шесть групп;",
        "одна группа получила ERROR в tearDown. Полная Windows-приёмка не состоялась.",
        "Научное исследование и измерение скорости не запускались. QUALIFIED не назначен.", "",
        "## Наблюдение", "",
        "Ошибка относится к удалению частной контрольной базы `partial.sqlite`: WinError 32.",
        "Трассировка указывает на `tearDown → self.tmp.cleanup()`. Эта группа сохраняет",
        "статус ERROR; её нельзя засчитать успешной по результатам остальных групп.",
        "Код дочернего процесса 1 сохранён контроллером и CMD-обёрткой. Ошибка не замаскирована.", "",
        "Время в Москве: " + observations.get("start_moscow", "unavailable") + " — " + observations.get("end_moscow", "unavailable") + ".", "",
        "## Целостность и выпуск", "",
        "ZIP содержит только `result.json` и `check.log`; CRC и безопасные имена проверены.",
        "JSON из ZIP побайтно совпадает с отдельным JSON. Архивный check.log — точный префикс",
        "отдельного журнала до итогового FAIL. Дополнение содержит только строки выдачи артефактов.",
        "Boot-журнал содержит весь отдельный журнал побайтно. Оба уровня сообщают FAIL / EXIT 1.",
        "Manifest SHA-256: `" + MANIFEST_SHA + "`.",
        "Все 596 файлов manifest сверены с неизменяемыми Git blobs коммита `" + COMMIT + "`.",
        "Подпись env313 пересчитана из wheels/original этого коммита. Она совпадает с квитанцией.", "",
        "## Среда и проверенный объём", "",
        "Полученный нативный probe: Windows, Python 3.13.17, NumPy 2.2.6, SciPy 1.15.3,",
        "Torch 2.8.0+cpu; выполнение CPU. Аудитор не исполнял Windows-библиотеки повторно.",
        "В выпуске зарегистрировано 26 маршрутов R01. Успешные группы использовали маленькие",
        "fixtures для 13 каталоговых адаптеров и baseline MostPopular, а также проверили",
        "метаданные полного R01-реестра. Это не натурная численная проверка всех 26 моделей.",
        "В научном реестре 122 метода, 538 ячеек; QUALIFIED=0, approved-release pin отсутствует.",
        "Исторические shipped assets прочитаны как байты для manifest/copy; производственные",
        "датасеты для обучения/оценки и действующие state-базы этим контролем не открывались",
        "согласно привязанным исходникам и квитанции. Отдельный системный монитор доступа не запускался.", "",
        "## Группы", "", "| Группа | Наблюдённый итог |", "|---|---|"]
    for name, status in observations.get("tests", {}).items():
        lines.append("| `" + name + "` | " + status + " |")
    lines += ["", "## Оригиналы", "",
        "Все четыре файла сохранены побайтно, с эксклюзивным созданием и проверкой SHA-256.",
        "Исходные вложения не изменены. Ниже указаны только относительные пути проекта.", "",
        "| Файл | Байты | SHA-256 |", "|---|---:|---|"]
    for row in result.get("originals", []):
        lines.append("| `" + row["preserved_path"] + "` | " + str(row["bytes"]) + " | `" + row["sha256"] + "` |")
    lines += ["", "## Ограничения и следующее действие", "",
        "Исправление времени жизни SQLite-соединения выполняется отдельно. Нужен целевой",
        "повтор исправленного Windows-контроля после публикации обновления. Этот аудит",
        "не выполнял модельные тесты, установки, сетевые операции или научные вычисления.",
        "Timeout/crash cleanup, восстановление optimizer, полный RAM/время исследования",
        "и OS-изоляция итоговых целей этим запуском не приняты.", "",
        "Машиночитаемая квитанция: `" + path.name + "`.", ""]
    md = path.with_suffix(".md")
    with md.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    print("AUDIT_JSON", path.relative_to(ROOT).as_posix())
    print("AUDIT_MD", md.relative_to(ROOT).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    args = parser.parse_args()
    source = args.input_dir or (ROOT.parent / "upload")
    if not all((source / name).is_file() for name in NAMES) and args.input_dir is None:
        source = DESTINATION
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    stem = "native_r01_4948899_audit_" + stamp
    result = dict(schema=1, purpose="Native R01 evidence integrity audit, not a control rerun",
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        audit_script=Path(__file__).relative_to(ROOT).as_posix(), audit_script_sha256=sha(Path(__file__).read_bytes()),
        integrity_audit_status="FAIL", native_acceptance="INCOMPLETE", checks=checks)
    exit_code = 1
    try:
        raw, result["originals"] = preserve(source)
        receipt_raw, log_raw, zip_raw, wrapper_raw = [raw[name] for name in NAMES]
        receipt = json.loads(receipt_raw)
        result["archive"] = verify_archive(zip_raw, receipt_raw, log_raw)
        result["delivered_release"] = verify_release(receipt)
        result["native_observation"] = verify_observations(receipt, log_raw, wrapper_raw, result["delivered_release"])
        for name in NAMES:
            checked((source / name).read_bytes() == raw[name], "ORIGINAL_ATTACHMENT_UNCHANGED_" + name)
        result["integrity_audit_status"] = "PASS"
        exit_code = 0
    except Exception as error:
        result["audit_error"] = type(error).__name__ + ": " + str(error)
        print("AUDIT_ERROR", result["audit_error"])
    finally:
        result["finish_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        result["passed_integrity_conditions"] = sum(row["status"] == "PASS" for row in checks)
        write_report(result, stem)
        print("EVIDENCE_INTEGRITY", result["integrity_audit_status"], "CONDITIONS", result["passed_integrity_conditions"])
        print("NATIVE_RESULT FAIL EXIT=1; SIX_OK_ONE_TEARDOWN_ERROR; WINDOWS_ACCEPTANCE_INCOMPLETE")
        print("SCIENTIFIC_RUN NOT_PERFORMED; NO_MODEL_TESTS_RERUN_BY_AUDITOR")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
