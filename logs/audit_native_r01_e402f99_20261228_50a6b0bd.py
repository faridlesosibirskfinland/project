"""Compact read-only audit of the e402f99 native Windows R01 capture.

Run with scripts/log_task.sh. Preserve the four originals byte-for-byte;
inspect ZIP and immutable Git blobs. Never run ML, tests or a scientific study.
No production files, existing evidence, Git history or admission are changed.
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
COMMIT = "e402f9980d769de43ab349445be123d9be3ebcd4"
MANIFEST_SHA = "899fabf19119c5cc408be62249be898fc2921eaedfae4ce161611cdc9f6ee094"
CAPTURE = "r01_windows_20261228T090601Z_ed61ce66"
BOOT = "r01_boot_20261228_160601_ef5422d5d3d8441f95054b23130e9315.log"
NAMES = (CAPTURE + ".json", CAPTURE + ".log", CAPTURE + ".zip", BOOT)
PRESERVED = ROOT / "logs/native_r01_e402f99_20261228"
GIT_ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")


def sha(content):
    return hashlib.sha256(content).hexdigest()


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, env=GIT_ENV,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60).stdout


def safe_path(name):
    path = PurePosixPath(name)
    return bool(path.parts) and not path.is_absolute() and ".." not in path.parts \
        and not any(character in name for character in ("\\", ":", "\0", "\r", "\n"))


def preserve(source):
    PRESERVED.mkdir(parents=True, exist_ok=True)
    need(not PRESERVED.is_symlink(), "PRESERVATION_DIRECTORY_IS_LINK")
    raw, records = {}, []
    for name in NAMES:
        path = source / name
        need(path.is_file() and not path.is_symlink(), "SOURCE_NOT_ORDINARY: " + name)
        before = path.stat()
        value = path.read_bytes()
        after = path.stat()
        need((before.st_ino, before.st_size, before.st_mtime_ns)
             == (after.st_ino, after.st_size, after.st_mtime_ns), "SOURCE_CHANGED: " + name)
        target = PRESERVED / name
        try:
            with target.open("xb") as output:
                output.write(value)
            action = "EXCLUSIVE_COPY_CREATED"
        except FileExistsError:
            need(target.is_file() and not target.is_symlink(), "EXISTING_COPY_NOT_ORDINARY: " + name)
            action = "EXISTING_IDENTICAL_COPY_REUSED"
        need(target.read_bytes() == value, "PRESERVED_COPY_DIFFERS: " + name)
        raw[name] = value
        records.append(dict(path=target.relative_to(ROOT).as_posix(), bytes=len(value),
                            sha256=sha(value), preservation=action))
        print("PRESERVED", name, "BYTES", len(value), "SHA256", sha(value), action)
    return raw, records


def archive_bindings(zip_raw, json_raw, log_raw, boot_raw):
    need(zip_raw.startswith(b"PK\x03\x04"), "ZIP_LOCAL_HEADER")
    with zipfile.ZipFile(io.BytesIO(zip_raw)) as archive:
        infos = archive.infolist()
        names = [entry.filename for entry in infos]
        need(len(infos) == 2 and set(names) == {"result.json", "check.log"}, "ZIP_MEMBER_SET")
        need(len({name.casefold() for name in names}) == 2, "ZIP_DUPLICATE_OR_CASE_COLLISION")
        need(sum(entry.file_size for entry in infos) <= 16 * 1024**2, "ZIP_EXPANSION_LIMIT")
        bodies, members = {}, []
        for entry in infos:
            need(safe_path(entry.filename) and safe_path(entry.orig_filename)
                 and not entry.is_dir() and not entry.flag_bits & 1, "ZIP_UNSAFE_OR_ENCRYPTED_MEMBER")
            need(stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG), "ZIP_NONREGULAR_MEMBER")
            body = archive.read(entry)
            need(len(body) == entry.file_size and (zlib.crc32(body) & 0xFFFFFFFF) == entry.CRC,
                 "ZIP_CRC_OR_SIZE: " + entry.filename)
            bodies[entry.filename] = body
            members.append(dict(name=entry.filename, bytes=entry.file_size, crc32=f"{entry.CRC:08x}", sha256=sha(body)))
        need(archive.testzip() is None, "ZIP_TESTZIP_CRC")
        need(bodies["result.json"] == json_raw, "ZIP_RECEIPT_NOT_EXACT_SEPARATE_JSON")
        prefix = bodies["check.log"]
        need(log_raw.startswith(prefix), "ZIP_LOG_NOT_EXACT_SEPARATE_LOG_PREFIX")
        need(prefix.endswith(b"STATUS=PASS_NATIVE_COMPONENTS EXIT=0\r\n"), "ZIP_LOG_FINAL_STATUS")
        expected_footer = ("SEND_ARCHIVE=logs/" + CAPTURE + ".zip\r\n"
            "RECEIPT=logs/" + CAPTURE + ".json\r\n"
            "SEND_LOG=logs/" + CAPTURE + ".log\r\n"
            "No scientific admission, full-data runtime estimate or researcher acceptance is granted.\r\n").encode("utf-8")
        need(log_raw[len(prefix):] == expected_footer, "SEPARATE_LOG_UNEXPECTED_FOOTER")
    need(boot_raw.count(log_raw) == 1, "BOOT_NOT_EXACT_SINGLE_INNER_LOG")
    boot_text = boot_raw.decode("utf-8-sig")
    before, after = boot_text.split(log_raw.decode("utf-8"))
    need(before.startswith("TASK=R01_BOOT START=") and before.count("\n") == 2, "BOOT_PREFIX")
    need(after.startswith("END=") and after.count("\n") == 2
         and after.endswith("BOOT_LOG=logs\\" + BOOT + "\r\n"), "BOOT_FOOTER")
    endings = re.findall(r"END=([^\r\n ]+) STATUS=([^ ]+) EXIT=(-?\d+)", boot_text)
    need(len(endings) == 2 and all(status == "PASS_NATIVE_COMPONENTS" and code == "0"
         for _, status, code in endings), "BOOT_INNER_STATUS_DISAGREEMENT")
    return dict(status="PASS", member_count=2, members=members, crc_verified=True,
        safe_member_names=True, extracted=False, separate_json_byte_exact=True,
        zip_log_exact_prefix_bytes=len(prefix), expected_separate_log_footer_bytes=len(expected_footer),
        boot_contains_exact_complete_log=True, wrapper_status="PASS_NATIVE_COMPONENTS", wrapper_exit=0)


def delivered_release(receipt):
    need(git("rev-parse", COMMIT + "^{commit}").strip().decode() == COMMIT, "DELIVERED_COMMIT_MISSING")
    manifest = git("show", COMMIT + ":SHA256SUMS")
    need(sha(manifest) == MANIFEST_SHA == receipt["manifest_sha256"], "MANIFEST_SHA256_MISMATCH")
    manifest_rows = []
    for line in manifest.decode("utf-8").splitlines():
        need(re.fullmatch(r"[0-9a-f]{64}  .+", line) is not None, "MANIFEST_SYNTAX")
        digest, name = line[:64], line[66:]
        need(safe_path(name), "MANIFEST_PATH: " + name)
        manifest_rows.append((name, digest))
    need(len(manifest_rows) == len({name for name, _ in manifest_rows}) == receipt["checked_source_files"] == 597,
         "MANIFEST_COUNT_OR_DUPLICATES")
    tree = {}
    for item in git("ls-tree", "-r", "-z", "--full-tree", COMMIT).split(b"\0"):
        if item:
            header, name = item.split(b"\t", 1)
            tree[name.decode()] = tuple(value.decode() for value in header.split(b" "))
    retain = {"MAG_REAL/scripts/wheels.json", "MAG_REAL/scripts/original.json", "checked/scope.json",
        "MAG_REAL/science/methods.json", "MAG_REAL/scripts/full_study_approval.py",
        "scripts/check_r01_catalog_integration.py", "scripts/check_r01_graph_adapters.py"}
    selected = retain | {"scripts/check_r01_windows.py", "CHECK_R01.cmd"}
    content, bindings, total_bytes = {}, {}, 0
    process = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, env=GIT_ENV,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for name, expected in manifest_rows:
            need(name in tree and tree[name][0] in ("100644", "100755") and tree[name][1] == "blob",
                 "MANIFEST_NOT_REGULAR_GIT_BLOB: " + name)
            process.stdin.write((COMMIT + ":" + name + "\n").encode())
            process.stdin.flush()
            header = process.stdout.readline().strip().split()
            need(len(header) == 3 and header[1] == b"blob", "GIT_BATCH_HEADER: " + name)
            length = remaining = int(header[2])
            digest, chunks = hashlib.sha256(), []
            while remaining:
                part = process.stdout.read(min(1024**2, remaining))
                need(bool(part), "TRUNCATED_GIT_BLOB: " + name)
                digest.update(part)
                if name in retain:
                    chunks.append(part)
                remaining -= len(part)
            need(process.stdout.read(1) == b"\n", "GIT_BATCH_SEPARATOR")
            need(digest.hexdigest() == expected, "DELIVERED_FILE_SHA_MISMATCH: " + name)
            total_bytes += length
            if name in retain:
                content[name] = b"".join(chunks)
            if name in selected:
                bindings[name] = expected
        process.stdin.close()
        need(process.wait(timeout=10) == 0, "GIT_BATCH_EXIT")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None and not stream.closed:
                stream.close()
    original = json.loads(content["MAG_REAL/scripts/original.json"])
    runtime_original = {key: value for key, value in original.items() if key.startswith("runtime/")}
    signature = sha((sha(content["MAG_REAL/scripts/wheels.json"])
                     + json.dumps(runtime_original, sort_keys=True)).encode())
    need(signature == receipt["runtime_signature"], "RUNTIME_SIGNATURE_MISMATCH")
    need(receipt["installed_environment"] == "env313_" + signature[:16], "RUNTIME_ENVIRONMENT_NAME")
    wheels = json.loads(content["MAG_REAL/scripts/wheels.json"])
    versions = {name: next(row["name"].split("-")[1] for row in wheels if row["name"].startswith(name + "-"))
                for name in ("numpy", "scipy", "torch")}
    for name, version in versions.items():
        need(receipt["runtime"][name].split("+", 1)[0] == version, "REPORTED_PACKAGE_VERSION: " + name)
    cells = json.loads(content["checked/scope.json"])["cells"]
    r01_methods = {row["method"] for row in cells if row["task"] == "R01"}
    methods = json.loads(content["MAG_REAL/science/methods.json"])
    admissions = {}
    for row in methods:
        admissions[row["admission"]] = admissions.get(row["admission"], 0) + 1
    pin = next(ast.literal_eval(node.value) for node in ast.parse(content["MAG_REAL/scripts/full_study_approval.py"]).body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "REVIEWED_RELEASE_SHA256"
        for target in node.targets))
    need(len(cells) == 538 and len(r01_methods) == 26 and len(methods) == 122
         and admissions == {"PENDING": 122} and pin is None, "SCIENTIFIC_SCOPE_OR_ADMISSION_CHANGED")
    suite_tree = ast.parse(content["scripts/check_r01_catalog_integration.py"])
    test_names = sorted(node.name for node in ast.walk(suite_tree)
                        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))
    approved = next(ast.literal_eval(node.value) for node in suite_tree.body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "APPROVED_MODULES"
        for target in node.targets))
    graphs = next([ast.literal_eval(key) for key in node.value.keys]
        for node in ast.parse(content["scripts/check_r01_graph_adapters.py"]).body
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "CONFIGS"
        for target in node.targets))
    need(len(test_names) == 7, "NATIVE_SUITE_GROUP_COUNT")
    need(content["scripts/check_r01_catalog_integration.py"].count(b"with closing(sqlite3.connect(path)) as db:") == 3,
         "DELIVERED_SQLITE_CLOSURE_FIX_NOT_PRESENT")
    print("DELIVERED_MANIFEST_PASS", "FILES", len(manifest_rows), "BYTES", total_bytes, "MISMATCHES", 0)
    return dict(commit=COMMIT, manifest_sha256=MANIFEST_SHA, verified_files=len(manifest_rows),
        verified_bytes=total_bytes, mismatches=[], all_files_regular_git_blobs=True,
        selected_source_sha256=bindings, runtime_signature=signature, installed_environment=receipt["installed_environment"],
        wheel_package_base_versions=versions, test_names=test_names,
        fixed_sqlite_scopes=3, scope=dict(r01_registry_methods=26, total_registry_methods=122,
            total_cells=538, admission_counts=admissions, approved_release_pin=None,
            tiny_fixture_adapters=sorted(graphs + ["KMeans-Pop", "KMeans-UserKNN", "RecentPop",
                "MultiDAE", "MultiVAE", "LightGCN", *approved]), baseline="MostPopular",
            all_26_numerically_validated=False, scientific_122_admitted=False))


def observations(receipt, log_raw, boot_raw, release):
    need(receipt["commit"] == COMMIT and receipt["status"] == "PASS_NATIVE_COMPONENTS"
         and type(receipt["exit"]) is int and receipt["exit"] == 0
         and type(receipt["child_exit"]) is int and receipt["child_exit"] == 0,
         "NATIVE_PASS_EXIT_NOT_CONFIRMED")
    need(receipt.get("isolated_copy_cleanup") == "COMPLETE" and receipt["source_unchanged"] is True,
         "CLEANUP_OR_SOURCE_PRESERVATION_NOT_CONFIRMED")
    need(receipt.get("native_owner_acceptance") == "NOT_RECORDED", "OWNER_ACCEPTANCE_FIELD_CHANGED")
    need(receipt["scientific_run"] == receipt["speed_measurement"] == "NOT_PERFORMED"
         and receipt["method_qualification"] == "UNCHANGED", "SCIENCE_OR_SPEED_SCOPE_CHANGED")
    need(receipt["production_state"] == "LIVE_STATE_DATABASES_NOT_OPENED"
         and receipt["study_datasets"] == "NOT_OPENED_FOR_TRAINING_OR_EVALUATION"
         and receipt["shipped_assets"] == "MANIFEST_BYTES_VERIFIED_AND_COPIED", "DATA_SCOPE_CHANGED")
    expected_runtime = dict(python="3.13.17", numpy="2.2.6", scipy="1.15.3",
                            torch="2.8.0+cpu", platform="Windows", training_device="cpu")
    need(receipt["runtime"] == expected_runtime and receipt["controller_python"] == "3.13.17"
         and receipt["mode"] == "NATIVE_WINDOWS" and receipt["platform"] == "Windows", "REPORTED_NATIVE_RUNTIME")
    text = log_raw.decode("utf-8")
    runtime_line = next(line for line in text.splitlines() if line.startswith("CONTROL R01_RUNTIME_JSON="))
    need(json.loads(runtime_line.split("=", 1)[1]) == expected_runtime, "LOG_RUNTIME_RECEIPT_MISMATCH")
    need("RELEASE_FILES 597 TEMP_EOL_NORMALIZED 0" in text
         and "PASS verified source bytes and Git HEAD unchanged" in text,
         "NATIVE_MANIFEST_OR_PRESERVATION_LOG")
    need("COMMAND_ROLE scripts/check_r01_catalog_integration.py --include-neural -v" in text,
         "UNEXPECTED_NATIVE_ENTRY")
    results, active = {}, None
    for line in text.splitlines():
        if line.startswith("CONTROL test_"):
            active = line.split(" ", 2)[1]
            if line.endswith(" ... ok"):
                results[active], active = "OK", None
            elif line.endswith((" ... ERROR", " ... FAIL")):
                results[active], active = "ERROR", None
        elif line == "CONTROL ok" and active is not None:
            results[active], active = "OK", None
    need(sorted(results) == release["test_names"] and all(value == "OK" for value in results.values()),
         "SEVEN_OK_GROUPS_NOT_CONFIRMED")
    need("CONTROL Ran 7 tests in " in text and "\r\nCONTROL OK\r\n" in text
         and not any(word in text for word in ("Traceback (", "WinError 32", "FAILED (", "CONTROL_EXIT")),
         "NATIVE_SUITE_SUMMARY_OR_REMAINING_ERROR")
    start, end = [datetime.fromisoformat(receipt[key]) for key in ("start_utc", "end_utc")]
    wrapper = boot_raw.decode("utf-8-sig")
    wrapper_start = datetime.fromisoformat(re.search(r"TASK=R01_BOOT START=([^ ]+)", wrapper).group(1))
    wrapper_end = datetime.fromisoformat(re.findall(r"END=([^ ]+) STATUS=PASS_NATIVE_COMPONENTS EXIT=0", wrapper)[-1])
    need(abs((start-wrapper_start).total_seconds()) < 1 and abs((end-wrapper_end).total_seconds()) < 1,
         "UTC_VS_WRAPPER_PLUS07_TIME_BINDING")
    return dict(status="PASS_NATIVE_COMPONENTS", exit=0, child_exit=0,
        native_mode="NATIVE_WINDOWS", runtime=expected_runtime, groups=results,
        groups_passed=7, groups_failed=0, isolated_copy_cleanup="COMPLETE", source_unchanged=True,
        previous_error_group_now_ok="test_source_pins_and_interrupted_predictions_preserve_earlier_rows",
        native_owner_acceptance="NOT_RECORDED", scientific_run="NOT_PERFORMED",
        speed_measurement="NOT_PERFORMED", method_qualification="UNCHANGED",
        start_utc=receipt["start_utc"], end_utc=receipt["end_utc"],
        start_moscow=start.astimezone(timezone(timedelta(hours=3))).isoformat(),
        end_moscow=end.astimezone(timezone(timedelta(hours=3))).isoformat(),
        limitations=["tiny synthetic controls; not all 26 numerical models or 122 scientific methods",
            "runtime versions originate from the bound native subprocess probe, not auditor-side execution",
            "ordinary cleanup completed; forced timeout/crash and optimizer checkpoint acceptance not established",
            "no full-data memory/time estimate or OS-isolated final-label acceptance",
            "owner acceptance remains NOT_RECORDED"])


def report(result, stem):
    path = ROOT / "logs" / (stem + ".json")
    with path.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    lines = ["# Натурный R01 e402f99: независимая сверка", "",
             "Статус аудита целостности: **" + result["audit_status"] + "**.", ""]
    if result["audit_status"] == "PASS":
        native, release = result["native"], result["release"]
        lines += ["## Наблюдённый результат", "",
            "**PASS_NATIVE_COMPONENTS / EXIT 0. Все семь групп завершились OK.**",
            "Дочерний процесс вернул 0. Временная копия очищена: `isolated_copy_cleanup=COMPLETE`.",
            "Прежняя проблемная группа сохранности/возобновления прогнозов прошла; WinError 32 не повторился.",
            "Исходные файлы и HEAD согласно связанным журналу и квитанции остались неизменными.",
            "Время в Москве: " + native["start_moscow"] + " — " + native["end_moscow"] + ".", "",
            "## Целостность и привязка", "",
            "Четыре оригинала сохранены побайтно с эксклюзивным созданием и проверкой SHA-256.",
            "ZIP содержит только `result.json` и `check.log`; имена, типы, размеры и CRC проверены.",
            "Архивный JSON совпал с отдельным JSON. Архивный журнал — точный префикс отдельного",
            "журнала; дополнение содержит только ожидаемые строки выдачи артефактов. Boot-журнал",
            "включает весь отдельный журнал побайтно и сохраняет PASS/0.",
            "Все **597 файлов** manifest сверены с Git-коммитом `" + COMMIT + "`.",
            "Manifest SHA-256: `" + MANIFEST_SHA + "`.",
            "Подпись `" + release["runtime_signature"] + "` пересчитана по wheels/original этого выпуска.", "",
            "## Среда и точный объём", "",
            "Нативный probe: Windows, Python 3.13.17, NumPy 2.2.6, SciPy 1.15.3, Torch 2.8.0+cpu; CPU.",
            "Проверены малые синтетические fixtures для 13 каталоговых адаптеров и baseline MostPopular,",
            "а также метаданные 26 маршрутов R01. Это не численная приёмка всех 26 моделей.",
            "В научном реестре по-прежнему 122 PENDING, QUALIFIED=0, approved-release pin отсутствует.",
            "Научное исследование и измерение скорости не запускались. Живые базы серии и полные",
            "исследовательские данные не использовались для обучения/оценки; shipped assets читались",
            "как байты manifest/copy. Аудитор не запускал дополнительный системный монитор доступа.", "",
            "## Границы принятия", "",
            "Натурный успех текущего компонентного контроля подтверждён. Поле",
            "`native_owner_acceptance=NOT_RECORDED` сохранено без изменения.",
            "Это не разрешение научной очереди 122 методов. Полный RAM/время исследования,",
            "forced timeout/crash cleanup, optimizer checkpoint и OS-изоляция итоговых целей",
            "не приняты этим обычным успешным запуском.", "",
            "## Семь групп", "", "| Группа | Итог |", "|---|---|"]
        for name, status in native["groups"].items():
            lines.append("| `" + name + "` | " + status + " |")
    else:
        lines += ["Аудит не завершён: `" + result.get("audit_error", "unknown") + "`.",
                  "Непроверенные выводы о натурном результате не выдаются."]
    lines += ["", "## Оригиналы", "", "| Файл | Байты | SHA-256 |", "|---|---:|---|"]
    for item in result.get("originals", []):
        lines.append("| `" + item["path"] + "` | " + str(item["bytes"]) + " | `" + item["sha256"] + "` |")
    lines += ["", "Обучение, модельные тесты, установки и сеть в этом аудите не выполнялись.",
              "Производственные файлы, протокол, допуск и Git не изменены.",
              "Компактная JSON-квитанция: `" + path.name + "`.", ""]
    with path.with_suffix(".md").open("x", encoding="utf-8") as output:
        output.write("\n".join(lines))
    print("AUDIT_JSON", path.relative_to(ROOT).as_posix())
    print("AUDIT_MD", path.with_suffix(".md").relative_to(ROOT).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    args = parser.parse_args()
    source = args.input_dir or ROOT.parent / "upload"
    if args.input_dir is None and not all((source/name).is_file() for name in NAMES):
        source = PRESERVED
    stem = "native_r01_e402f99_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    result = dict(schema=1, purpose="Compact native R01 evidence audit; no training/test rerun",
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), audit_status="FAIL",
        audit_script=Path(__file__).relative_to(ROOT).as_posix(), audit_script_sha256=sha(Path(__file__).read_bytes()),
        test_reruns=0, production_edits=False, git_mutations=False)
    exit_code = 1
    try:
        raw, result["originals"] = preserve(source)
        receipt_raw, log_raw, zip_raw, boot_raw = [raw[name] for name in NAMES]
        receipt = json.loads(receipt_raw)
        result["archive_binding"] = archive_bindings(zip_raw, receipt_raw, log_raw, boot_raw)
        result["release"] = delivered_release(receipt)
        result["native"] = observations(receipt, log_raw, boot_raw, result["release"])
        need(all((source/name).read_bytes() == raw[name] for name in NAMES), "ORIGINAL_ATTACHMENT_CHANGED_DURING_AUDIT")
        result["audit_status"] = "PASS"
        exit_code = 0
    except Exception as error:
        result["audit_error"] = type(error).__name__ + ": " + str(error)
        print("AUDIT_ERROR", result["audit_error"])
    finally:
        result["finish_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        report(result, stem)
        print("EVIDENCE_AUDIT", result["audit_status"])
        if result["audit_status"] == "PASS":
            print("NATIVE_RESULT PASS_NATIVE_COMPONENTS EXIT=0 CHILD_EXIT=0 GROUPS=7_OK CLEANUP=COMPLETE")
            print("OWNER_ACCEPTANCE NOT_RECORDED; SCIENTIFIC_RUN NOT_PERFORMED; SCIENTIFIC_ADMISSION UNCHANGED")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
