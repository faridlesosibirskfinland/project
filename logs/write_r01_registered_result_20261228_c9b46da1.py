"""Record completed limited F08 storage/factory work and its exact evidence."""
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import uuid

root = Path(__file__).resolve().parents[1]
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
suffix = uuid.uuid4().hex[:8]
print("PURPOSE: record limited F08 lazy registered R01 factory and cache delivery")
files = ["MAG_REAL/scripts/full_study_executor.py", "MAG_REAL/scripts/r01_registered_block.py",
         "scripts/check_r01_registered_storage.py"]
pins = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
review_path = "logs/r01_registered_independent_review_20261228T075105Z_5e110d0c.json"
review = json.loads((root / review_path).read_text(encoding="utf-8"))
logs = ["logs/r01_registered_storage_20261228_104233_0pa0h3.log",
        "logs/r01_registered_storage_recovery_20261228_104319_zFlEn2.log",
        "logs/r01_registered_constructor_stop_20261228_104401_q3Azc3.log",
        "logs/r01_registered_commit_source_guard_20261228_104440_5zSMGJ.log",
        "logs/r01_registered_review_fix_20261228_104804_sHmSwW.log",
        "logs/r01_registered_validation_binding_20261228_104933_Fk9mmF.log"]
for path in logs:
    assert (root / path).is_file()
result = {
    "schema": 1, "status": "PASS_COMPONENT_ONLY", "purpose": "Limited F08 lazy data materialization",
    "source_sha256": pins, "runtime": {"python": platform.python_version(), "platform": platform.system(),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")}},
    "implemented": ["Stable registered factory object and methods, no event/truth/cache read for 68 constructed blocks",
        "Eager complete settings/pin structure and selected dependency-metadata checks, without Torch import",
        "First actual operation imports/opens immutable EventRows under state/full_study/R01/profile",
        "Whole registered source SHA and exact row count checks retained; cooperative source hashing and bounded raw line reads",
        "Create-only commit receipt and UUID SQLite files; interrupted orphan files retained, no cache overwrite",
        "Cache reopen verifies original source SHA, receipt checksum/identity and full SQLite file SHA",
        "Construction and subsequent operation stop callbacks propagate to row import, SQL and streaming digests",
        "Private truth callback creates/opens truth only after real R01 durable prediction barrier",
        "Backend/service/input/view/settings/runtime references protected; dynamic truth cache bound to actual source store"],
    "distinct_control_groups": 13,
    "execution_note": "Groups executed in focused subsets; affected groups repeated only after concrete fixes. First run had two passing groups and six NameError failures; failed groups subsequently passed.",
    "control_logs": logs, "independent_review": review_path,
    "closed_findings": [
        {"finding": "Stale identity() name left after source-reader refactor", "evidence": logs[0], "fixed_evidence": logs[1]},
        {"finding": "Source change after reader exhaustion but before cache commit", "fixed_evidence": logs[3]},
        {"finding": "Backend EventRows substitution accepted by method-only binding", "evidence": "logs/r01_registered_input_binding_review_20261228_104630_uCO3ij.log", "fixed_evidence": logs[4]},
        {"finding": "Validation service method shadowing", "evidence": "logs/r01_registered_validation_method_review_20261228_104907_Vr23Fn.log", "fixed_evidence": logs[5]}
    ],
    "scientific_parameters_changed": False, "scientific_admission_granted": False,
    "full_datasets_run": False, "pilot_run": False, "native_windows_acceptance": False,
    "os_isolation_claimed": False, "model_checkpoint_F08_closed": False,
    "commit_push_manifest_by_this_agent": False
}
base = root / "logs" / ("r01_registered_storage_result_" + stamp + "_" + suffix)
base.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
note = """# R01: отложенная загрузка зарегистрированных событий

## Результат

`build_registered_r01` возвращает устойчивый объект `RegisteredR01Block`. Создание объекта проверяет полный набор настроек, все три pin, границы ресурсов и наличие метаданных выбранных зависимостей. Модели Torch не импортируются. Сами события, тестовые ответы и кэши при открытии сайта не читаются. Контроль создания 68 объектов подтвердил отсутствие такого ввода-вывода.

При первом реальном `prepare`, либо при восстановлении на следующем этапе, блок получает `EventRows`. Входы сохраняются под `state/full_study/R01/<profile>/events`. Имя commit-квитанции зависит от зарегистрированной спецификации, источника, роли, подписи кода и плана. SQLite-файл имеет уникальный суффикс. Создание commit использует create-only hardlink; существующие файлы не перезаписываются. Если процесс остановлен после публикации SQLite, но до commit, оставшийся файл не принимается за завершённый кэш и не удаляется. Новый запуск создаёт другой файл.

Открытие готового кэша проверяет SHA исходного JSONL, checksum и точную привязку квитанции, полный SHA SQLite и метаданные EventRows. Исходный reader сохраняет проверку всего файла до и после чтения, точного числа строк и изменения файла. Обнаруженное изменение приводит к отказу, а не пересозданию поверх существующих данных. Свежий запуск не разбирает уже импортированные JSONL-строки повторно; source SHA проверяется потоково.

## Граница тестовых ответов

Truth pin проверяется структурно при создании объекта. Файл truth не открывается и не хешируется до вызова приватного reader из R01Block. В контрольном полном цикле первое открытие truth произошло только после сохранения `prediction_set` со всеми выбранными методами и seeds. После завершения результата новый объект восстановил outcomes и analysis без нового обучения, разбора JSONL или открытия truth. Это защита порядка операций в приложении; системная изоляция здесь не реализована.

## Остановка и привязки

Переданный stop действует при импорте, хешировании, SQL-проходах constructor и выполнении этапа. `max_seconds` охватывает и материализацию. `max_bytes` обязателен: reader ограничивает одну сырую строку и буфер хеширования; EventRows/backend отдельно ограничивают свои массивы. Это не предел RSS процесса.

Внешний FullStudyExecutor видит неизменный объект и те же методы до и после загрузки. Дополнительно закреплены методы реального backend, объект и методы validation service, ссылки и bindings исходных EventRows/окон, validation-настройки и фактический truth-cache. Замена данных или подмена validation-метода отклоняется до выполнения. Ранний preflight package metadata сохранён; версии backend должны совпасть с первоначальным снимком.

## Доказательства

13 различных групп проверены целевыми прогонами. Проверены: 68 объектов без чтения входов; неверные обязательные настройки/pins; реальный validate→freeze→predictions→truth→analysis; повторное открытие; остановка до импорта и внутри constructor; незавершённый commit; повреждение источника/SQLite/квитанции; замена EventRows и validation-методов; отсутствие зависимостей; изменение dependency metadata; отказ при явном max_bytes=1.

Первый запуск сохранил шесть ошибок NameError из-за оставшегося старого вызова identity() после рефакторинга. Вызов удалён, все затронутые группы прошли. Независимый обзор дополнительно обнаружил и помог закрыть две подмены: входного EventRows и методов validation. Отрицательные журналы сохранены. Успешные наборы не повторялись без конкретного изменения.

Итог независимого обзора: `logs/r01_registered_independent_review_20261228T075105Z_5e110d0c.json`. Точные SHA и полные ссылки на журналы находятся в соседнем JSON результата.

## Предел выполненного

Это ограниченная инженерная часть F08. Численные научные настройки, gate 122/122, модели и датасеты не изменены. Полное исследование, новый пилот и натурная Windows-проверка не запускались. Checkpoint нейронной модели/optimizer этим изменением не добавлен. Коммиты, push, manifest и финальную поставку выполняет root.
"""
base.with_suffix(".md").write_text(note, encoding="utf-8")
print("RESULT_JSON:", base.with_suffix(".json").relative_to(root))
print("RESULT_MD:", base.with_suffix(".md").relative_to(root))
print("SOURCE_SHA256:", json.dumps(pins, sort_keys=True))
print("STATUS: PASS; documentation and evidence only")
