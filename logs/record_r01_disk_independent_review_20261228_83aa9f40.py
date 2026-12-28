"""Record independent review of integration/SQL evaluation, with exact artifacts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
base = root / "logs" / ("r01_disk_independent_review_"
    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
code = ["MAG_REAL/scripts/" + name for name in (
    "executor_core.py", "r01_block.py", "validation_core.py", "outcome_core.py", "r01_sql_metrics.py")]
tests = ["scripts/check_r01_disk_integration.py", "scripts/check_r01_sql_metrics.py", "scripts/check_r01_block.py"]
logs = ["logs/" + name for name in (
    "r01_disk_integration_20261228_104318_jp9nh8.log",
    "r01_disk_receipt_control_20261228_104405_CrJ2oU.log",
    "r01_storage_legacy_controls_20261228_104318_4sHGnq.log",
    "r01_legacy_budget_controls_20261228_104405_9zO83F.log",
    "r01_disk_stop_binding_controls_20261228_104752_TGaXug.log",
    "r01_read_stop_legacy_controls_20261228_104752_zZcFKP.log",
    "r01_sql_metrics_20261228_104421_97mif2.log",
    "r01_sql_metrics_cancel_fix_20261228_104454_TnL8mg.log",
    "r01_cached_truth_binding_probe_20261228_104930_YI08pT.log",
    "r01_truth_cache_binding_reviewfix_20261228_105040_9U0SIQ.log",
)]
receipt = dict(schema=1, status="PASS_AFTER_TARGETED_FIXES", reviewer="third_archive_audit",
    scope="Root R01 EventRows integration and separate-agent SQL metrics",
    source_sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in code + tests},
    evidence_sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in logs},
    only_new_control_run_by_reviewer="test_accepted_truth_cache_cannot_be_substituted_between_outcomes",
    complete_suites_repeated=False, windows_acceptance=False, isolation_established=False,
    scientific_admission_changed=False, whole_process_ram_proven=False,
    findings_closed=[
        {"id": "READ_STOP_VS_DENIED_FIT", "fix": "Independent read_stop at production call sites; completed cache still does not fit"},
        {"id": "CACHED_TRUTH_REPLACEMENT", "fix": "Accepted truth object reference and binding pinned and checked before new/cached outcomes"},
    ])
base.with_suffix(".json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
base.with_suffix(".md").write_text("""# Независимое ревью интеграции дискового R01

Итог: PASS после двух целевых исправлений. Проверены root-изменения
executor_core.predict_catalog, R01Block, validation_core, outcome_core и реализация
r01_sql_metrics другого агента. Собственный EventStore автора этого обзора не
объявляется независимо проверенным данным документом; его отдельное ревью выполнял root.
SHA просмотренных файлов и журналов находятся в соседнем JSON.

## Что подтверждено

- Для EventRows отсутствуют прежние list/tuple/Counter materialization источников.
  History multiset, type/window/resource checks и canonical digest сохраняют прежние
  значения на контрольных данных. Численные результаты и per-user metric SHA
  совпадают с list-путём; provenance receipts сохраняют реальные отличия времени.
- Полный catalog строится только после проверки, что checkpoint ещё не завершён.
  Completed cache возвращается без fit и без повторного catalog. Hash/source guards
  остаются обязательными; завершённый cache не разрешает игнорировать замену данных.
- read_stop отделён от запрещающего обучение stop. Production callers передают
  фактическую отмену в чтение окна, SQL count, потоковый hash и checkpoint rows.
  Sealed prediction_set по-прежнему передаёт stop=True для запрета нового fit.
- R01Block хранит фиксированные ссылки и bindings training/validation view и settings.
  Замена этих объектов либо изменение backing-файла отвергаются до возврата квитанции.
- Истина впервые читается после durable prediction_set для всех методов/seed блока.
  SQL-метрики получают явно переданные past/truth EventRows. Final truth не читается
  при конструировании EventRows training, подготовке или validation.

## Подтверждённый контрпример и исправление truth cache

После первого допустимого outcome private `_truth_memory[(rid,freeze)]` можно было
заменить другим корректным EventRows того же окна. Старый cache-hit проверял только
окно/файл и выдавал новые метрики под исходным truth SHA. Реальный synthetic блок
показал eligible=5 перед заменой и eligible=4 после неё; reported SHA остался исходным.
Доказательство: `logs/r01_cached_truth_binding_probe_20261228_104930_YI08pT.log`.

Root добавил `_truth_bindings` с исходной ссылкой и digest(binding), а также
`_check_truth_memory` в `_session` и `_truth`. Теперь проверка выполняется и до
нового outcome, и до возврата сохранённого outcome. Повторный hash всех меток для
каждого seed не требуется. Новый targeted test отвергает оба обращения после
подмены; после восстановления исходного объекта снова получает eligible=5 и
сохраняет единственное чтение истины.

Независимо выполнен только этот новый тест:
`logs/r01_truth_cache_binding_reviewfix_20261228_105040_9U0SIQ.log`, PASS / 0.
Прежние complete suites повторно не запускались.

## SQL-оценщик

Сохранены полный исторический каталог, исключение всех просмотренных объектов,
positive training users, dedup целевых объектов, nDCG/Recall, canonical user order
и paired SHA. Неподходящие users/ranks отклоняются с согласованным приоритетом
ошибок. Negative-only каталог и пользователи без eligible truth проверены.
Источники открыты mode=ro; пары/labels/ranks хранятся во временных SQL-таблицах.
collect расширяется только после успешного выхода из обоих source guards.

Прочитаны код, восемь контрольных групп и журналы `r01_sql_metrics_...97mif2.log`
(семь PASS, выявлен nested-cancellation defect) и
`r01_sql_metrics_cancel_fix_...TnL8mg.log` (исправленная группа PASS).
Дополнительно EventStore получил целевое исправление origin-handler SQLITE_INTERRUPT;
его отдельный журнал `r01_event_store_nested_flush_fix_...pR4otD.log` сохранён.

## Прочитанные integration-регрессии

Первичный disk suite имел четыре PASS и несовпадение freeze/outcomes SHA двух разных
реальных validation запусков. Исправлен критерий сравнения: численные поля сравниваются,
а distinct receipts отдельно проверяются против своего freeze/result. Targeted PASS
и последующие stop/input-binding/full-block проверки прочитаны.

В legacy suite три test doubles не принимали новый max_bytes keyword. Исправлены
только doubles; targeted три проверки прошли. После read_stop расширения те же три
целевые проверки снова прошли. Журналы исходных отказов сохранены, а не скрыты.

## Границы

Новых блокирующих дефектов в этом scope после правок не выявлено. Это проверка
хранения/вызовов/математической эквивалентности на синтетических данных. Она не
обеспечивает OS-isolation F07, приёмку Windows или научный допуск 122/122.
Память исходных событий/пар переведена на диск, но predictions, paired rows и
analysis всё ещё имеют расходы по числу пользователей/seed. Модели и optimizer
имеют собственные требования. Общий RSS≤16 ГБ и время полного ML20 не измерены.
""", encoding="utf-8")
print("DISK_REVIEW_JSON:", base.with_suffix(".json").relative_to(root))
print("DISK_REVIEW_MD:", base.with_suffix(".md").relative_to(root))
print(json.dumps(receipt["source_sha256"], indent=2))
