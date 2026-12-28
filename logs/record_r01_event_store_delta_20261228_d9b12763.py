"""Record two focused post-contract storage corrections, without rerunning tests."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
base = root / "logs" / ("r01_event_store_review_delta_"
    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
paths = ("MAG_REAL/scripts/r01_event_store.py", "scripts/check_r01_event_store.py",
         "logs/r01_event_store_nested_flush_fix_20261228_104610_pR4otD.log")
record = dict(schema=1, status="TARGETED_CONTROLS_PASS",
    supersedes_code_pins_in="logs/r01_event_store_contract_20261228T074427Z_3900af34.json",
    source_sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths},
    scientific_semantics_changed=False, public_api_changed=False,
    observed_windows_failure=False, windows_acceptance=False,
    changes=[
        {"id": "OWNED_TEMP_WRITABLE_FLUSH", "source": "root portability review",
         "change": "Open only the owned temporary file r+b for fsync",
         "control": "Fake fsync requires write-open mode; normal import and verification succeed"},
        {"id": "NESTED_SQL_INTERRUPT", "source": "independent SQL metrics reviewer",
         "change": "Non-origin progress handler preserves SQLITE_INTERRUPT for its originating handler",
         "control": "Two-connection same_multiset reaches both handlers and raises InterruptedError"},
    ])
base.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
base.with_suffix(".md").write_text("""# EventStore · две правки после независимого ревью

Этот документ заменяет только code pins первоначальной записи
`logs/r01_event_store_contract_20261228T074427Z_3900af34.json`.
Публичный API, schema, математическая семантика, полнота источника и правила SHA
сохраняются. Актуальные SHA приведены в соседнем JSON.

1. По замечанию основного агента owned temporary file перед fsync открывается
   `r+b`. Это профилактическая правка переносимости на Windows. Исходный EventRows
   всегда открывается read-only; готовые source/cache файлы для записи не открываются.
   Контроль проверил режим дескриптора и нормальное создание/проверку нового store.
   Сбой на Windows этим обзором не наблюдался; Windows-приёмка не объявляется.
2. При вложенных SQLite-контекстах прерывание запроса могло пройти сначала через
   handler другого соединения и превратиться в RuntimeError. Handler без собственного
   stop теперь пропускает SQLITE_INTERRUPT к origin-handler, который восстанавливает
   исходный InterruptedError/TimeoutError. Целевой same_multiset на двух соединениях
   подтвердил прохождение обоих handlers и правильный InterruptedError.

Журнал: `logs/r01_event_store_nested_flush_fix_20261228_104610_pR4otD.log`, 2/2 PASS.
Прежние 9 базовых и 2 byte/stop группы не повторялись без необходимости. Все
контроли используют синтетические данные. Замеров памяти и benchmark нет.
""", encoding="utf-8")
print("EVENT_STORE_DELTA_JSON:", base.with_suffix(".json").relative_to(root))
print("EVENT_STORE_DELTA_MD:", base.with_suffix(".md").relative_to(root))
print(json.dumps(record["source_sha256"], indent=2))
