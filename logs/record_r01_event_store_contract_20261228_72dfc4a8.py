"""Save the checked EventStore contract without changing source/admission files."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
base = root / "logs" / ("r01_event_store_contract_"
    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
paths = ("MAG_REAL/scripts/r01_event_store.py", "scripts/check_r01_event_store.py",
         "logs/r01_event_store_bootstrap_fix_20261228_104141_v0pW5H.log",
         "logs/r01_event_store_stop_byte_controls_20261228_104302_GtIEVo.log")
receipt = dict(schema=1, status="ENGINEERING_CONTROLS_PASS", scope="F08_EVENT_STORAGE",
    scientific_admission_changed=False, benchmark_performed=False, windows_acceptance=False,
    controls={"baseline_groups": 9, "targeted_byte_stop_groups": 2},
    source_sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths},
    limits={"sqlite_main_cache_kib": 1024, "sqlite_temp_cache_kib": 1024,
            "import_rows_per_batch": 512, "import_serialized_byte_flush": 262144,
            "whole_process_rss_guarantee": False},
    semantics={"timestamp_storage": "JSON TEXT with exact Python int/float comparison",
               "positive_normalization": "bool to int; order and duplicates preserved",
               "digest": "exact thesis JSON bytes, streamed",
               "multiset": "SQL grouped duplicate counts; numeric 1 equals 1.0",
               "catalog": "all past items; positive users only; binary positive and history CSR"})
base.with_suffix(".json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
base.with_suffix(".md").write_text("""# F08 · контракт R01 EventStore

Реализован дисковый EventStore. Он убирает необходимость держать исходные события,
Counter всех событий, множества всех пар и целую JSON-строку в Python. Интеграцию
существующих исполнителей выполняет основной агент. Численные параметры научного
исследования и допуск этим модулем не назначаются.

## Публичный API

- `create(path, records, *, stop, max_events, max_users, max_items, start=None, end, identity)`.
  То же доступно как `EventRows.create`. Импорт читает весь предъявленный источник,
  проверяет окно/типы/лимиты и возвращает EventRows. Пустой источник отвергается.
- `EventRows.open(path, *, binding, stop=...)` требует доверенную квитанцию `.binding`.
  Проверяет полный SHA файла, metadata и SQLite quick_check. Квитанцию сохраняет
  вызывающий слой; пути внутри identity этот модуль не открывает.
- `__iter__`, `iter_rows(stop)`, `__len__`, integer `__getitem__`, включая `[0]`.
  Порядок и дубликаты сохранены. Срезы Python не поддерживаются.
- `window(start,end)` возвращает пересечение окна с текущим view; тип остаётся
  EventRows. `EventView` — alias того же класса. Пустой view допустим.
- `validate_window(start,end,*,stop=...)` возвращает True либо вызывает ошибку.
  `id_types` — tuple Python-типов, например `(str,int)`.
- `counts` и `counts_for(stop)` возвращают словарь с ключами `events`, `users`,
  `items`, `positive_events`; users/items здесь включают все контакты view.
- `streaming_digest(value,*,stop=...)` поддерживает вложенные EventRows, list,
  tuple, dict и JSON-scalars. Его результат совпадает с thesis.digest обычного
  JSON-представления без полной сериализации массива событий.
- `same_multiset(other,*,stop=...)` принимает другой EventRows. Порядок не важен,
  кратность важна. История проверяется через `past.window(None,end).same_multiset(validation)`.
- `catalog(cut,stop,max_bytes)` возвращает `users,items,positive_csr,history_csr`.
- `read_connection(stop,temporary=False)` — context manager SQLite mode=ro.
  `temporary=True` разрешает TEMP SQL, не запись основного файла.
  `sql_filter(alias='events',cut=None)` возвращает SQL-выражение без WHERE и tuple
  параметров для текущего view и дополнительного строгого cut.
- `encode_scalar`, `decode_scalar`, `compare_scalar`, `configure_connection`
  предоставляют те же кодеки/collations/settings внешнему SQL-оценщику.

## SQL и точность

Таблица `events`: `seq INTEGER PRIMARY KEY`, `time_key TEXT COLLATE EVENT_NUMBER`,
`user_key TEXT COLLATE EVENT_ID`, `item_key TEXT COLLATE EVENT_ID`, `positive INTEGER`,
`payload TEXT`. Ключи — canonical JSON scalars; payload — canonical JSON всей строки.
Времена не переводятся в REAL. Численное сравнение выполняется исходными Python
int/float. Проверены границы 2^53, int64 и 2^100 с соседними float-временами.

Импорт требует однородный str либо int для каждого столбца ID. Время сохраняет
исходный int/float тип. positive bool преобразуется в int, как в R01Block._rows.
Multiset трактует 1 и 1.0 как равные времена, как Python Counter; digest при этом
сохраняет различие JSON `1` и `1.0`. Равные timestamp не переупорядочивают события.

В catalog SQL создаёт дисковые карты ID и агрегирует пары. Python получает только
обязательные конечные списки users/items и типизированные CSR-массивы. Пользователь
без положительных контактов не получает строку. Его исторические объекты остаются
в полном каталоге. Отрицательные контакты активных пользователей входят в history.

## Сохранность и остановка

Файл создаётся под уникальным временным именем. Публикация через exclusive hardlink
не заменяет существующий файл даже при гонке. Ошибка/stop удаляет только собственный
temp и его journal-sidecars. Ранее существующий destination сохраняется. Файловая
система без нужной атомарной операции получает ошибку, а не неатомарную замену.

После открытия read/view/cached-count операции проверяют неизменность stat identity.
При явном `.verify(stop=...)` SHA пересчитывается заново. Полный SHA проверяется при
каждом доверенном reopen. Изменённый/corrupt cache не превращается в пустой источник.
SQL progress handler сохраняет InterruptedError и TimeoutError от stop. Импорт
проверяет stop до получения следующей строки. Кешированные counts тоже проверяют stop.

## Память и границы результата

Main/temp page cache по 1 MiB, temp_store=FILE, mmap отключён. Import batch ограничен
512 строками и 256 KiB сериализованных payload плюс одна строка. Эти числа —
инженерные настройки хранения. Источник не обрезается. Catalog заранее проверяет
оценку CSR/ID/cache памяти против явного max_bytes. Очень большая одна строка/ID
всё равно требует памяти для своей обработки; caller может ограничить размер
строки источника отдельным явным ресурсным правилом.

Это не обещание общего RSS≤16 ГБ. SQLite, интерпретатор, модели, optimizer state,
вызывающий код и ОС имеют дополнительные расходы. Бенчмарк и замер ML20 не выполнены.
Dict hashing требует O(keys) ссылок для sort_keys, но не полный JSON массива событий.
Финальную истину нельзя подключать обучению: F07 остаётся отдельной границей.

## Проверки

`logs/r01_event_store_bootstrap_fix_20261228_104141_v0pW5H.log`: 9 групп PASS.
`logs/r01_event_store_stop_byte_controls_20261228_104302_GtIEVo.log`: ещё 2 целевые
группы PASS после добавления constructor stop API. Проверены exact digest, multiset,
независимый scalar catalog и прежний prepare, precision, Unicode/int ID ordering,
duplicates, cold catalog, cut, запрет Python-materialization catalog, no-overwrite,
publication race, cleanup, stopped SQL, reopen, corruption и cached-view guards.

Первый запуск остановился до тестов из-за отсутствовавшего test sys.path для
MAG_Handoff/app/store.py. Исправлен bootstrap теста; неудачный журнал сохранён.
Windows-приёмка и полный F08 этим частным storage-результатом не объявляются.
""", encoding="utf-8")
print("EVENT_STORE_CONTRACT_JSON:", base.with_suffix(".json").relative_to(root))
print("EVENT_STORE_CONTRACT_MD:", base.with_suffix(".md").relative_to(root))
print(json.dumps(receipt["source_sha256"], indent=2))
