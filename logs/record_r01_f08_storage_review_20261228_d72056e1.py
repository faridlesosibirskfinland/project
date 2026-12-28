"""Save a source-based F08 memory architecture review; performs no benchmark."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
base = root / "logs" / ("r01_f08_storage_review_" + tag)
paths = ["MAG_REAL/scripts/" + name for name in (
    "r01_block.py", "validation_core.py", "executor_core.py", "ranking_core.py",
    "outcome_core.py", "thesis.py", "full_study_executor.py", "full_study_release.py")]
receipt = dict(
    schema=1, review_kind="SOURCE_ARCHITECTURE_ONLY", status="F08_OPEN",
    benchmark_performed=False, ram_bytes_measured=None,
    target_ram_reported_by_user="16 GB", full_data_capacity_proven=False,
    hidden_source_slice_proposed=False, scientific_admission_changed=False,
    files={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths},
    risks=[
        {"code": "EAGER_ALL_BLOCKS", "source": "full_study_release._load / bound comprehension"},
        {"code": "RETAINED_EVENT_OBJECTS", "source": "R01Block.__init__, _rows, _truth_memory"},
        {"code": "TRANSIENT_COUNTERS_JSON", "source": "R01Block.__init__, thesis.encode/digest"},
        {"code": "PAIR_SET_AND_COORDINATE_EXPANSION", "source": "ranking_core.prepare, executor_core.predict_catalog"},
        {"code": "EVALUATOR_RETENTION", "source": "validation_core.evaluate, outcome_core.R01Outcome.evaluate"},
    ],
    recommendation="Pinned disk EventStore + streamed digest/equality/CSR construction + lazy fixed-bound block services",
)
base.with_suffix(".json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
text = """# F08 · память полного R01 на компьютере с 16 ГБ

## Вывод и границы

**Архитектура текущего R01Block не даёт подтверждённого исполнения ML20 в 16 ГБ.**
Она материализует полные события в Python и создаёт несколько больших временных
представлений. Это вывод по исходникам, а не наблюдение OutOfMemory. Бенчмарк не
запускался; численное потребление RAM и утверждение «точно не поместится» отсутствуют.
Новое измерение скорости и ограничение состава данных не предлагаются.

Сейчас полный научный пакет ещё не допущен. Поэтому описанный eager path — риск
будущего полного выпуска, а не утверждение, что запущенный сайт уже загрузил ML20.
Разреженные адаптеры уменьшают память моделей, но не устраняют эти внешние копии.

## Где остаются полные представления

| Участок | Фактическое действие | Следствие |
|---|---|---|
| `R01Block.__init__`, `_rows` | Каждую строку превращает в tuple. Сохраняет `self.events` и `self.past` | Два перекрывающихся окна удерживаются как Python-объекты; временный список преобразуется в tuple |
| Там же, проверка `R01_REFIT_HISTORY` | Одновременно создаёт два `Counter` из полных строк | Уникальные события получают ещё две хеш-таблицы с ключами и счётчиками |
| Там же, проверка типа ID | Вычисляет `self.events + self.past` | Временный tuple ссылок размером с оба окна |
| `thesis.encode`, `digest` | `json.dumps` полного объекта, затем `.encode()` | Полная JSON-строка и полная UTF-8-копия появляются поверх исходных объектов |
| `R01Validation.__init__` | Создаёт списки train/validation и полные digest | Списки ссылок не копируют каждую строку, но дополнительно занимают память |
| `predict_catalog` | Выполняет `events = list(events)` при каждом вызове, затем `prepare` и digest | Повторное полное представление появляется даже перед проверкой готового checkpoint |
| `ranking_core.prepare` | Строит два Python set пар: history и positive. `zip(*...)` разворачивает все пары в координаты | Одновременно живут события, хеш-таблицы пар, координаты и два CSR |
| `R01Block._truth` | Сохраняет полную истину в `_truth_memory` | Истина остаётся в памяти объекта после расчёта метрик |
| `validation_core.evaluate` | Строит `seen`, `labels`, users/items и per-user results | Независимая от модели дополнительная память по истории/пользователям |
| `R01Outcome.evaluate` | Удерживает predictions для всех seed и per-user units | Память растёт с числом пользователей и повторов |
| `full_study_release._load` | `bound = {... factory(...) ...}` строит все блоки сразу | Конструкторы всех зарегистрированных R01 профилей удерживают данные одновременно ещё до первой операции |

`registered_event_rows` в full_study_executor сам читает JSONL потоково и проверяет
SHA/число строк. Последующий конструктор R01Block собирает поток целиком; наличие
генератора на входе не делает весь путь потоковым.

Явные max_events/max_users/max_items вызывают отказ, а не скрытое усечение.
Это правильное поведение сохранять. Но эти счётчики не задают RAM процесса: длины
ID, представление объектов и одновременные буферы в них не учтены. max_seconds
кооперативен. Adapter max_bytes — отдельная оценка рабочих массивов; он не учитывает
все внешние события/оценщик/ОС и не заменяет ограничение процесса.

## Минимальный следующий инженерный дизайн

1. **Неизменяемый EventStore на диске.** Зарегистрированный JSONL читается полностью
   одним потоком в SQLite либо эквивалентное хранилище. Сохранить sequence, исходные
   типы ID/времени, positive и каждое повторное событие. Привязать готовый store к
   исходному SHA, числу строк, parser/schema версии и окнам. Нельзя считать наличие
   SQLite доказательством неизменности без такой квитанции.
2. **Потоковые проверки эквивалентности.** Сохранять нынешнюю multiset-семантику
   R01_REFIT_HISTORY через группировку/count на диске или external merge.
   Не заменять Counter простым множеством: дубликаты должны проверяться.
   Canonical SHA можно вычислять по `[` + comma-separated encode(row) + `]`,
   сохранив прежний порядок и JSON-представление без полной JSON-строки.
3. **CSR без Python set всех пар.** Создавать канонические типизированные карты ID,
   агрегировать positive/history пары на диске и последовательно заполнять CSR
   через ограниченные буферы или memmap. В item-каталог входят все исторические
   контакты, включая отрицательные; users определяются положительной историей,
   как в текущем prepare. RecentPop требует max timestamp по всем контактам
   положительной пары; изменение на latest-positive недопустимо.
4. **Ленивый сервис блока.** При проверке допуска держать неизменные descriptor/pins,
   а данные активировать только для текущего задания. Использовать фиксированный
   объект-прокси и проверять код/descriptor, чтобы не ослабить `_runtime_refs` и
   проверку неизменности FullStudyExecutor. После задания освобождать model/cache;
   не удерживать одновременно все профили из 68 блоков.
5. **Курсоры результатов и отдельный оценщик.** Predicted rankings уже лежат в SQLite.
   Хешировать/оценивать их курсором, не собирать все seeds в списки. Метрики и paired
   units сохранять по пользователю. Финальную истину держать в отдельно защищённом
   хранилище/процессе F07; нельзя объединять её с доступным обучению EventStore.
   Данные для статистики загружать по нужному блоку, сохраняя канонический порядок.

Сначала требуется проверяемый EventStore-контракт с тестами на повторные события,
тип/порядок ID, равные timestamps, negative history, checksum и обрыв записи.
Затем заменить материализацию и hashing R01Block/predict_catalog, сохранив
предсказания, метрики, barrier и checkpoint-binding на контрольных примерах.
Такой следующий шаг инженерный; он не выбирает новые научные окна или параметры.

Даже после этого 16 ГБ не становятся доказанным пределом для всех моделей.
EASE/SLIM, факторы, sparse buffers, библиотечные optimizer state и устройство
исполнения имеют собственные требования. Их нужно проверять до запуска по
зарегистрированному полному каталогу и явному бюджету; нехватка ресурса должна
завершать попытку понятным статусом, а не сокращать пользователей или объекты.

## Статус

F08 остаётся открытым. Данные и R01Block этим обзором не изменялись. Полная исходная
матрица не сокращалась. Научный допуск не менялся. Точные SHA просмотренных файлов
сохранены в соседнем JSON. Это source review, не Windows-приёмка и не замер памяти.
"""
base.with_suffix(".md").write_text(text, encoding="utf-8")
print("F08_JSON:", base.with_suffix(".json").relative_to(root))
print("F08_MD:", base.with_suffix(".md").relative_to(root))
print("STATUS: F08_OPEN; no benchmark; no RAM measurement; no source truncation")
