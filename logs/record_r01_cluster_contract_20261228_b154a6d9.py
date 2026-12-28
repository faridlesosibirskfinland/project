"""Record completed cluster-adapter controls; never assign scientific admission."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
base = root / "logs" / ("r01_cluster_contract_" + stamp + "_" + uuid.uuid4().hex[:8])
files = (
    "MAG_REAL/scripts/r01_cluster_adapters.py",
    "scripts/check_r01_cluster_adapters.py",
    "MAG_REAL/scripts/graph_core.py",
    "checked/scripts/core.py",
    "MAG_REAL/science/methods.json",
    "logs/r01_cluster_final_20261228_102438_gTr9yS.log",
)
pins = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
record = {
    "schema": 1,
    "status": "ENGINEERING_CONTROLS_PASS",
    "methods": ["KMeans-Pop", "KMeans-UserKNN"],
    "scientific_admission_assigned": False,
    "windows_acceptance": "NOT_PERFORMED",
    "test_groups": 7,
    "source_sha256": pins,
    "variant": "graph_core KMeans++ + fixed-point Lloyd; explicit restarts",
    "open_registration": "Scientific selection differs from historical linspace/six-update registry source",
    "memory_contract": "CSR/all rows/all catalog; allocation estimate, not OS RSS hard cap",
    "recovery_status": "DETERMINISTIC_FULL_FIT_RESTART",
    "defaults_registered": False,
}
base.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
note = """# R01 · KMeans-Pop и KMeans-UserKNN

Результат: два полнокаталожных CSR-адаптера реализованы. Семь групп синтетических
контролей прошли. Это инженерное свидетельство. Численные параметры научной серии,
допуск QUALIFIED и натурная приёмка Windows этим результатом не назначены.

## Контракт

`fit(method, matrix, *, seed, stop, **params)` возвращает `score(user_index)`.
Обязательные параметры обоих методов: `clusters`, `n_init`, `steps`, `tolerance`,
`max_bytes`. Для KMeans-UserKNN дополнительно обязателен `k`. Неизвестные,
недостающие параметры и некорректные типы отвергаются. Численные defaults отсутствуют.
`clustering(...)` с общими параметрами возвращает labels, CSR_centers, SSE_trace.

Вход — канонизируемая бинарная CSR с неизменной нумерацией строк и столбцов.
Повторные координаты, NaN, комплексные и небинарные значения отвергаются.
Пустые пользовательские строки и холодные столбцы сохраняются. Полностью пустая
матрица не является допустимым обучающим входом, как и в graph_core.

KMeans-Pop суммирует строки всех остальных пользователей своего кластера.
KMeans-UserKNN оставляет до k положительных косинусных соседей своего кластера,
исключает самого пользователя и суммирует их строки с косинусными весами.
При равных весах выигрывает меньший исходный индекс строки. Удаление просмотренных
объектов остаётся обязанностью вызывающего ранжировщика; формула адаптера его не дублирует.

## Алгоритмический вариант, который требуется зарегистрировать

Текущий `MAG_REAL/scripts/graph_core.py::clustered` использует случайный первый
центр, D²/KMeans++-выбор остальных центров и Ллойда до стабильных назначений.
Новый код сохраняет эту схему. Для `n_init=1` воспроизведены результаты компонента
на контролях. Каждый дополнительный restart продолжает один seed-bound поток RNG;
выбирается минимальная финальная SSE, при точном равенстве — первый restart.

Пустые кластеры удаляются с сохранением порядка оставшихся центров. Если различных
векторов меньше clusters, число эффективных центров уменьшается естественным образом.
Равенство расстояний разрешается меньшим текущим индексом центра. `steps` ограничивает
число обновлений; исчерпание вызывает LLOYD_NOT_CONVERGED. `tolerance` — абсолютная
погрешность проверки невозрастания SSE, а не разрешение ранней остановки.

В `MAG_REAL/science/methods.json` ещё указана историческая реализация
`checked/scripts/core.py`: linspace/farthest и шесть обновлений. Она не совпадает
с текущим graph_core. Ввод данного производственного адаптера не утверждает
научное согласование этого варианта. Его следует явно закрепить в итоговом протоколе
и evidence до открытия общего допуска 122/122. Изменений реестра здесь нет.

## Память, остановка, восстановление

Плотные полные user×item и user×user таблицы не строятся. Центры и суммы групп
хранятся в CSR; число их ненулевых элементов не превосходит nnz обучающего CSR.
Расстояния считаются по одному центру. Один ответ содержит весь каталог.
Оценка памяти перед копированием учитывает исходный CSR, копии, центры, sparse work,
пользовательские/предметные векторы и traces. Это preflight, а не ограничение RSS ОС.
Остановка кооперативна между sparse-операциями. Промежуточные центры не checkpointed;
восстановление требует полного детерминированного fit. Готовые предсказания может
сохранять вызывающий исполнитель. Полный F08 этим не закрыт.

## Доказательства и контрпримеры

Основной журнал: `logs/r01_cluster_final_20261228_102438_gTr9yS.log` — 7 групп PASS.
Есть независимый scalar Lloyd/scoring и сверка действующего graph_core.
Проверены singleton, пустые строки, повторные векторы, удаление пустых центров,
self-exclusion, ties, корректные конкретные прогнозы и полный холодный каталог.
На входе 5001×8003 сохранены последний пользователь и последний объект; вызовы
плотных полных пользовательских таблиц запрещены инструментальным guard.

Контрпример с seed данных 411 и seed fit 17 показывает SSE 40.292307692307695 для
одного запуска и 38.50833333333334 для четырёх. Независимый scalar даёт ту же
разбивку и SSE с округлением float64. Это проверяет реальный выбор лучшего restart.
Контрпример перестановки одинаково похожих соседей меняет выбранный предмет по
заявленному tie rule; инвариантность к произвольной перенумерации не заявляется.
Даже tolerance=1e30 не возвращает несошедшийся fit при steps=1.

Итоговые SHA-256 исходников и журнала находятся в соседнем JSON. Git, интеграция,
манифест и допуск принадлежат основному агенту и этим скриптом не изменяются.
"""
base.with_suffix(".md").write_text(note, encoding="utf-8")
print("CONTRACT_JSON:", base.with_suffix(".json").relative_to(root))
print("CONTRACT_MD:", base.with_suffix(".md").relative_to(root))
print(json.dumps(pins, ensure_ascii=False, indent=2))
