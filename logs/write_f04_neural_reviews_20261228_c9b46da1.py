"""Persist completed F04 source/contract review; does not run study models."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
suffix = uuid.uuid4().hex[:8]
print("PURPOSE: record completed neural contract and independent graph review")
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
def save(name, value):
    path = ROOT / "logs" / (name + "_" + stamp + "_" + suffix)
    extension = ".json" if isinstance(value, dict) else ".md"
    output = path.with_suffix(extension)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n"
                      if isinstance(value, dict) else value, encoding="utf-8")
    print("ARTIFACT:", output.relative_to(ROOT))
    return str(output.relative_to(ROOT))

module_path = ROOT / "MAG_REAL/scripts/r01_neural_adapters.py"
spec = importlib.util.spec_from_file_location("neural_contract_metadata", module_path)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
assert adapter.SOURCE_FILES == ("r01_neural_adapters.py",)
source_sha = sha("MAG_REAL/scripts/r01_neural_adapters.py")
schema = {
    "schema": 1,
    "purpose": "Explicit adapter fields for optional scientific preregistration; no numerical study values assigned",
    "source_sha256": source_sha,
    "methods": {name: {"required": sorted(adapter.PARAMETERS[name]), "additional_properties": False}
                for name in sorted(adapter.METHODS)},
    "fit_arguments": {"seed": "explicit Python int in [0,2**63)", "stop": "explicit callable",
                      "method": "exact registered method name", "matrix": "complete real binary train matrix; canonical CSR copy"},
    "common_constraints": {
        "positive_integer": ["epochs", "batch_size", "threads", "max_bytes"],
        "positive_finite": ["learning_rate", "adam_epsilon"],
        "nonnegative_finite": ["l2"],
        "unit_half_open": ["adam_beta1", "adam_beta2"],
        "optimizer": "adam", "device": "cpu", "dtype": ["float32", "float64"],
        "catalog_policy": "all_input_columns"
    },
    "method_constraints": {
        "MultiDAE": {"loss": "multinomial_nll", "hidden_dims": "nonempty list of positive integers",
                     "weight_init": "xavier_uniform", "bias_std": "finite >=0; truncated Gaussian at +/-2 std, or exact zero",
                     "input_dropout": "finite in [0,1)"},
        "MultiVAE": {"loss": "negative_elbo", "encoder_dims": "nonempty positive integer list; last value is latent width",
                     "decoder_dims": "positive integer list, may be empty", "kl_warmup_updates": "integer >=0",
                     "kl_max_weight": "finite in (0,1]", "weight_init": "xavier_uniform",
                     "bias_std": "finite >=0; truncated Gaussian at +/-2 std, or exact zero", "input_dropout": "finite in [0,1)"},
        "LightGCN": {"loss": "bpr", "rank": "positive integer", "layers": "positive integer",
                     "layer_weights": "layers+1 nonnegative finite values, sum 1 within 1e-12",
                     "embedding_std": "finite >0", "samples_per_epoch": "positive integer",
                     "sampling": "uniform_user_positive", "negative_sampling": "uniform_unobserved",
                     "graph_augmentation": "none"}
    },
    "dependencies": list(adapter.DEPENDENCIES), "source_files": list(adapter.SOURCE_FILES),
    "tested_versions": {"numpy": "2.2.6", "scipy": "1.15.3", "torch": "2.8.0+cpu"},
    "runtime": "local Linux CPython 3.12; not native Windows/GPU acceptance",
    "recovery_status": adapter.RECOVERY_STATUS, "checkpoint": False,
    "limitations": ["Any empty-positive user is rejected by all three adapters",
                    "LightGCN rejects the entire fit if any user has no unobserved item; no implicit skip rule",
                    "max_bytes is an adapter-array estimate, not a hard OS RSS limit",
                    "Stop is cooperative between batches/steps; no interruption inside a PyTorch kernel",
                    "Scientific grids and admission remain unassigned/PENDING; F08 checkpoint gate remains open"],
    "controls": ["logs/r01_neural_adapters_20261228_102920_rKqh87.log",
                 "logs/r01_neural_real_input_20261228_103316_6t7YCo.log",
                 "logs/r01_neural_independent_review_20261228_102930_OoReC0.log"],
    "scientific_admission": "PENDING"
}
schema_path = save("r01_neural_contract", schema)

note = """# F04: три полных нейронных компонента и оставшиеся контракты

## Готовый результат

`MAG_REAL/scripts/r01_neural_adapters.py` реализует MultiDAE, MultiVAE и LightGCN на полном переданном обучающем входе и полном каноническом каталоге. Временной префикс, число пользователей или объектов не сокращаются. Вызов `fit(method, matrix, *, seed, stop, **params)` возвращает `score(user)` длины всего каталога. Известные пользователю объекты маскирует общий executor. Экспериментальные значения параметров не назначены.

Все поля обязательны; лишние поля отклоняются. Точный машинный контракт: `{schema_path}`. SHA исходника: `{source_sha}`. Метаданные импортируются без Torch. Зависимости: NumPy, SciPy, Torch. Реальный Torch импортируется только при обучении.

| Компонент | Реализованный механизм | Явное ограничение |
|---|---|---|
| MultiDAE | Нормировка входа, dropout только при обучении, полная MLP с tanh во всех скрытых слоях, линейные logits, полный multinomial softmax NLL, L2 весов | Архитектуру, dropout, bias init, коэффициенты и весь режим Adam задаёт конфигурация |
| MultiVAE | Gaussian mean/logvar, reparameterization при обучении, явная KL-анниляция, posterior mean при оценке, полный multinomial likelihood | Латентную ширину, encoder/decoder, warmup/cap задаёт конфигурация |
| LightGCN | Разреженный нормированный двудольный граф, линейное распространение, явные веса слоёв, BPR и L2 начальных embeddings | Любой пользователь со всеми положительными объектами приводит к отказу: для такого случая требуется отдельное зарегистрированное правило |

CPU указан явно (`device=cpu`); GPU-вариант и переключение на GPU отсутствуют. `dtype` и число потоков обязательны. Исходный вход допускает только реальные числовые/булевы типы. Complex(1+0j) отклоняется до преобразования. Бинарность проверяется до смены точности. Пустые положительные строки отклоняются всеми тремя компонентами; основной R01 prepare обычно создаёт только пользователей с положительными событиями.

## Что проверено

Девять групп прошли на NumPy 2.2.6, SciPy 1.15.3 и Torch 2.8.0+cpu: `logs/r01_neural_adapters_20261228_102920_rKqh87.log`. Это отдельные локальные пакеты Linux CPython 3.12. Версии пакетов соответствуют проверяемому комплекту студента; это не натурная Windows-приёмка и не измерение скорости.

Проверены независимые численные формулы NLL/KL/BPR/L2 и градиенты; полный каталог с холодным столбцом; детерминированное обучение и обратный порядок запросов; сохранение глобального RNG/потоков; точный перезапуск после прерывания реального fit; полный проход 181 пользователя ограниченными batch; LightGCN без преобразования тренировочной матрицы в dense; отказ по бюджету до создания модели. Отдельная затронутая группа после real-dtype правки: `logs/r01_neural_real_input_20261228_103316_6t7YCo.log`.

Независимый агент проверил вручную заданные веса, DAE bottleneck tanh, VAE mean/logvar и анниляцию, LightGCN propagation/loss, 75 исчерпывающих отображений отрицательного ранга: `logs/r01_neural_independent_review_20261228_102930_OoReC0.log`. Проверки не являются научной квалификацией.

## Отличия от прежних диагностических компонентов

В `neural_core.Multinomial` у DAE после последнего слоя encoder отсутствует tanh, перед первым линейным слоем decoder. В авторском DAE tanh присутствует во всех скрытых слоях. Новый MultiDAE реализует именно этот контракт; старый компонент и его прежние проверки не переписаны. Новый VAE дополнительно сравнен с проверенным старым VAE при совпадающей архитектуре и скопированных весах.

`graph_core` содержал LightGCN с заданными внутри размерами, числом шагов и коэффициентами, а также плотным итоговым user×item массивом. Новый компонент предоставляет обязательные явные настройки, sparse-граф и оценку одной полной строки. Старый graph_core исключал насыщенных пользователей из triples; новый адаптер такого скрытого исключения не делает и требует явного будущего решения для этого случая.

Все нулевые по положительным событиям столбцы сохраняются. У автоэнкодеров они остаются выходами полной likelihood-модели. У LightGCN их начальные embeddings участвуют в явной смеси слоёв и могут обновляться при отрицательном семплировании. Это результат самой модели, а не добавленная оценка нулём/популярностью.

## Остановка и восстановление

Режим `DETERMINISTIC_FULL_FIT_RESTART`: незавершённое обучение отбрасывается и начинается заново с тем же seed, входом, кодом и настройками. Состояния модели/Adam/RNG/loader посередине fit не записываются. `checkpoint=False`; F08 не закрыт. Восстановление уже записанных предсказаний обеспечивает существующий внешний executor; этот адаптер не переписывает его результаты.

`max_bytes` оценивает собственные массивы до аллокаций. Это не жёсткий предел RSS процесса. Остановка проверяется между batch/шагами; выполняющийся kernel PyTorch завершается до следующей проверки. Новая сеть не выбрана, если точный бюджет не проходит.

## Что остаётся для остальных трёх нейронных названий

| Название | Фактический существующий код | Точный недостающий контракт |
|---|---|---|
| Two-Tower | `checked/scripts/neural.py`: два MLP над one-hot/признаками, cosine, pairwise loss; общий diagnostic train делает два шага | Зафиксировать конкретный вариант R01: identity/features, размеры и activation, нормировку и similarity, BPR или sampled/in-batch softmax, отрицательный sampler/коррекцию, optimizer и полный режим. После этого возможен sparse identity/mini-batch адаптер; сейчас имя не определяет единственный алгоритм |
| SGL | Там же: LightGCN-подобный backbone, случайное удаление рёбер, одна contrastive матрица над объединением user+item, фиксированные коэффициенты | Явно выбрать ED/ND/RW и частоту генерации views; раздельные user/item contrastive группы, нормировку, temperature, ssl weight, полный sampling/optimizer режим; сохранить нормировку каждого augmented graph. Прежняя общая cross-type матрица не выдаётся за полную авторскую SGL |
| IRGAN | Там же: совместный generator/discriminator loss и два общих шага | Зафиксировать alternating/pretraining schedule, отдельные optimizer/budgets, proposal/temperature, reward и importance/baseline rule, положительные/отрицательные pools и возвращаемую ranking-модель. Полный каталог и стабильный sampler требуют отдельной реализации; одновременный loss не выдаётся за полный alternating IRGAN |

Ни численные значения, ни эти новые научные варианты здесь не выбраны. Существующий diagnostic trainer содержит жёсткие два шага, шаг 0.04 и clipping 5; он не подключён как полный маршрут.

## Четыре существующих RecBole-маршрута и холодный каталог

`library_engine.GENERAL` содержит NeuMF, RecVAE, DiffRec, NGCF. Рабочий worker требует RecBole 1.2.1, отдельные train-файлы, сохраняет состояние завершённой эпохи и проверяет canonical mapping. В `library_catalog.scorer` остаётся `COLD_CATALOG_REQUIRES_RULE` при любом нулевом положительном столбце.

Причина подтверждена исходником опубликованного RecBole 1.2.1: Dataset объединяет реально загруженные tokens, выполняет factorize, добавляет padding ID 0. Текущий worker для этих четырёх методов разрешает только `train.inter`, а он содержит только положительные события. Объект без положительного события отсутствует в токенах. Снять проверку означает потерять его канонический ID. Padding 0 не является новым объектом.

Следующий корректный инженерный контракт — отдельная полная item-ID таблица, согласованная с заданным каталогом, без вымышленных взаимодействий; явная политика нулевых положительных объектов и negative sampling для каждого backend; точная перестановка full-sort в общий каталог с исключением padding; проверка всех размеров и сохранение identity/config/source hashes. Альтернатива с общим ограничением каталога меняет протокол всех сравниваемых методов и требует отдельного решения. Ни автоматический drop, ни нули, ни популярность как fallback здесь не вводятся.

Кроме cold-ID механизма, текущий worker допускает только часть полей, а `RecBole.Config` дополняет остальные library defaults. Перед полным научным включением требуется сохранённая и проверенная полная эффективная конфигурация, включая loss/dropout/regularization/sampling, а не только переданный небольшой словарь. Эти четыре маршрута остаются условными; данный модуль не меняет их допуск.

Источник RecBole проверен без установки и выполнения библиотеки: `logs/f04_recbole_primary_20261228T073156Z_46655550.json`, журнал `logs/f04_recbole_primary_20261228_103156_j0KH7z.log`. Там закреплены точный wheel URL/SHA и SHA Dataset/четырёх model sources. Внешние исходники хранятся вне поставляемого Git-проекта.

## Первичные источники

- Liang et al., [Variational Autoencoders for Collaborative Filtering](https://arxiv.org/abs/1802.05814), [авторский репозиторий](https://github.com/dawenl/vae_cf). Notebook commit `ad103c506c8897a853968e1b98c30f31cf5e30f6`, SHA `8423ae39c88d57216efefb84594dd03d5db9c6feb4b364710a21e0e10df932d8`.
- He et al., [LightGCN](https://arxiv.org/abs/2002.02126), [авторский репозиторий со ссылкой на PyTorch](https://github.com/kuandeng/LightGCN). PyTorch implementation commit `947ca2b3b1d2d3545b114145710cb06c4e57b3d2`, model SHA `987351a5071065cddc4acda8fdaeda127a5e180a8716cf63132bf76c34dde32e`, utils SHA `829e31d7ad3d5d0654524d7b8d23cea11950d5e4cde5517f8ef9c91d149101a8`.
- [TensorFlow Recommenders: retrieval](https://www.tensorflow.org/recommenders/examples/basic_retrieval): пример Two-Tower не делает все возможные pairwise/cosine варианты одним фиксированным протоколом.
- Wu et al., [Self-supervised Graph Learning for Recommendation](https://arxiv.org/abs/2010.10783), [авторский SGL](https://github.com/wujcan/SGL).
- Wang et al., [IRGAN](https://arxiv.org/abs/1705.10513), [авторский репозиторий](https://github.com/geek-ai/irgan).
- [Опубликованный RecBole 1.2.1](https://pypi.org/pypi/recbole/1.2.1/json), точный verified wheel и извлечённые файлы в receipt выше.

Чтение первичных DAE/VAE/LightGCN файлов зафиксировано в `logs/f04_neural_primary_cache_20261228T072056Z_c80888a2.json`. В первом source-fetch запуске запрос несуществующего корневого LICENSE LightGCN вернул HTTP404; отрицательный журнал сохранён. Notebook/model/utils были успешно получены и закреплены. Внешний код не скопирован в runtime; формулы реализованы отдельно.

## Граница готовности

Готовы три инженерных компонента и их локальные контроли. Научные параметры, профили, полный допуск 122/538/68/1214, Windows-приёмка и F08 не заявлены выполненными. Пилот и полный датасет не запускались. Репозиторий не коммитился и не отправлялся этим обзором; интеграция и поставка находятся у root.
""".format(schema_path=schema_path, source_sha=source_sha)
save("r01_neural_sources_and_remaining_contracts", note)

review = {
    "schema": 1, "purpose": "Independent read-only review of four full R01 graph adapters",
    "source": "MAG_REAL/scripts/r01_graph_adapters.py", "source_sha256": sha("MAG_REAL/scripts/r01_graph_adapters.py"),
    "controls": "scripts/check_r01_graph_adapters.py", "controls_sha256": sha("scripts/check_r01_graph_adapters.py"),
    "verdict": "PASS_WITH_RECORDED_VARIANT_LIMITS", "remaining_blocking_findings": [],
    "reviewed": ["P3/RP3 receiver penalty, no hidden top-k, X@W",
                 "Asym/BM25 source-row k and canonical exact tie order, not transposed scoring",
                 "Full sparse catalog and empty-user/cold-column semantics",
                 "Conservative budget before copy/product and retained-block growth",
                 "Stop boundaries before/after SciPy operations; no claimed interrupt inside a call",
                 "Independent scalar/path/dense oracles and meaningful nonidentity counterexamples"],
    "finding_closed": {"description": "Nonbinary extended-precision input rounded to 1 before float64 validation",
                       "reproduction": "logs/graph_precision_review_20261228_103142_DJmty4.log",
                       "fix": "Validate matrix.data finite and exact 1 before conversion, after budget guard",
                       "delta_control": "logs/r01_graph_precision_fix_20261228_103210_pIYq5W.log"},
    "existing_controls_read": ["logs/r01_graph_adapters_20261228_102445_kI0gCF.log",
                               "logs/r01_graph_student_versions_20261228_103256_IZt6ip.log"],
    "no_repeat": "Successful seven-group suites not re-run by reviewer; only a new precision counterexample was executed",
    "variants": ["BM25 smoothed IDF plus cosine; binary TF k1/b cancel, unlike implicit BM25",
                 "P3/RP3 preserve legacy unpruned variant; paper topK normalization not silently added"],
    "scientific_admission": "PENDING", "native_windows_acceptance": False
}
save("r01_graph_independent_review", review)
print("STATUS: PASS; review artifacts only, no production changes or study execution")
