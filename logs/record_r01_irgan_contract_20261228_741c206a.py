"""Record the exact IRGAN component and read-only primary-source bindings."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets

root = Path(__file__).resolve().parents[1]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + secrets.token_hex(4)
source_root = root.parent / "irgan_primary_sources"
expected = {
    "cf_gan.py": "b217de03e1683c47bf44b49557b695fbf4f798ed2430f023510c335a10034478",
    "gen_model.py": "b7d4faf7e5e6a02168a4875057f3e99352ad2c94630f55c90444d26cd9628cee",
    "dis_model.py": "7e94adf170acbb6a0f82039035b616d03c0709cad44360427a404f7ff9753f21",
    "cf_dns.py": "a31a8b9901c8833eae68e8061b6e2dc9769076065cd0b8379c1ba564a8eb260d",
    "dis_model_dns.py": "f63dd32bc9ce4ccfddd5c80ffcfb43e8be0931a3884f14601ff1ef1f8d04ad3f",
    "readme.md": "9a9ec297120d1f4dc5ae079aaf661e21b7002b11b500603eb6c61dca2352228e",
}
sources = []
for name, wanted in expected.items():
    raw = (source_root / name).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == wanted, name
    sources.append(dict(url="https://raw.githubusercontent.com/geek-ai/irgan/master/item_recommendation/" + name,
                        name=name, bytes=len(raw), sha256=sha, executed=False, copied_to_repository=False))
files = {}
for name in ("MAG_REAL/scripts/r01_irgan.py", "scripts/check_r01_irgan.py"):
    files[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
test_log = "logs/r01_irgan_controls_20261228_110118_kZFpmN.log"
text = (root / test_log).read_text()
assert "Ran 9 tests" in text and "STATUS=PASS EXIT=0" in text
receipt = dict(schema=1, created_utc=stamp, status="COMPONENT_CONTROLS_PASS",
    subject="R01 IRGAN pointwise MF; separate alternating G/D; generator ranking",
    files=files, paper="https://arxiv.org/pdf/1705.10513v2", primary_sources=sources,
    sources_read_only=True, tests=dict(log=test_log, groups=9, status="PASS",
        torch="2.8.0+cpu", numpy="2.2.6", scipy="1.15.3"),
    source_fetch_logs=["logs/irgan_primary_sources_20261228_105626_aWwrFp.log",
                       "logs/irgan_pretrain_source_20261228_105656_YeAaxU.log"],
    variant=dict(score="item_bias + user_embedding dot item_embedding",
        generator_probability="softmax(generator_score)",
        discriminator_sampling="all_catalogue_with_replacement_softmax_G_over_explicit_temperature",
        generator_proposal="(1-alpha)*p + alpha*uniform_positive",
        generator_reward="(2*sigmoid(discriminator_score)-1)*detach(p/q)",
        policy_gradient="reward_and_importance_detached; mean_sample_log_probability",
        discriminator_reduction="sum_BCE + batch_example_count*l2*sampled_half_squared_norm",
        generator_regularization="sampled_half_squared_norm; user_once; duplicate_draws_count",
        pretraining="generator_BPR_DNS; frozen_negative_draws_per_epoch; mandatory_last_epoch_selection",
        pretrain_checkpoint_difference="author_example_selects_best_test_P5; this_recipe_never_reads_test_and_uses_explicit_fixed_epochs",
        discriminator_initialization="independent_uniform_embeddings_zero_item_bias",
        iteration_order="canonical_user_then_positive_item; first_sampled_candidate_wins_DNS_tie",
        returned_model="generator"),
    safety=dict(no_external_pickle=True, no_dense_user_item_table=True, full_input_catalogue=True,
        numerical_study_defaults=False, scientific_admission_changed=False,
        memory="adapter_array_preflight_not_OS_RSS_hard_cap",
        stopping="cooperative_between_Torch_CPU_kernels",
        recovery="DETERMINISTIC_FULL_FIT_RESTART",
        optimizer_checkpoint=False, windows_natural_acceptance=False, F08_complete=False))
json_path = root / "logs" / ("r01_irgan_contract_" + stamp + ".json")
json_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
md = """# R01 IRGAN: компонент и точная формула

## Результат

Реализован утверждённый pointwise-вариант IRGAN: две отдельные MF-модели,
чередующиеся обновления и итоговое ранжирование генератором. Девять групп
контролей прошли в Torch 2.8.0+cpu, NumPy 2.2.6 и SciPy 1.15.3.
Это компонент F04. Численные параметры научного исследования и статус QUALIFIED
этой работой не назначены. F08 и натурная Windows-приёмка остаются открытыми.

## Первичные определения

Статья: <https://arxiv.org/pdf/1705.10513v2>, формула (13), Appendix B,
формулы (22)–(24). Авторский источник: <https://github.com/geek-ai/irgan>.
Прочитаны шесть файлов item_recommendation; их полные SHA-256 находятся в JSON.
Внешний код не выполнялся. Его полные копии не добавлялись в репозиторий.

Обе MF задают score(u,i) = b_i + uᵀv_i, с независимыми параметрами G и D.
Генератор задаёт p = softmax(score_G). Фактический reward статьи равен
2·sigmoid(score_D)−1; это явная реализация из Appendix B, а не log-sigmoid.

Для G proposal q=(1−α)p+α·Uniform(positive). Выбор идёт с возвращением.
Вес p/q и reward отключены от autograd. Обновляется среднее значение
−log(p_sample)·reward·p/q плюс явно заданный sampled L2.
Логарифмы вычисляются через log_softmax, без log(exp(x)/sum(exp(x))).

Для D берётся одна сгенерированная пара на каждый положительный контакт.
Sampling использует softmax(score_G/T) по всему каталогу. Наблюдённые positives
не маскируются. Их возможное появление среди сгенерированных negative-примеров
соответствует авторскому cf_gan.py. Температура, периоды обновления выборки,
число эпох и размер batch задаются явно.

Авторский TensorFlow D loss — вектор. Минимизатор суммирует его элементы,
поэтому итоговая формула содержит sum(BCE) + B·l2·L2_sample, где B — число
примеров (положительных и сгенерированных вместе). Тег d_loss_reduction явно
фиксирует эту семантику. Коэффициенты и learning rate нельзя переносить из
mean-BCE реализации без пересмотра рецепта. G считает user L2 один раз,
а выбранные items и их biases — с учётом повторных выборок.

## Самодостаточное предварительное обучение

Автор cf_gan.py загружает внешний BPR-DNS pickle. Здесь BPR-DNS выполняется
внутри fit по полному входу: явные epochs, candidate count, learning rate, L2.
В начале эпохи генерируются все negative-выборки по замороженным на этот момент
оценкам G. Затем проходят все positive-пары. Кандидаты выбираются равномерно
из ненаблюдённых items с возвращением; при равенстве выигрывает первый draw.

Обязательный pretrain_selection='last_epoch' сохраняет последнюю заданную
эпоху. Авторский пример cf_dns.py выбирает checkpoint по best P@5 на test;
это правило не перенесено, поскольку итоговые цели запрещено использовать
при обучении и выборе. Полная явная recipe остаётся кандидатом для последующей
научной регистрации. Дискриминатор начинает с независимой случайной MF.
Внешние pickle/checkpoint-файлы компонент не читает.

## API и границы

`METHODS={{'IRGAN'}}`. `PARAMETERS`, `validate_parameters` и
`fit(method, matrix, *, seed, stop, **params)` определены в r01_irgan.py.
Torch загружается только внутри настоящего fit. Зависимости: numpy, scipy,
torch. Возвращаемый callable выдаёт оценки G для всех входных columns,
включая cold items без положительных train-контактов.

Полный набор чисел обязателен. fixture `control_parameters()` в проверке
предназначена только для маленьких контрольных примеров. Алгоритм не выбирает
за исследователя epochs, ranks, sampling parameters, learning rates или L2.
Порядок user/item канонический. CSR должен быть двоичным, с непустыми rows;
для BPR-DNS каждому user нужен хотя бы один ненаблюдённый item.

Плотная таблица user×item не строится. Используются MF parameters/gradients,
CSR, кеш negative IDs и векторы одного каталога. max_bytes предварительно
проверяет оценку этих массивов и рабочих буферов; это не гарантия общего RSS.
Остановка проверяется между фазами, пользователями и CPU-операциями Torch.
Веса, optimizer и mid-epoch RNG на диск не сохраняются. После прерывания
fit полностью повторяется с seed. Это явно обозначено FULL_FIT_RESTART.
Внутри сериализованного вызова CPU RNG, threads и deterministic flags
восстанавливаются при успехе и исключении.

## Контроли

1. Lazy Torch import и полный обязательный schema параметров.
2. MF, D BCE/L2 и BPR-DNS loss против NumPy и finite differences.
3. Policy/reward/p:q, detached gradient, полный importance expectation oracle,
   стабильные log probabilities при сильных logits.
4. Полный D-каталог, наблюдённые positives и cold items, DNS ties и порядок пар.
5. Полный микрораунд BPR-DNS → D → G → прогноз против независимого numerical SGD.
6. Раздельные фазовые updates, неизменность противника, отсутствие dense input.
7. Seed/restart, float32/float64, cold columns и восстановление runtime state.
8. Отказы по памяти до создания моделей, invalid data и остановка до обучения.
9. Прерванное обучение, восстановление RNG, повтор с seed и остановка scorer.

Журнал: `{test_log}`.
Общие RAM, скорость ML20, Windows crash/restart и полный научный допуск
не проверялись и не объявляются подтверждёнными.

## Привязка исходников

{bindings}

Машиночитаемая квитанция: `{json_name}`.
""".format(test_log=test_log, bindings="\n".join("- `" + k + "`: `" + v + "`" for k, v in files.items()), json_name=json_path.name)
md_path = json_path.with_suffix(".md")
md_path.write_text(md, encoding="utf-8")
print("RECEIPT", json_path.relative_to(root))
print("REPORT", md_path.relative_to(root))
print("FILES", json.dumps(files, ensure_ascii=False))
print("STATUS COMPONENT_CONTROLS_PASS; scientific recipe registration and F08 remain open")
