"""Bind completed component checks and independent review to final source bytes."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
import uuid

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'MAG_REAL/scripts'))
import r01_sgl

def sha(path):
    return hashlib.sha256((root / path).read_bytes()).hexdigest()

def publish(stem, data, text):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    basename = stem + '_' + stamp + '_' + uuid.uuid4().hex[:8]
    for extension, content in (('.json', json.dumps(data, ensure_ascii=False, indent=2) + '\n'), ('.md', text)):
        path = root / 'logs' / (basename + extension)
        with path.open('x', encoding='utf-8') as stream:
            stream.write(content)
        print('ARTIFACT', path.relative_to(root), sha(str(path.relative_to(root))))

sgl_sources = {
    'MAG_REAL/scripts/r01_sgl.py': '4cfb1ed626b5e502d1caa4f97716fb9898a0a00134a9fcfac731ea144e2225c5',
    'MAG_REAL/scripts/r01_neural_adapters.py': 'fc71a5307beed35620a5a66d27e5aaef1581e84335e2339fcd8e2962ce9f96b0',
    'scripts/check_r01_sgl.py': 'b6b23914b19c1eb8b249930175cd3d75504bbd840dc4da89b91625a0f417e103',
}
assert all(sha(path) == expected for path, expected in sgl_sources.items())
sgl_logs = [
    'logs/r01_sgl_adapters_20261228_110012_m38bH1.log',
    'logs/r01_sgl_csr_guard_20261228_110052_4clMPx.log',
    'logs/r01_sgl_float32_20261228_110217_06V0tX.log',
    'logs/sgl_exact_gradient_review_20261228_110020_Bh9OnO.log',
]
assert all('STATUS=PASS EXIT=0' in (root / path).read_text() for path in sgl_logs)
record = {
    'status': 'IMPLEMENTED_COMPONENT_TESTS_PASS', 'method': 'SGL', 'variant': 'SGL-ED',
    'source_sha256': sgl_sources, 'test_log_sha256': {path: sha(path) for path in sgl_logs},
    'test_groups': 10, 'previous_passing_groups_not_repeated': True,
    'environment': {'numpy': '2.2.6', 'scipy': '1.15.3', 'torch': '2.8.0+cpu'},
    'source_commit': 'c56328817daa6ebd7669cb9c0429a1f0f3dad5b9',
    'primary_receipt': 'logs/sgl_primary_20261228T075506Z_d5f555cf.json',
    'parameters': sorted(r01_sgl.PARAMETERS['SGL']),
    'dependencies': list(r01_sgl.DEPENDENCIES), 'source_files': list(r01_sgl.SOURCE_FILES),
    'independent_probe_max_absolute_gradient_error': 8.881784197001252e-16,
    'recovery': r01_sgl.RECOVERY_STATUS, 'optimizer_checkpoint': False,
    'ram_boundary': 'explicit allocation estimate; not whole-process RSS enforcement',
    'scientific_numeric_settings_approved': False, 'scientific_qualification': False,
    'windows_acceptance': False, 'full_study_run': False,
}
note = '''# SGL-ED: реализованный компонент F04

Владелец утвердил вариант SGL-ED. Численные сетки этим решением не заданы.
Реализация и 10 групп контролей готовы. Интеграцию в реестр выполняет основной агент.
Научный допуск 122/122 не менялся; исследование и Windows-приёмка не выполнялись.

## Первичные источники

- [Статья, версия 4](https://arxiv.org/html/2010.10783v4), разделы 3.1–3.3.
- [Авторский SGL.py](https://github.com/wujcan/SGL-Torch/blob/c56328817daa6ebd7669cb9c0429a1f0f3dad5b9/model/general_recommender/SGL.py).
- [Авторский PairwiseSamplerV2](https://github.com/wujcan/SGL-Torch/blob/c56328817daa6ebd7669cb9c0429a1f0f3dad5b9/data/sampler.py).
- [Авторская L2-функция](https://github.com/wujcan/SGL-Torch/blob/c56328817daa6ebd7669cb9c0429a1f0f3dad5b9/util/pytorch/loss.py).

Снимки и SHA источников: `logs/sgl_primary_20261228T075506Z_d5f555cf.json`.
Авторский код прочитан; его обучение и загрузка данных не запускались.

## Точный механизм

В начале каждой эпохи выбираются два независимых равномерных подмножества рёбер
без возвращения, каждое размера floor(E*(1-ssl_ratio)). Каждый граф нормируется
по собственным степеням D^(-1/2) A D^(-1/2). Один view используется на всех слоях.
Обучение рекомендации и итоговые прогнозы используют полный исходный граф.
Все слои 0..L усредняются с обязательными равными layer_weights.

В каждой эпохе E троек. Пользователь равновероятен, положительный объект равновероятен
среди его связей, отрицательный — среди всех отсутствующих связей, включая холодные
колонки. Последний неполный пакет сохраняется. Закон выборки соответствует авторскому
V2; совпадение последовательности старого авторского RNG не утверждается.

Потеря — сумма BPR, ssl_weight*(user InfoNCE + item InfoNCE) и l2*половины суммы
квадратов исходных векторов выбранных троек. Потери суммируются по пакету.
Повторные появления узла не удаляются. Направление контраста — view1→view2.
Пользовательские и предметные знаменатели раздельны и содержат свои полные группы.
Общий контраст между пользователями и объектами либо контраст только внутри пакета
не применяются. Собственная функция autograd блоками считает logsumexp и повторно
вычисляет ограниченные блоки logits при обратном проходе, не сохраняя batch×catalog.

## Контракт и ресурсы

`fit('SGL', matrix, *, seed, stop, **params)` возвращает `score(user)` длины полного
каталога. `PARAMETERS['SGL']` — исчерпывающий обязательный набор. Все числа поступают
из зарегистрированной конфигурации. `control_parameters()` в тестовом файле — только
маленькая проверочная фикстура. Она не исполняет обучение при импорте файла.
SOURCE_FILES содержит r01_sgl.py и неизменённый r01_neural_adapters.py; зависимость
от boot.py через используемые общие функции отсутствует. Torch импортируется лениво.

Вход — канонический бинарный CSR. Дубли положительных связей, повреждённые индексы,
небинарные значения, пустые обучающие пользователи и пользователи без отрицательного
кандидата отклоняются. Строки и колонки молча не удаляются. Холодные колонки сохранены.
Поддерживаются явные CPU float32/float64 и число потоков. max_bytes проверяет оценку
аллокаций до создания модели; ограничение RSS операционной системой не реализуется.
Остановка кооперативна, включая прямой/обратный контрастивный проход. Прерванное обучение
перезапускается целиком с seed. Checkpoint весов/Adam/RNG не заявлен; F08 остаётся открыт.
Число эпох задаётся явно. Сам адаптер не читает validation/test для раннего останова.

## Свидетельства

Первый запуск: 9 групп PASS на NumPy 2.2.6 / SciPy 1.15.3 / Torch 2.8.0+cpu,
`logs/r01_sgl_adapters_20261228_110012_m38bH1.log`.
После добавления структурного CSR guard повторена только затронутая группа:
`logs/r01_sgl_csr_guard_20261228_110052_4clMPx.log`, PASS.
Десятая отдельная группа проверила float32 loss/обоих градиентов относительно плотного
эталона и реальное обучение/score: `logs/r01_sgl_float32_20261228_110217_06V0tX.log`, PASS.

Контроли включают независимые NumPy forward/loss/finite difference, прямой плотный
autograd-эталон, неправильные merged/batch-only/dedup/mean варианты, 181×193 каталог,
неполный пакет, два view на эпоху, отсутствие dense user×item, отмену внутри backward,
реальную остановку после двух Adam updates и побитовый полный restart.
Независимый агент дополнительно проверил скалярный эталон обоих градиентов, повторные
индексы, отрицательный upstream multiplier, четыре размера блоков и общие leaf-тензоры.
Максимальная абсолютная ошибка 8.88e-16 — наблюдение только его маленькой float64-фикстуры.
Лог: `logs/sgl_exact_gradient_review_20261228_110020_Bh9OnO.log`.
'''
publish('r01_sgl_component', record, note)

tower_sources = {
    'MAG_REAL/scripts/r01_two_tower.py': '3c6383aad27ce409e3aec0ea2e5279cb930659272e1d00f5bb9f48e869fcd6d2',
    'scripts/check_r01_two_tower.py': 'e83dd94fb7a3902a52e3d25cdbd2bf64f957c5abe3c5b2a5002beb525e0eb903',
    'MAG_REAL/scripts/r01_neural_adapters.py': 'fc71a5307beed35620a5a66d27e5aaef1581e84335e2339fcd8e2962ce9f96b0',
}
assert all(sha(path) == expected for path, expected in tower_sources.items())
tower_logs = ['logs/r01_two_tower_20261228_105813_WGjneq.log',
              'logs/two_tower_boundary_review_20261228_110217_c0kqC3.log']
assert all('STATUS=PASS EXIT=0' in (root / path).read_text() for path in tower_logs)
tower = {
    'status': 'PASS_COMPONENT_ONLY', 'reviewer': 'pilot_code_compat_design',
    'source_sha256': tower_sources, 'log_sha256': {path: sha(path) for path in tower_logs},
    'author_suite': '6 groups PASS, read without repeat',
    'independent_probe': '6 exact normalization Jacobians and unsampled/cold all-parameter L2 gradients',
    'blocking_findings': [], 'files_modified_by_reviewer': False,
    'environment': {'numpy': '2.2.6', 'scipy': '1.15.3', 'torch': '2.8.0+cpu'},
    'scientific_qualification': False, 'windows_acceptance': False,
    'optimizer_checkpoint': False, 'os_rss_enforcement': False,
}
tower_note = '''# Независимое ревью Two-Tower

Статус: PASS_COMPONENT_ONLY. Открытых блокирующих замечаний нет.
Ревьюер не редактировал код и не повторял шесть уже успешных групп автора.
Итоговые SHA файлов и журналов записаны в соседнем JSON.

Проверены обе реальные нелинейные ID-MLP: lookup+bias эквивалентны первому
линейному слою над one-hot ID; обязательные скрытые слои и активации остаются.
Выходы нормируются через max(norm, epsilon); cosine/BPR и mean reduction согласованы
с объявленным вариантом. L2/2 распространяется на все параметры явно, включая bias
и невыбранные ID. Числовые значения не являются настройками научного исследования.

Прочитаны независимые NumPy forward/loss/finite-difference контроли автора,
реальный 181-row fit, сохранение холодных колонок, точный negative pool,
отмена/полный restart, сохранение исходной CSR, глобального RNG/потоков,
ранний memory guard и строгая проверка дублированных/небинарных входов.
Первый слой lookup не создаёт плотные one-hot или user×item таблицы.
Кеш итоговых item embeddings создаётся ограниченными пакетами.

Дополнительный собственный контроль проверил аналитические Jacobian нормировки
обеих башен над и под epsilon и в нулевой точке: шесть условий PASS.
Второй контроль показал точный l2*weight градиент на невыбранном пользовательском ID
и холодном предметном ID: это различает all_parameters и sampled-only regularization.
Лог: `logs/two_tower_boundary_review_20261228_110217_c0kqC3.log`.

Границы: нет научной квалификации, Windows-приёмки, полного датасета или измерения
скорости. Память проверяется оценкой аллокаций. Interrupted fit перезапускается целиком;
checkpoint модели/optimizer/RNG не объявлен. F08 и полный допуск остаются отдельными.
'''
publish('r01_two_tower_independent_review', tower, tower_note)
print('STATUS PASS; production sources unchanged; no Git, registry, manifest or admission writes')
