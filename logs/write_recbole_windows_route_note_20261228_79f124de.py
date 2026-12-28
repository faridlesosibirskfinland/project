#!/usr/bin/env python3
"""Describe the selected dependency audit and already completed local controls."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('receipt')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    receipt = root / args.receipt
    result = json.loads(receipt.read_text())
    if result['status'] != 'PASS_SELECTED_ROUTE_ARTIFACT_AND_METADATA_CHECKS':
        raise RuntimeError('ARTIFACT_AUDIT_NOT_PASSED')
    logs = [
        root / 'logs/r01_library_contract_control_20261228_121646_B2NYl3.log',
        root / 'logs/r01_library_dynamic_delta_20261228_121811_t7Fa5c.log',
    ]
    controls = []
    for path in logs:
        content = path.read_text()
        match = re.search(r'Ran (\d+) tests in ([\d.]+)s\s+OK\s+END=.* STATUS=PASS EXIT=0', content)
        if not match:
            raise RuntimeError('LOCAL_CONTROL_FOOTER:' + path.name)
        controls.append({'path': str(path.relative_to(root)), 'sha256': sha(path),
                         'ran_groups': int(match.group(1)),
                         'test_names': re.findall(r'^(test_\w+) ', content, re.M),
                         'scope': 'Previously completed Linux Python 3.12 controls; read only by this audit'})
    checks = {
        'schema': 1, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'artifact_audit': {'path': str(receipt.relative_to(root)), 'sha256': sha(receipt)},
        'local_controls_read_without_rerun': controls,
        'models_exercised_by_existing_controls': ['NeuMF', 'RecVAE', 'DiffRec', 'NGCF'],
        'features_exercised': ['Config', 'create_dataset', 'create_samplers', 'get_dataloader',
            'Trainer/RecVAETrainer', 'epoch training', 'native model predict/full_sort_predict',
            'cold full catalog', 'model/optimizer/RNG/loader checkpoint recovery',
            'NeuMF/NGCF dynamic negative sampling'],
        'versions_reported_by_component_agent_and_matched_to_official_wheel_metadata': {
            x['metadata']['name']: x['metadata']['version'] for x in result['new_wheels']},
        'blocked_universal_install': 'RecBole 1.2.1 requires Ray >=1.13.0,<=2.6.3; no CPython3.13 Windows wheel in that range',
        'route_profile': 'Explicit limited four-model profile; not a universal RecBole installation',
        'native_windows_four_model_acceptance': 'PENDING',
        'scientific_qualification': 'UNCHANGED',
        'auditor_executed_imports_or_training': False,
        'auditor_changed_existing_production_files': False,
        'auditor_created_only_project_logs_and_external_download_workspace': True,
    }
    companion = receipt.with_name(receipt.stem + '_control_binding.json')
    with companion.open('x', encoding='utf-8') as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
        f.write('\n')
    versions = {x['metadata']['name']: x['metadata']['version'] for x in result['new_wheels']}
    categories = [
        ('Четыре модели', ['recbole']),
        ('Таблицы и загрузка', ['pandas', 'python-dateutil', 'pytz', 'tzdata', 'pyyaml']),
        ('Импорт оценщика библиотеки', ['scikit-learn', 'joblib', 'threadpoolctl']),
        ('Журналы и progress', ['tqdm', 'colorlog', 'colorama', 'texttable']),
        ('SummaryWriter и его обязательные зависимости', ['tensorboard', 'absl-py', 'grpcio',
             'markdown', 'protobuf', 'tensorboard-data-server', 'werkzeug', 'packaging', 'pillow']),
    ]
    rows = []
    for purpose, names in categories:
        packages = ', '.join(f'[{name} {versions[name]}](https://pypi.org/project/{name}/{versions[name]}/)' for name in names)
        rows.append(f'| {purpose} | {packages} |')
    skipped = [item['wheel']['name'] + ': ' + ', '.join(item['skipped_nonlibrary_data_members'])
               for item in result['new_wheels'] if item['skipped_nonlibrary_data_members']]
    skipped_text = '\n'.join('- `' + x + '`' for x in skipped) if skipped else 'Нет файлов `.data`, которые текущий загрузчик должен был бы установить за пределами purelib/platlib.'
    range_bytes = sum(x['range_bytes_read'] for x in result['existing_layout_evidence'])
    text = f'''# RecBole 1.2.1: состав зависимостей четырёх маршрутов R01 на Windows

## Результат

Подготовлен отдельный список **{result['added_wheels']} новых проверенных wheel-файлов**.
Он дополняет прежние {result['existing_wheels']} до {result['combined_wheels']} пакетов.
Python **3.13.17**, Torch **2.8.0+cpu**, NumPy **2.2.6** и SciPy **1.15.3** сохраняются.
Этот аудит не менял `MAG_REAL/scripts/wheels.json`, загрузчик, среду студента,
производственные исходники, протокол или научный допуск. Добавлены только новые отчёты
и скрипты в `logs/`; скачанные колёса находятся вне репозитория.

Готовый состав для включения владельцем интеграции:
`{result['new_wheel_list']}`. Формат каждой записи — `name`, `url`, `size`, `sha256`,
как у действующего `wheels.json`.

Технический итог: **PASS_SELECTED_ROUTE_ARTIFACT_AND_METADATA_CHECKS**.
Натурный импорт и выполнение этих четырёх моделей на Windows: **PENDING**.
Научный запуск и квалификация 122 методов этим результатом не подтверждаются.

## Поддерживаемый путь

Профиль ограничен NeuMF, RecVAE, DiffRec и NGCF в существующем диспетчере R01:
`library_engine` → `recbole.config.Config` → `recbole.data` → соответствующая модель →
`get_trainer` → `Trainer` или `RecVAETrainer`.
Импорт `recbole.utils` загружает `torch.utils.tensorboard.SummaryWriter` и `texttable`.
Импорт `recbole.evaluator.metrics` требует `scikit-learn`, даже когда итоговые метрики
исследования считает внешний оценщик. Это учтено в составе.

Набор содержит обязательную транзитивную зависимость выбранных библиотек для Windows3.13,
без extras для тестов, документации, дополнительных форматов данных или сетевых сервисов.
Сохранённые 14 базовых колёс остаются в поставке; среди них уже имеются MarkupSafe,
typing_extensions и setuptools, нужные новым зависимостям.

| Назначение | Точные дополнительные версии и официальные источники |
|---|---|
{chr(10).join(rows)}

Для protobuf выбран `protobuf-6.33.0-cp310-abi3-win_amd64.whl`.
Тег ABI3 совместим с указанным CPython3.13; это не подтверждает исполнение бинарного
модуля на машине студента. У tensorboard-data-server0.7.2 выбран официальный pure-Python
wheel. Профиль использует запись событий SummaryWriter; отдельный исполняемый
TensorBoard data-server для Windows не заявляется.

## Что проверено в артефактах

У всех {result['added_wheels']} новых колёс проверены официальный URL PyPI,
размер, SHA-256, CRC ZIP, отсутствие повторных и небезопасных имён, корректное
декодирование имён, возможность представить их в UTF-8, разрешённые Windows имена,
метаданные версии и Python, совместимые wheel tags и активные Windows Requires-Dist.
Для полной объединённой раскладки из {result['combined_wheels']} пакетов проверены
**{result['combined_casefold_install_paths']} установочных путей**: коллизий без учёта
регистра нет. Учитывается именно преобразование `.data/purelib` и `.data/platlib`
из текущего `boot.unpack`, а не поведение pip.

Новая загрузка: **{result['added_download_bytes']} байт**
({result['added_download_bytes'] / 1024**2:.2f} MiB).
Суммарный заявленный размер новых ZIP-членов после распаковки:
**{result['added_uncompressed_bytes']} байт** ({result['added_uncompressed_bytes'] / 1024**2:.2f} MiB).
Эти числа не являются оценкой общей оперативной памяти и не заменяют проверку
свободного диска с учётом прежней среды, новой среды и кэша колёс.

Старые Torch/NumPy/SciPy и остальные базовые wheel-файлы целиком повторно не загружались.
Для выявления коллизий прочитаны только центральные каталоги ZIP и METADATA по HTTP Range
из прежних официальных URL: всего {range_bytes} байт. Полная криптографическая проверка
старых архивов этим аудитом не повторялась; их pins оставлены прежними.

Пропускаемые загрузчиком новые `.data`-члены:

{skipped_text}

## Граница полной установки RecBole

Это **не универсальная установка RecBole 1.2.1**. Его исходная METADATA объявляет
`ray>=1.13.0,<=2.6.3`. Проверены все14 стабильных релизов этого диапазона и один rc;
совместимых Windows CPython3.13 wheels нет. Список версий/файлов и SHA снимка официального
PyPI API сохранены в основном JSON. Источники:
[RecBole1.2.1 METADATA/API](https://pypi.org/pypi/recbole/1.2.1/json),
[Ray release API](https://pypi.org/pypi/ray/json).

Явно исключены `quick_start`, Ray/distributed runners, вызовы HyperTuning,
`get_flops`/THOP, `get_environment`/psutil, Plotly/LaTeX-отчёты и WandB.
`HyperTuning` импортируется библиотекой как класс, но его hyperopt-путь не вызывается.
Неиспользуемые обязательные записи RecBole о Ray/THOP/tabulate/Plotly/psutil
не объявляются удовлетворёнными. Сетка исследования исполняется собственным
диспетчером проекта. Поддержка других маршрутов требует отдельной проверки.

Исходная RecBole1.2.1 также несовместима с частью новых NumPy/SciPy API без адаптера:
Config использует старые NumPy scalar aliases, а NGCF — удалённый DOK `_update`.
В текущей работе компонента эти места заменены ограниченным совместимым Config и
эквивалентным построением NGCF-графа. Проверка только наличия wheel сама по себе
эти несовместимости не исправляет. pandas2.2.3 сохранён; его предупреждение о будущей
pandas3.0 не является разрешением автоматически обновить pandas.

## Уже выполненное исполнение и следующий контроль

Прочитаны два существующих журнала агента компонентов, без повторного запуска:

- `{controls[0]['path']}`: пять групп PASS; реальные fit/score всех четырёх моделей,
  холодный полный каталог, effective configuration и точное продолжение checkpoint.
- `{controls[1]['path']}`: две целевые группы PASS; dynamic negatives NeuMF/NGCF
  и ранее проверенный отказ пустого popularity support. Это не семь разных групп.

Это локальное исполнение Linux/Python3.12 с Torch2.8CPU, NumPy2.2.6, SciPy1.15.3
и указанными версиями зависимостей. Совпадение версий с доступными Windows wheels
не заменяет проверку Windows3.13. В JSON-привязке сохранены SHA обоих журналов.

После включения состава в подписанную поставку штатный `boot.unpack` создаст новую
`env313_<signature>`. Прежнюю среду он не изменяет; подпись включает bytes-SHA
`wheels.json` и прежние runtime pins. Загрузчик не запускает pip и не вычисляет
транзитивные зависимости: весь приведённый состав должен быть включён явно.

Следующий необходимый контроль — отдельный натурный smoke четырёх библиотечных маршрутов
в новой среде Windows студента, на маленьких контрольных данных. Старые семь уже принятых
групп повторять ради этого аудита не требуется. Пилот скорости и полная научная очередь
не запускались. Native acceptance и scientific qualification не изменялись.

## Квитанции и ограничения аудита

- Основной JSON: `{receipt.relative_to(root)}`; SHA-256 `{sha(receipt)}`.
- Привязка прочитанных контролей: `{companion.relative_to(root)}`.
- Скрипт проверки: `logs/review_recbole_windows_route_20261228_95ec2a0f.py`.
- Первичная metadata: `logs/review_recbole_windows_metadata_20261228_d8051ca7.py`.
- Журнал завершения: `logs/recbole_windows_route_layoutfix_20261228_122111_VFN6T8.log`.
- Предыдущий журнал `logs/recbole_windows_route_artifacts_20261228_121831_zwAeAR.log`
  сохраняет ошибку самого анализатора: он ошибочно считал вложенные vendored METADATA
  setuptools отдельными корневыми METADATA. Выбор исправлен на корневой dist-info;
  это не неисправность колеса и не отказ проверки моделей.

Ни загруженный сторонний код, ни Windows DLL этим аудитом не исполнялись. Он проверяет
официальные артефакты и состав. Локальные научные параметры, данные, результаты,
допуск, Git и удалённый репозиторий не изменены.
'''
    note = receipt.with_suffix('.md')
    with note.open('x', encoding='utf-8') as f:
        f.write(text)
    print('NOTE', note.relative_to(root), 'SHA256', sha(note))
    print('CONTROL_BINDING', companion.relative_to(root), 'SHA256', sha(companion))
    print('STATUS: PASS_READ_ONLY_DOCUMENTED_SCOPE')


if __name__ == '__main__':
    main()
