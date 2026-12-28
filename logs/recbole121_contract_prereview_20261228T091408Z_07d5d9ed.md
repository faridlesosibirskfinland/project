# RecBole 1.2.1 · независимое предварительное ревью контракта R01

Статус: **SOURCE_REQUIREMENTS_REVIEW_ONLY**. Прочитаны исходные
`library_catalog.py`, `library_engine.py`, вызывающие пути R01 и официальный
wheel RecBole 1.2.1. Модели не создавались и не обучались. Успешный Windows
контроль предыдущего выпуска не повторялся. Эта запись относится к состоянию
до новой правки; она не является приёмкой реализации.

## Фактические риски и адресные проверки

| Риск исходного контракта | Требование к исправлению и различающая проверка |
|---|---|
| `scorer` отклоняет весь запуск при хотя бы одном item без положительного взаимодействия. Передаются только `.inter`, поэтому RecBole не знает полный каталог. | Все past-only IDs передать в `.user`/`.item` без вымышленных `.inter`. Проверить полноту обратного отображения IDs и равенство оценки cold item прямому нативному вызову каждой из четырёх моделей. Нулевое значение само по себе допустимо, если его вычислила модель; подстановка заглушки недопустима. |
| R01 ранжирует только пользователей с положительным train history. При этом RecBole `UserDataLoader` перечисляет `arange(user_num)`, включая padding и feature-only users. | Не добавлять negative-only пользователей в канонический R01 output. Отдельно проверять full item catalog и допустимость прямого zero-history model query. Не объявлять автоэнкодерный loader обучением только на positive users без проверки его реального домена. |
| Старый allowlist не охватывает реальные параметры четырёх моделей: NGCF `hidden_size_list`, dropout/regularization; RecVAE mixture/KL/число encoder/decoder проходов; DiffRec noise/sampling; NeuMF обе ветви и pretrain. `Config` дополнительно читает CLI поверх `config_dict`. | Строгий schema каждого метода и изолированный R01 `Config._load_cmd_line`. Пропущенный обязательный параметр и неиспользуемый ключ должны отклоняться. Проверить реальные model/trainer/sampler settings против зарегистрированных значений. Не включать pretrain или time-aware режим без необходимых входов. |
| Старый `Worker.identity` включает только переданные params, один model source и версии. Полный prediction cache возвращается до создания Worker. | Каноническая effective config, фактические версии и весь применяемый код должны входить в worker identity **и** request binding до cache return. Смена relevant YAML/trainer/helper при прежнем номере версии должна отвергать старый checkpoint/cache. Исключать временные пути можно только при отдельной привязке содержимого train-файлов. Учесть `heldout.checkpoint`. |
| NGCF вызывает удалённый `dok_matrix._update`. `Config.compatibility_settings` обращается к удалённым NumPy2 `float_`, `complex_`, `unicode_`. | Совместимость исправить локально, без подмены модели или версий. Для NGCF сравнить построенную binary symmetric adjacency и `D*A*D` с исходной формулой, сохраняя её `1e-7`. Учесть обращения к `np.float` в RecBole `Interaction`; простой no-op Config недостаточен. |
| DiffRec `sampling_steps > 0` вызывает шум `q_sample` даже при `sampling_noise=False`; второй флаг включает дополнительный reverse noise. Старый resume пропускает готовые users, но возвращает RNG к training checkpoint. | Сохранить последовательность scoring RNG. Согласованный инженерный вариант — проиграть предыдущие канонические score-запросы без переобучения. Проверить прерывание после первой готовой строки: оставшиеся scores и полный итог должны совпасть с непрерывным запуском при тех же настройках. Не присваивать скрыто `sampling_steps=0`. |
| Popularity negative sampler выбирает только items из `.inter`, а насыщение проверяет по полному `item_num`. Добавленный cold item может скрыть отсутствие доступных popularity negatives и привести к бесконечному rejection loop. | До loader проверять непустой negative support у каждого обучающего пользователя. Контрпример: `u0→i0,i1; u1→i0; i2 cold`. Uniform имеет negative `i2`, popularity для `u0` не имеет ни одного. Следует явно отказать этому запросу без подмены distribution. Stop снаружи loader не прерывает такой внутренний цикл. |
| Dynamic negative sampler требует `loader.get_model(model)` из обычного `Trainer.fit`; Worker вызывает `_train_epoch` напрямую. RecBole также округляет фактический batch через sampler multiplicity. | Если dynamic поддержан, привязать model; иначе явно отказать. Зафиксировать `loader.step` и `_batch_size`, не выдавать заданный batch за фактический без сверки. |

## Обучающие checkpoint

Исходный Worker уже сохраняет оба optimizer state для RecVAE, model state с
`prior.encoder_old`, DiffRec `Lt_count`/`Lt_history`, Python/NumPy/Torch RNG,
CUDA RNG при GPU и `loader.generator`. Остановка во время эпохи помечает Worker
dirty; неполная эпоха не сохраняется. Это восстановление по границе эпохи.
Не требуется объявлять восстановление внутри batch/эпохи. При изменении этого
пути достаточно адресной проверки прерывания и следующей эпохи с сравнением
модельного, optimizer и RNG state; прежние независимые проверки других
алгоритмов повторять не нужно.

## Доказательства

- Официальный wheel SHA256:
  `9c9948202011f37eb0a7c6768129313f00d6403ad221ec940d5e2d5d5f33a407`.
- Источник:
  <https://files.pythonhosted.org/packages/ab/fe/7d606cb7cd2b166a36b100cb9435d21014ceee16c192d972deb0976967a8/recbole-1.2.1-py3-none-any.whl>.
- Полная извлечённая копия: `/workspace/scratch/506e1841ab37/f04_recbole121_probe`.
- Все hashes извлечённых файлов: `logs/recbole121_primary_full_20261228T091107Z_e677b40b.json`.
- Узкая статическая проверка и scalar support counterexample:
  `logs/recbole121_contract_prereview_20261228_121406_zRzimA.log`.
- Сводка проверенных source observations:
  `logs/recbole121_contract_prereview_20261228T091408Z_07d5d9ed.json`.
- Воспроизводимый проверочный скрипт:
  `logs/review_recbole_contract_requirements_20261228_c9b46da1.py`.

Научные параметры, численные сетки и квалификация не назначались. Перечисленные
контроли являются требованиями к адресной инженерной проверке, а не её вымышленным
результатом. Финальное diff-review должно проверять новую реализацию и её журнал.
