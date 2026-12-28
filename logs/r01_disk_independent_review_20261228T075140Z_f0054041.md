# Независимое ревью интеграции дискового R01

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
