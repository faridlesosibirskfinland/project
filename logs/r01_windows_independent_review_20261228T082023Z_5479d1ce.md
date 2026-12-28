# Независимое ревью Windows-помощника R01

Статус: PASS_COMPONENT_ORCHESTRATION_ONLY. Два воспроизведённых дефекта закрыты.
Открытых блокирующих замечаний нет. Итоговые SHA и журналы перечислены в соседнем JSON.
Производственные файлы reviewer не изменял.

## Проверенный контракт

CHECK_R01.cmd запускает только stdlib-контроллер через встроенный runtime, сохраняет
stdout/stderr и реальный exit code. Контроллер выбирает уже подготовленное окружение,
не устанавливает пакеты и не выполняет Git update. Он проверяет manifest, создаёт
изолированную копию, направляет временные файлы и кеши в неё, затем запускает версии
зависимостей и tiny catalog integration именно выбранным env Python. Исходные SHA,
Git HEAD и tracked status повторно проверяются. ZIP содержит только result.json и check.log.
Полные рабочие датасеты и live state не используются для обучения/оценки; байты
включённых в поставку assets проверяются и копируются, что явно отражено в квитанции.

## Закрытые находки

1. EXITED_LEADER_DESCENDANT_LEAK. Reviewer воспроизвёл живого потомка после выхода
   исходного процесса и тайм-аута. Теперь POSIX process group очищается независимо
   от живости leader. На Windows собственный Job Object удерживает всё дерево.
   До успешного assignment child ожидает stdin-разрешения; ошибка assignment
   завершает bootstrap без запуска ML или тестового кода. Нормальное завершение
   также закрывает Job. В конце reader/pipe закрываются.
2. FOREIGN_RECEIPT_OVERWRITE. Reviewer воспроизвёл перезапись чужого JSON после
   отказа exclusive create. Исправление удаляет только partial-файлы, созданные
   текущим _artifacts. Чужой JSON остаётся неизменным. Ошибка публикуется отдельным
   новым exclusive receipt; произвольная write_text-перезапись удалена.

Шесть затронутых/новых targeted групп автора прошли, журнал прочитан. Они проверили
реального POSIX-потомка после выхода parent, collision sentinel, очистку собственных
partial JSON/ZIP, Win32 API layout/call order на заглушке, отказ до release, exit7
реального target, timeout/early interruption и реальный локальный copy/ZIP путь.
Полные уже успешные suites reviewer не повторял. Первичный false-positive теста
CMD и оба отрицательных reviewer-примера сохранены в журнале истории.

## Первичные источники bootstrap/Job

CPython v3.13.0 getpath.py прочитан по сохранённому SHA. Его ._pth ветвь непосредственно
задаёт site_import из активной строки import site, поэтому одного -S недостаточно.
Проверочный bootstrap использует верифицированный bare runtime из копии и требует
активные ._pth строки ровно python313.zip и точку. Исходный bare ._pth этому соответствует.
Реальный ML-interpreter env313 вызывается только после разрешения parent.

- [CPython getpath.py](https://raw.githubusercontent.com/python/cpython/v3.13.0/Modules/getpath.py).
- [Microsoft Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects).
- [AssignProcessToJobObject](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-assignprocesstojobobject).
- [Extended limit information](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information).
- [Basic limit information](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_limit_information).

Типы, process access 0x0101, информация класса 9 и флаг KILL_ON_JOB_CLOSE 0x2000
сверены с документацией. Breakaway не разрешается. Это ревью инженерного компонента,
а не подтверждение реального Win32-вызова на компьютере студента.

## Границы заключения

Native Windows acceptance остаётся PENDING. Результаты --local-control всегда
NON_NATIVE. Проверки Win32 API в среде сопровождения используют заглушки.
Не утверждаются научный допуск 122/122, оптимизаторные checkpoints, время полного
исследования, полный RSS или OS isolation финальных меток. 900 секунд относятся
к защите каждого tiny-control child от зависания, не к бюджету исследования.
