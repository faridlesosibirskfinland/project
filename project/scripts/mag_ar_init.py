#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MAG. Register the approved AutoResearch scope and propose an experiment protocol."""
from contextlib import redirect_stdout, redirect_stderr, ExitStack
from datetime import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import secrets
import sys
import traceback

MARK = "<!-- MAG-AR-INIT-v1 -->"
BASE = {
    "PROJECT_CONTEXT.md": "047128dc7969d91ae7b440d5503025229be083cd14c2d06dc9e005bee523bb45",
    "CURRENT_STATE.md": "2d76c075f03aa872867e2fbed18c14b524e8917cd0044bd150d864ac5b4051a5",
    "README_PROJECT_HISTORY.md": "abcfe9ed39534207490ef2414e730f87d1605d57c61e86923319d3306e393818",
}
DRAFT = "MAG_DRAFT.md"
TEXT = {
    "PROJECT_CONTEXT.md": """## Решение AR-INIT от 24.12.2026

Пользователь согласовал включение адаптации AutoResearch Андрея Карпати в MAG до завершения INIT.
Предмет адаптации — автоматизация исследовательского цикла в рамках единого воспроизводимого протокола.
Согласование направления не утверждает D01–D13, конкретные методы, бюджеты или запуск экспериментов.
Описание адаптации и предложения по её проверке см. в разделе AR-INIT файла MAG_DRAFT.md.""",

    "CURRENT_STATE.md": """## Контрольная точка AR-INIT

INIT INCOMPLETE. В контексте зафиксировано решение об адаптации AutoResearch.
В MAG_DRAFT.md добавлена проектная спецификация. Реализация и натурная проверка не выполнялись этим шагом.
Пункт TODO не назначен. Следующее действие — согласовать открытые решения и ограничения адаптации.
Запуск цикла, создание репозитория и завершение INIT этим решением не разрешены.""",

    "README_PROJECT_HISTORY.md": """## 24.12.2026 — AR-INIT

Пользователь согласовал включение адаптации AutoResearch до завершения INIT.
Добавлены требование, проект спецификации и контрольная точка. Существующий черновик сохранён.
Согласование экспериментального протокола и приёмка остаются открытыми.""",

    DRAFT: """## AR-INIT. Адаптация AutoResearch для MAG

Согласовано включение адаптации. Приведённые ниже процедуры и критерии предложены для обсуждения.
Первоисточник — [Andrej Karpathy, autoresearch](https://github.com/karpathy/autoresearch/blob/master/program.md).
Перед реализацией сохранить идентификатор использованной редакции первоисточника.
В MAG переносим цикл выдвижения гипотез, ограниченных проб, измерений и регистрации решений.
Метрика языковой модели, пятиминутный бюджет и сброс истории Git в MAG не переносятся.

### Два режима

1. Основное сравнение. До старта определить матрицу методов, наборов и конфигураций.
   Локальный исполнитель обходит матрицу без вызова модели на каждом запуске. Результат одной пробы
   не меняет состав следующих проб. Автоматический выбор параметров использует только валидацию.
2. Поиск идей. Отдельная серия с собственным бюджетом. Codex предлагает гипотезу и одно
   проверяемое изменение в разрешённой области. Исполнитель возвращает сводку по валидации.
   Решение о следующем изменении принимается после серии. Новая идея остаётся разведочным результатом.
   Для включения в основное сравнение нужны согласование, новая версия протокола и честная проверка
   на данных, которые не использовались для отбора. Не заменять результаты исходной серии.

### Предлагаемый порядок

- M03. До запуска зафиксировать данные, границы времени, правила пользователей и кандидатов,
  метрики, базовые реализации, порядок разрешения равенств, генераторы случайных чисел,
  окружение, допустимые изменения и правила отбора. Сохранить хеши входов и оценщика.
- M03. Задать для каждой пары метод–набор число проб, время, память и политику повторов.
  Учитывать стоимость ошибок. Равное число проб не означает равное время. До согласования
  бюджета запуск заблокирован. Зафиксировать правило для методов без настраиваемых параметров.
- M04. Разделить контроллер, исполнителя и итоговый оценщик. У контроллера и исполнителя
  поиска нет доступа к тестовым событиям, тестовым метрикам и исходным файлам с будущими событиями.
  Обеспечить изоляцию средствами среды выполнения. Одной инструкции агенту недостаточно.
- M04. Исполнитель получает идентификатор серии и разрешённую конфигурацию. Проверяет
  контрольные суммы и остаток бюджета. При нарушении условий останавливает серию и пишет причину.
  После прерывания восстанавливает остаток бюджета из журнала. Завершённые пробы не повторяет.
- M05. Зафиксировать отобранные конфигурации и правило финального переобучения до теста.
  Отдельный оценщик выполняет только заранее заданные итоговые оценки и повторы.
  Запретить обратную связь с теста в поиск. При ошибке зарегистрировать инцидент.
- M06. Отчёт разделяет основную и разведочную серии. Указать все неудачи, пропуски,
  фактические затраты, ограничения и неопределённость. Победитель заранее не задаётся.

### Минимальная запись одной пробы

Идентификаторы серии, пробы и родительской гипотезы, режим, версия протокола, отпечатки кода
и данных, метод, набор, параметры, seed, окружение, команда без секретов, время начала и конца,
затраты, статус, метрики, решение и причина. При ошибке метрика отсутствует. Не записывать ноль
вместо пропуска. Хранить исходный результат и отдельное решение об отборе.

### Проверки для будущего M04

| Проверка | Ожидаемое поведение |
|---|---|
| AR01. Запрос тестовых данных из поиска | Среда отклоняет запрос. Событие зарегистрировано |
| AR02. Изменение оценщика или разбиения | Следующая проба заблокирована до выяснения причин |
| AR03. Исчерпан бюджет или отсутствует лимит | Новая проба не стартует |
| AR04. Остановка и повторный запуск | Нет дубликатов завершённых проб и сброса затрат |
| AR05. Ошибка, тайм-аут, нехватка памяти | Причина и затраты сохранены. Метрика отсутствует |
| AR06. Повтор отбора из журнала | При том же правиле получен тот же выбор без доступа к тесту |
| AR07. Изменение гипотезы в разведочной серии | Основная матрица и её результаты неизменны |

### Что требуется согласовать

Предлагается оставить основную серию фиксированной. Нужен ли отдельный адаптивный поиск в первой версии?
Какие изменения в нём допустимы? Каковы бюджет, критерий отбора, правило равенства и условия остановки?
На каком отдельном ресурсе или в какой изолированной среде будет выполняться итоговый оценщик?
До решения этих вопросов документ остаётся предложением. D01–D13 сохраняют прежний статус."""
}

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def sha(data):
    return hashlib.sha256(data).hexdigest()

class Mirror:
    def __init__(self, console, logfile):
        self.console, self.logfile = console, logfile
    def write(self, data):
        for stream in (self.logfile, self.console):
            stream.write(data)
            stream.flush()
        return len(data)
    def flush(self):
        self.logfile.flush()
        self.console.flush()

def prepare():
    print("TASK=AR-INIT TODO=UNASSIGNED ACTION=DOCUMENT_SCOPE CHECK=PRESERVE_PREFIX")
    suffix = {k: ("\n\n" + MARK + "\n" + v + "\n").encode() for k,v in TEXT.items()}
    with ExitStack() as stack:
        files, old, todo = {}, {}, []
        for name in (DRAFT, *BASE):
            p = Path(name)
            if p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1:
                raise RuntimeError("Missing or unsafe project document: " + name)
            f = stack.enter_context(p.open("r+b"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            data = f.read()
            files[name], old[name] = f, data
            if suffix[name] in data:
                print("ALREADY_PRESENT", name)
                continue
            if MARK.encode() in data or "AR-INIT" in data.decode("utf-8"):
                raise RuntimeError("Different AR-INIT section: " + name)
            if name in BASE and sha(data) != BASE[name]:
                raise RuntimeError("Changed since the MAG snapshot: " + name)
            if name == DRAFT:
                if sha(data[:4618]) != "fe0adf648c971dd816b03bcb3427c665d3a6c0e8aea54c1d3f42a85b91cb9ca6":
                    raise RuntimeError("Unexpected MAG_DRAFT prefix")
                if len(data) <= 4618 or b"M01" not in data or b"M06" not in data:
                    raise RuntimeError("Missing proposal from Codex")
            print("BEFORE", name, len(data), sha(data))
            todo.append(name)
        if not todo:
            print("NO_CHANGES")
            return
        if Path("TODO.md").exists():
            raise RuntimeError("TODO now exists. Reconcile the current plan before applying this snapshot.")
        for name in todo:
            f = files[name]
            if not os.path.samestat(os.fstat(f.fileno()), Path(name).stat()) or Path(name).read_bytes() != old[name]:
                raise RuntimeError("Concurrent edit: " + name)
            f.seek(0, os.SEEK_END)
            f.write(suffix[name])
            f.flush()
            os.fsync(f.fileno())
            check = Path(name).read_bytes()
            if check != old[name] + suffix[name]:
                raise RuntimeError("Verification failed: " + name)
            print("APPENDED",name,len(check),sha(check),"PREFIX=PASS")
    print("INIT=INCOMPLETE AR_SCOPE=RECORDED AR_PROTOCOL=PROPOSED EXPERIMENTS=NONE")

if __name__ == "__main__":
    if Path.cwd().name != "24-12-2026-MAG" or Path("logs").is_symlink():
        sys.exit("Run from MAG root with a local logs directory")
    os.umask(0o077)
    Path("logs").mkdir(exist_ok=True)
    path = Path("logs") / ("mag_ar_init_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(6) + ".log")
    with path.open("x", encoding="utf-8") as log, redirect_stdout(Mirror(sys.stdout, log)), redirect_stderr(Mirror(sys.stderr, log)):
        print("START=" + now(), "LOG=" + str(path))
        rc = 1
        try:
            prepare()
            rc = 0
        except BaseException:
            traceback.print_exc()
        finally:
            print("END=" + now(), "STATUS=" + ("PASS" if rc == 0 else "ERROR"), "EXIT=" + str(rc))
    sys.exit(rc)
