"""Record independent source review and the author's completed focused test log."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

root = Path(__file__).resolve().parents[1]
base = root / "logs" / ("r01_temporal_independent_review_"
    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
paths = ("MAG_REAL/scripts/r01_temporal_adapters.py", "scripts/check_r01_temporal_adapters.py",
         "logs/r01_temporal_review_counterexamples_20261228_102543_i9d2u4.log",
         "logs/r01_temporal_reviewfix_20261228_102633_MEiUxw.log")
result = dict(schema=1, status="PASS_AFTER_TWO_FIXES", reviewer="third_archive_audit",
    scope="RecentPop latest_contact / linear quantile adapter and focused controls",
    source_sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths},
    controls_rerun_by_reviewer=False, scientific_admission_changed=False,
    acceptance_on_windows=False, closed_findings=[
        {"id": "TEMPORAL_COMPLEX_BINARY", "reproduced": True,
         "fix": "Validate original numeric kind/finite/binary data before float cast"},
        {"id": "TEMPORAL_NONFINITE_THRESHOLD", "reproduced": True,
         "fix": "Raise on linear quantile overflow/invalid and require a finite threshold"},
    ])
base.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
base.with_suffix(".md").write_text("""# Независимое ревью RecentPop

Итог: PASS после двух конкретных исправлений. Проверены текущие исходники адаптера
и его пяти контрольных групп, затем прочитан журнал автора
`logs/r01_temporal_reviewfix_20261228_102633_MEiUxw.log` (PASS / 0).
Suite повторно не запускался. SHA файлов зафиксированы в соседнем JSON.

Семантика последовательна: каждая положительная user/item-пара учитывается один раз;
для неё берётся последнее время любого исторического контакта, включая отрицательный.
Порог задаётся явным quantile и правилом linear. Кандидаты времени строго до cut.
Повторные события не умножают популярность; холодные объекты остаются в полном каталоге.
Сам RecentPop не удаляет просмотренные объекты: это делает общий ранжировщик.

Найдены и воспроизведены до исправления два дефекта в допустимости входа:

1. CSR с `1+2j` терял мнимую часть при приведении float и принимался за бинарный.
   Автор добавил проверку исходного dtype и данных до приведения.
2. Для конечных времён `-1e308,+1e308` linear quantile 0.5 давал `-inf` из-за
   переполнения; старый код выдавал два положительных счёта. Автор добавил отказ
   при FloatingPointError и нечисловом/бесконечном пороге.

Контрпримеры записаны в `logs/r01_temporal_review_counterexamples_20261228_102543_i9d2u4.log`.
Новый `test_complex_input_and_overflowing_time_quantile_are_refused` проверяет оба
случая. Исправление отклоняет вход с численным переполнением; другое правило квантиля
не подставляется. Семантика latest_contact не менялась.

В этом scope других блокирующих дефектов не обнаружено. Это source/numerical review,
не полный научный допуск, не замер памяти и не Windows-приёмка. Полнота исходного
исторического потока по-прежнему требует внешней привязки к зарегистрированному файлу;
адаптер проверяет соответствие CSR и предъявленных событий, а не угадывает пропуски.
""", encoding="utf-8")
print("TEMPORAL_REVIEW_JSON:", base.with_suffix(".json").relative_to(root))
print("TEMPORAL_REVIEW_MD:", base.with_suffix(".md").relative_to(root))
print("STATUS: PASS_AFTER_TWO_FIXES; no duplicate test run; no Windows acceptance")
