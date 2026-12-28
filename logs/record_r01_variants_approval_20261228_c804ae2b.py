"""Record the user's explicit R01 variant decision; grant no scientific admission."""
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
path = ROOT / "logs" / ("r01_variants_owner_approval_" + stamp + ".json")
body = dict(schema=1, recorded_utc=datetime.now(timezone.utc).isoformat(),
    source="Explicit user reply to the current session's R01 variant question",
    user_answer="Принять три предложенных варианта",
    variants={
        "Two-Tower": "Two ID MLPs, normalized cosine score, pairwise BPR; no extra features",
        "SGL": "Author SGL-ED; LightGCN, independent edge-dropped graph views, separate user/item contrastive losses",
        "IRGAN": "Pointwise item recommendation; separate MF generator/discriminator, alternating training, generator ranking",
    },
    approved_scope="Three implementation variants only",
    numerical_settings_approved=False, scientific_admission_granted=False,
    complete_scope=dict(methods=122, cells=538, blocks=68, operations=1214),
    pilot_required=False)
with path.open("x", encoding="utf-8") as target:
    json.dump(body, target, ensure_ascii=False, indent=2)
    target.write("\n")

draft = ROOT / "project/R01_METHOD_CHOICES_DRAFT.md"
initial_draft = ROOT / "R01_METHOD_CHOICES_DRAFT.md"
if initial_draft.is_file() and not draft.exists():
    initial_draft.rename(draft)
text = draft.read_text(encoding="utf-8")
old = "Статус: **ПРЕДЛОЖЕНИЕ, НЕ РЕГИСТРАЦИЯ И НЕ ДОПУСК**."
if text.count(old) != 1:
    raise RuntimeError("Unexpected variant decision document")
text = text.replace(old, "Статус: **ВАРИАНТЫ УТВЕРЖДЕНЫ ВЛАДЕЛЬЦЕМ. Численные настройки и научный допуск не утверждены**.")
text = text.replace("**Вопрос владельцу:** принять эти три варианта или указать конкретные изменения?\nПринятие вариантов не разрешает запуск неподготовленного научного пакета.",
    "**Решение владельца:** «Принять три предложенных варианта».\nПринятие вариантов не разрешает запуск неподготовленного научного пакета.\n"
    + "Запись решения: `" + path.relative_to(ROOT).as_posix() + "`.\nИмя первоначального DRAFT-файла сохранено для действующих ссылок.")
draft.write_text(text, encoding="utf-8")

entry = """

## 28.12.2026 · утверждены три оставшихся варианта R01

Владелец ответил «Принять три предложенных варианта» на конкретное предложение:
Two-Tower — две MLP над ID, нормированные векторы, cosine и BPR;
SGL — авторский SGL-ED; IRGAN — pointwise-рекомендация объектов, отдельные MF G/D,
чередование обучения и итоговое ранжирование генератором.
Повторное согласование этих вариантов не требуется. Их реализация разрешена.
Численные настройки, полный протокол и научный допуск этим ответом не утверждены.
Состав 122/538/68/1214 сохраняется. Новый отдельный пилот не требуется.
Решение: R01_METHOD_CHOICES_DRAFT.md. Запись: `{receipt}`.
""".format(receipt=path.relative_to(ROOT).as_posix())
for name in ("CURRENT_STATE.md", "PROJECT_CONTEXT.md", "README_PROJECT_HISTORY.md", "TODO.md"):
    with (ROOT / "project" / name).open("a", encoding="utf-8") as target:
        target.write(entry)
print("APPROVAL_RECEIPT:", path.relative_to(ROOT).as_posix())
print("APPROVED: three R01 implementation variants only")
print("UNCHANGED: numerical registration, 122-method gate, method qualification")
