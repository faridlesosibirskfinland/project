"""Read-only current-document consistency receipt; no models or broad tests."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "project/R01_EXECUTION_UPDATE.md", "project/R01_METHOD_CHOICES_DRAFT.md",
        "project/RUN_FULL_STUDY_RU.md", "project/FULL_STUDY_DELIVERY_STATUS.md",
        "project/TODO.md", "project/CURRENT_STATE.md", "project/PROJECT_CONTEXT.md"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assignment(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == name for n in node.targets):
            return node.value
    raise RuntimeError("MISSING_ASSIGNMENT: " + name)


print("PURPOSE: final current documentation/source/pin consistency review; no method testing")
methods = json.loads((ROOT / "MAG_REAL/science/methods.json").read_text())
assert len(methods) == 122 and all(item["admission"] == "PENDING" for item in methods)
scope = json.loads((ROOT / "checked/scope.json").read_text())
assert scope["counts"]["methods"] == 122 and scope["counts"]["cells"] == 538 and scope["counts"]["pairs"] == 68
assert scope["execution_allowed"] is False
assert ast.literal_eval(assignment(ROOT / "MAG_REAL/scripts/full_study_approval.py", "REVIEWED_RELEASE_SHA256")) is None
groups = assignment(ROOT / "MAG_REAL/scripts/r01_adapters.py", "_GROUPS")
native = set()
for group in groups.elts:
    native.update(ast.literal_eval(group.elts[1].args[0]))
core = set(ast.literal_eval(assignment(ROOT / "MAG_REAL/scripts/r01_block.py", "CORE_METHODS").args[0]))
libraries = set(ast.literal_eval(assignment(ROOT / "MAG_REAL/scripts/r01_block.py", "LIBRARY_METHODS").args[0]))
all_methods = core | libraries | native
assert len(all_methods) == 26 and len(libraries) == 4
assert len(native - {"Random", "SLIM"}) == 13
assert all_methods == {m["method"] for m in methods if "R01" in m["tasks"].split()}
approval_path = ROOT / "logs/r01_variants_owner_approval_20261228T075508Z_239d94f2.json"
approval = json.loads(approval_path.read_text())
assert set(approval["variants"]) == {"Two-Tower", "SGL", "IRGAN"}
assert approval["numerical_settings_approved"] is False and approval["scientific_admission_granted"] is False

helper = ROOT / "scripts/student_update_research.py"
pins = ast.literal_eval(assignment(helper, "PINS"))
assert len(pins) == 22
changed = [path for path, digest in pins.items() if sha(ROOT / path) != digest]
assert not changed, changed
standalone = ROOT.parent / "delivery_R01_COMPONENTS_20261228/STUDENT_UPDATE_RESEARCH.py"
assert helper.read_bytes() == standalone.read_bytes()
assert sha(helper) == "f8eae63ec10ae779b7b36d10db773aba8f8ef2f79bc5e3ca8ecd1973c9608281"
assert "NEXT_ACTION: open Research and follow its Next action" in helper.read_text()
current = (ROOT / "project/CURRENT_STATE.md").read_text().split("## Историческая начальная запись", 1)[0]
assert "Порог совместного допуска" in current and "фактический научный допуск — 0/122" in current
todo = (ROOT / "project/TODO.md").read_text()
assert "Журналы boot/site подтверждают запуск локального сервера Windows." in todo
assert "Отрисовка страницы, актуальное состояние данных и приёмка новых R01-компонентов" in todo
print("PASS: 26 routes, 13 new implementations, four conditional library routes; 122 PENDING unchanged")
print("PASS: accepted variants receipt grants no numerical study settings or scientific admission")
print("PASS: 22 helper pins match current files; standalone byte-identical; current Next action")
print("PASS: both documentation findings corrected; historical sections distinguished")

record = dict(
    status="PASS_CURRENT_DOCUMENTATION", reviewer="ease_latency_review",
    documents_sha256={path:sha(ROOT/path) for path in DOCS},
    source_basis_sha256={path:sha(ROOT/path) for path in [
        "MAG_REAL/scripts/r01_adapters.py", "MAG_REAL/scripts/r01_block.py",
        "MAG_REAL/scripts/full_study_approval.py", "MAG_REAL/science/methods.json",
        "MAG_REAL/science/stage.json", "checked/scope.json", "scripts/student_update_research.py",
        "logs/r01_variants_owner_approval_20261228T075508Z_239d94f2.json",
        "logs/r01_delivery_preparation_20261228T081224Z_7722779d.json",
        "logs/r01_two_tower_component_20261228T080711Z_3af0ea9f.json",
        "logs/r01_sgl_independent_review_20261228T080518Z_771c90e1.json",
        "logs/r01_irgan_independent_review_20261228T080757Z_d1bd64b0.json"]},
    findings=[
        dict(id="ADMISSION_THRESHOLD_WORDING", state="CLOSED", path="project/CURRENT_STATE.md",
             before="Scientific admission 122/122 wording could imply granted qualification",
             after="Threshold 122/122 explicitly distinguished from actual 0/122"),
        dict(id="OBSERVED_WINDOWS_SERVER_WORDING", state="CLOSED", path="project/TODO.md",
             before="Current section still called Windows site opening unconfirmed",
             after="Boot/site server startup acknowledged; page rendering/data/new-R01 acceptance remain unconfirmed"),
    ],
    remaining_blocking_document_findings=[],
    route_counts={"R01_routes":26,"new_implementations":13,"conditional_library_routes":4},
    conditional_library_methods=sorted(libraries),
    scientific_gate={"required_methods":122,"qualified_methods":0,"registry_status":"122 PENDING","reviewed_release_anchor":None},
    student_update={"pin_count":22,"all_pins_match":True,"standalone_byte_identical":True,
                    "sha256":sha(helper),"execution_performed":False},
    instructions_reviewed=["Ubuntu owner publishes unique release updater", "Windows student updates existing C:\\MAG", "runtime Python runs the standard-library update helper, not direct ML training", "env313 specified for component checks", "no new pilot or repeated approval of accepted variants", "no claim that pull opens scientific launch"],
    history="Historical append-only entries are superseded by explicit current sections; old pilot commands are not treated as current instructions",
    excluded=["CHECK_R01 native helper implementation and its pending separate peer review", "executing either owner or Windows helper", "publication or Git staging", "new model tests or full data runs", "native Windows acceptance"],
    reviewer_document_changes=False,
)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
stem = ROOT / "logs" / ("r01_delivery_docs_independent_review_" + stamp)
with stem.with_suffix(".json").open("x", encoding="utf-8") as file:
    json.dump(record, file, ensure_ascii=False, indent=2)
    file.write("\n")
with stem.with_suffix(".md").open("x", encoding="utf-8") as file:
    file.write("# Независимое ревью текущей документации R01\n\n")
    file.write("Статус: PASS_CURRENT_DOCUMENTATION. Прочитаны восемь документов, актуальные исходники реестра/допуска, квитанция решения владельца и окончательные компонентные ревью. Исторические append-only записи отделены от действующих указаний.\n\n")
    file.write("Два замечания закрыты автором: порог 122/122 явно отделён от фактических 0/122; уже наблюдавшийся запуск Windows-сервера отделён от ещё не подтверждённых отрисовки страницы, текущих данных и приёмки новых компонентов. Других существенных противоречий в проверенной текущей документации не обнаружено.\n\n")
    file.write("Числа 26 маршрутов, 13 новых реализаций и четыре условных RecBole-маршрута согласуются с исходниками. Все 122 метода остаются PENDING; научный anchor отсутствует. Принятие трёх вариантов не объявлено утверждением численных параметров. Команды Ubuntu/Windows разделены. Новый пилот и повторное согласование вариантов не требуются. Полный научный запуск после pull не обещан.\n\n")
    file.write("После сообщения pinsready сверены все 22 pin помощника и точная копия standalone. Помощник и модели не запускались. Реализация CHECK_R01.cmd и его натурная приёмка относятся к отдельному ревью.\n\n```json\n" + json.dumps(record, ensure_ascii=False, indent=2) + "\n```\n")
print("CREATED:", stem.with_suffix(".json").relative_to(ROOT))
print("CREATED:", stem.with_suffix(".md").relative_to(ROOT))
print("STATUS: PASS_CURRENT_DOCUMENTATION; original documents and Git unchanged by reviewer")
