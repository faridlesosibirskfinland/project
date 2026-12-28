"""Inventory only: no tests, Git mutations, model runs, or dependency copies."""
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
stem = LOGS / ("ease_latency_final_handoff_" + stamp)
code = [
    "MAG_REAL/scripts/r01_neural_adapters.py", "scripts/check_r01_neural_adapters.py",
    "MAG_REAL/scripts/full_study_executor.py", "MAG_REAL/scripts/r01_registered_block.py",
    "scripts/check_r01_registered_storage.py", "MAG_REAL/scripts/r01_two_tower.py",
    "scripts/check_r01_two_tower.py",
]
patterns = {
    "neural_owned_and_primary_read_controls": ["f04_neural_*", "r01_neural_adapters_*", "r01_neural_real_input_*", "r01_neural_sources_and_remaining_contracts_*", "r01_neural_contract_*", "write_f04_neural_reviews_*"],
    "graph_independent_review": ["capture_r01_graph_sources_*", "r01_graph_primary_*", "r01_graph_source_followup_*", "r01_graph_review_delta_*", "r01_graph_independent_review_*"],
    "registered_storage_owned_controls": ["r01_registered_storage_*", "r01_registered_constructor_stop_*", "r01_registered_commit_source_guard_*", "r01_registered_review_fix_*", "r01_registered_existing_interfaces_*", "r01_registered_validation_binding_*", "r01_registered_result_*", "write_r01_registered_result_*"],
    "two_tower_owned_controls_and_receipts": ["r01_two_tower_2026*", "r01_two_tower_component_*", "r01_two_tower_contract_fields_*", "r01_two_tower_sgl_receipts_*", "write_two_tower_and_sgl_review_*"],
    "sgl_independent_review": ["review_sgl_exact_gradient_*", "sgl_exact_gradient_review_*", "r01_sgl_independent_review_*"],
    "irgan_independent_review": ["read_irgan_batch_primary_*", "review_irgan_input_boundary_*", "irgan_input_boundary_review_*", "irgan_batch_primary_*", "write_irgan_independent_review_*", "irgan_independent_review_final_*", "r01_irgan_independent_review_*"],
    "related_peer_evidence_not_owned_production": ["review_r01_neural_*", "r01_neural_independent_review_*", "r01_neural_delta_independent_review_*", "r01_neural_review_receipt_*", "r01_neural_delta_review_*", "review_registered_input_binding_*", "review_registered_validation_methods_*", "r01_registered_input_binding_review_*", "r01_registered_validation_method_review_*", "r01_registered_independent_review_*", "review_two_tower_boundary_*", "two_tower_boundary_review_*", "r01_two_tower_independent_review_*", "write_sgl_and_two_tower_reviews_*"],
    "handoff_writer_and_log": ["write_ease_latency_final_handoff_*", "ease_latency_final_handoff_20261228_*.log"],
}
files = sorted(p for p in LOGS.iterdir() if p.is_file() and p.suffix in {".py", ".md", ".json", ".log"})
groups = {name: [str(p.relative_to(ROOT)) for p in files if any(fnmatch.fnmatchcase(p.name, pattern) for pattern in group)]
          for name, group in patterns.items()}
all_paths = sorted(set(code).union(*(set(group) for group in groups.values())))
for path in all_paths:
    if not (ROOT / path).is_file():
        raise RuntimeError("MISSING_HANDOFF_ARTIFACT: " + path)
metadata = {
    "invalid_metadata_record": "logs/r01_two_tower_component_20261228T080518Z_5270a90e.json",
    "invalid_fields": ["parameters"],
    "reason": "It listed the method key instead of the 28 mandatory parameter names. Other source/test hashes in that receipt remain factual.",
    "replacement_record": "logs/r01_two_tower_component_20261228T080711Z_3af0ea9f.json",
    "superseded_record_status": "INVALID_PARAMETERS_METADATA_SUPERSEDED",
    "historical_file_preserved": True,
    "production_and_tests_changed_for_metadata_fix": False,
    "failed_writer_count_assertion_log_preserved": "logs/r01_two_tower_contract_fields_20261228_110700_dbZFyW.log",
}
record = dict(status="HANDOFF_INVENTORY_ONLY", author="ease_latency_review", code_and_permanent_tests=code,
    artifact_groups=groups, metadata_supersession=metadata,
    source_and_prior_artifact_sha256={path:hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in all_paths if not fnmatch.fnmatchcase(Path(path).name, "ease_latency_final_handoff_20261228_*.log")},
    excludes=["dependency target directories", "downloaded wheels", "primary source snapshot directories outside repository", "temporary fixtures"],
    controls={
        "neural":"9 original groups + addressed real-dtype guard; no study admission",
        "registered_storage":"13 focused groups across affected passes; prior failed logs retained",
        "two_tower":"6 author groups + independent epsilon Jacobian and unsampled/cold L2 probe",
        "sgl":"read author 9 groups + float32 and CSR controls; independent exact scalar gradient/chunk/aliasing probe",
        "irgan":"read author 9 groups; malformed CSR finding closed by narrow author control and independent before/after probe",
    })
outputs = [str(stem.with_suffix(ext).relative_to(ROOT)) for ext in (".json", ".md", ".txt")]
record["inventory_outputs"] = outputs
with stem.with_suffix(".json").open("x", encoding="utf-8") as file:
    json.dump(record, file, ensure_ascii=False, indent=2)
    file.write("\n")
with stem.with_suffix(".txt").open("x", encoding="utf-8") as file:
    file.write("\n".join(sorted(set(all_paths + outputs))) + "\n")
with stem.with_suffix(".md").open("x", encoding="utf-8") as file:
    file.write("# Итоговая передача артефактов ease_latency_review\n\n")
    file.write("Инвентарь не запускает проверки и не изменяет Git. Точные относительные пути находятся в соседнем TXT; SHA исходников и доказательств — в JSON. В список включены собственные результаты и отдельно обозначенные связанные peer evidence. Кеши зависимостей и внешние исходные snapshot-каталоги исключены.\n\n")
    file.write("## Исправление метаданных Two-Tower\n\n")
    file.write("Поле `parameters` в записи `080518Z_5270a90e` недействительно: оно содержало имя метода вместо имён 28 обязательных параметров. Эта запись сохранена как историческая и явно заменена записью `080711Z_3af0ea9f`. Код, тесты и их SHA при исправлении метаданных не изменялись. Отрицательный журнал ошибочной проверки количества полей также сохранён.\n\n")
    for name, paths in {"code_and_permanent_tests": code, **groups}.items():
        file.write("## " + name + "\n\n")
        file.write("\n".join("- `" + path + "`" for path in paths) + "\n\n")
print("PURPOSE: exact final artifacts inventory and explicit metadata supersession")
print("CODE_AND_TEST_FILES:", len(code))
print("PRIOR_AND_ACTIVE_ARTIFACTS:", len(all_paths))
for path in outputs:
    print("CREATED:", path)
print("STATUS: PASS_INVENTORY; no tests, models, Git or source changes")
