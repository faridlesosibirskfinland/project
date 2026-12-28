"""Commit the reviewed R01 changes and their explicit evidence; no remote writes."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HEAD = "7252cfff356c5c611bc6890498326e62783224a0"
SOURCE_PATHS = """
CHECK_R01_LIBRARY.cmd
MAG_REAL/scripts/executor_core.py
MAG_REAL/scripts/extension.json
MAG_REAL/scripts/full_study_release.py
MAG_REAL/scripts/library_catalog.py
MAG_REAL/scripts/library_engine.py
MAG_REAL/scripts/r01_block.py
MAG_REAL/scripts/r01_library_contract.py
MAG_REAL/scripts/r01_library_runtime.json
MAG_REAL/scripts/r01_registered_block.py
MAG_REAL/scripts/wheels.json
SHA256SUMS
project/CURRENT_STATE.md
project/PROJECT_CONTEXT.md
project/R01_EXECUTION_UPDATE.md
project/R01_LIBRARY_DELIVERY.md
project/R01_WINDOWS_ACCEPTANCE.md
project/R01_WINDOWS_SQLITE_FIX.md
project/README_PROJECT_HISTORY.md
project/TODO.md
scripts/build_manifest.py
scripts/check_full_study_release.py
scripts/check_r01_library_contract.py
scripts/check_r01_library_integration.py
scripts/check_r01_windows.py
scripts/check_r01_windows_controls.py
scripts/name_owner_handoff.py
scripts/student_update_research.py
""".split()
EVIDENCE_NAMES = """
full_study_release_controls_20261228T092107Z_9f9d7675.log
full_study_release_controls_20261228T092113Z_3dcc7e8f.log
native_r01_e402f99_20261228
native_r01_e402f99_audit_20261228T091033Z_f759e08b.json
native_r01_e402f99_audit_20261228T091033Z_f759e08b.md
native_r01_e402f99_audit_20261228_121033_pIbme3.log
audit_native_r01_e402f99_20261228_50a6b0bd.py
r01_library_component_record_20261228_121950_PGPndh.log
r01_library_component_record_final_20261228_122210_mHnxnS.log
r01_library_component_result_20261228T091951Z_4d294e99.json
r01_library_component_result_20261228T092210Z_2068e271.json
r01_library_contract_control_20261228_121646_B2NYl3.log
r01_library_diffrec_schema_delta_20261228_122042_zLaygd.log
r01_library_dynamic_delta_20261228_121811_t7Fa5c.log
r01_library_final_independent_review_20261228T092529Z_bf76d577.json
r01_library_final_independent_review_20261228T092529Z_bf76d577.md
r01_library_final_independent_review_20261228_122529_wKtOVa.log
r01_library_integration_20261228_121907_ETqOET.log
r01_library_integration_complete_runtime_20261228_122004_nHg91c.log
r01_library_integration_runtime_20261228_121919_wilmmZ.log
r01_library_manifest_20261228_122856_2wliDD.log
r01_library_manifest_final_20261228_122919_BqArcW.log
r01_library_optional_import_boundary_20261228_122514_tNWKa1.log
r01_library_optional_import_boundary_fixed_20261228_122603_QQdYuk.log
r01_library_preflight_delta_20261228_122106_kO44he.log
r01_library_probe_dependencies_20261228_121229_rVPUTR.log
r01_library_release_pins_20261228_122106_jSw497.log
r01_library_release_pins_delta_20261228_122112_aqZkpH.log
r01_library_remote_base_20261228_123107_9GUlfu.log
r01_library_student_pins_20261228_122919_avZGqC.log
r01_library_wheels_integration_20261228_122647_JUQT5w.log
r01_library_windows_profile_20261228_122322_z1wjct.log
recbole121_contract_prereview_20261228T091408Z_07d5d9ed.json
recbole121_contract_prereview_20261228T091408Z_07d5d9ed.md
recbole121_contract_prereview_20261228_121406_zRzimA.log
recbole121_parameter_prereview_20261228T091615Z_0b80944c.json
recbole121_parameter_prereview_20261228_121614_IcgW2J.log
recbole121_primary_full_20261228T091107Z_e677b40b.json
recbole121_primary_full_20261228_121101_0UfO47.log
recbole_windows_metadata_20261228_121552_lDALDT.log
recbole_windows_route_20261228T092304Z_87427481.json
recbole_windows_route_20261228T092304Z_87427481.md
recbole_windows_route_20261228T092304Z_87427481_control_binding.json
recbole_windows_route_20261228T092304Z_87427481_wheels_added.json
recbole_windows_route_artifacts_20261228_121831_zwAeAR.log
recbole_windows_route_layoutfix_20261228_122111_VFN6T8.log
recbole_windows_route_report_20261228_122324_LmkyJ8.log
review_recbole121_sources_20261228_c9b46da1.py
review_recbole_windows_route_20261228_95ec2a0f.py
write_recbole_windows_route_note_20261228_79f124de.py
record_r01_library_components_20261228.py
check_r01_library_optional_imports_20261228.py
integrate_r01_library_wheels_20261228.py
refresh_r01_library_student_pins_20261228.py
package_r01_library_delivery_20261228.py
commit_r01_library_delivery_20261228.py
""".split()


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run from the repository root")
    if output("git", "rev-parse", "HEAD") != EXPECTED_HEAD:
        raise RuntimeError("The checkout no longer matches the reviewed base")
    if output("git", "diff", "--cached", "--name-only"):
        raise RuntimeError("Keep the existing index; it is not empty")
    changes = set(output("git", "diff", "--name-only").splitlines())
    changes.update(output("git", "ls-files", "--others", "--exclude-standard").splitlines())
    if changes != set(SOURCE_PATHS):
        raise RuntimeError("Unexpected checkout changes: " + repr(sorted(changes ^ set(SOURCE_PATHS))))
    evidence = ["logs/" + name for name in EVIDENCE_NAMES]
    for relative in SOURCE_PATHS + evidence:
        if not (ROOT / relative).exists():
            raise FileNotFoundError(relative)
    subprocess.run(["git", "add", "--", *SOURCE_PATHS], cwd=ROOT, check=True)
    subprocess.run(["git", "add", "-f", "--", *evidence], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "-m", "Complete R01 RecBole contracts and scoped Windows delivery"], cwd=ROOT, check=True)
    print("DELIVERY_TARGET:", output("git", "rev-parse", "HEAD"))
    print("SCIENTIFIC_LAUNCH: NOT_READY; full scope and qualification gate unchanged")
    print("REMOTE_WRITE: NONE")


if __name__ == "__main__":
    main()
