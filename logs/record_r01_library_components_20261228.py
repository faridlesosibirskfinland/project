"""Record completed R01 library controls; this does not run or admit a study."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import uuid

parser = argparse.ArgumentParser()
parser.add_argument("--dependency-path", action="append", default=[])
args = parser.parse_args()
sys.path[:0] = [str(Path(p).resolve()) for p in args.dependency_path]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
from r01_library_contract import DEPENDENCIES, policy

logs = ["logs/r01_library_contract_control_20261228_121646_B2NYl3.log",
        "logs/r01_library_dynamic_delta_20261228_121811_t7Fa5c.log",
        "logs/r01_library_diffrec_schema_delta_20261228_122042_zLaygd.log"]
for path in logs:
    text = (ROOT / path).read_text(encoding="utf-8")
    if not text.rstrip().endswith("STATUS=PASS EXIT=0"):
        raise RuntimeError("Incomplete component evidence: " + path)
files = ["MAG_REAL/scripts/library_engine.py", "MAG_REAL/scripts/library_catalog.py",
         "MAG_REAL/scripts/r01_library_contract.py", "scripts/check_r01_library_contract.py"]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
receipt = ROOT / "logs" / ("r01_library_component_result_" + stamp + ".json")
body = dict(purpose="Four R01 library routes, component implementation and finite controls",
    created_utc=datetime.now(timezone.utc).isoformat(),
    status="PASS_COMPONENT_CONTROLS", platform=platform.system(), python=platform.python_version(),
    runtime={name: version(name) for name in DEPENDENCIES},
    sources={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
    models=["NeuMF", "RecVAE", "DiffRec", "NGCF"],
    distinct_control_groups=7, evidence_logs=logs,
    scope=["real tiny fits and parameter updates for four models",
           "full historical item ID catalog including zero-positive columns",
           "cold scores exactly equal corresponding native model outputs",
           "train files unchanged; no synthetic interaction records",
           "CLI overrides disabled; explicit scientific parameters and resolved Config binding",
           "source/config/trainer/data/sampler/loss pins before completed-cache reuse",
           "native NGCF normalized graph matched independent dense oracle",
           "epoch checkpoint replays parameters, optimizers and loader for all four models",
           "native stochastic DiffRec scoring replays skipped canonical rows without refit",
           "dynamic negative sampling checkpoint replay for NeuMF and NGCF",
           "empty popularity support rejected before rejection sampling loop",
           "three native-invalid DiffRec setting combinations rejected without substituting values",
           "NumPy compatibility aliases restored on successful close and constructor failure"],
    protocol=policy(),
    scientific_parameters="NOT_REGISTERED", scientific_run="NOT_PERFORMED",
    method_qualification="UNCHANGED", corrected_library_native_windows="PENDING",
    full_package_dependency_claim="NOT_GRANTED: route-only, Ray quick_start not used",
    limitations=["tiny fixtures; no full-data performance or RAM claim",
        "epoch boundary recovery; no mid-epoch optimizer checkpoint",
        "no OS-level final-label isolation",
        "no scientific admission or owner acceptance",
        "external pretraining and timestamp-weighted T-DiffRec are explicitly refused"])
with receipt.open("x", encoding="utf-8") as output:
    json.dump(body, output, ensure_ascii=False, indent=2)
    output.write("\n")
print("RECEIPT:", receipt.relative_to(ROOT).as_posix())
print("STATUS: PASS_COMPONENT_CONTROLS; corrected library Windows acceptance and scientific study remain pending")
