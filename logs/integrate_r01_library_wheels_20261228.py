"""Merge independently verified Windows wheels into the versioned MAG runtime."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
added_path = ROOT / "logs/recbole_windows_route_20261228T092304Z_87427481_wheels_added.json"
audit_path = ROOT / "logs/recbole_windows_route_20261228T092304Z_87427481.json"
destination = ROOT / "MAG_REAL/scripts/wheels.json"
assert hashlib.sha256(added_path.read_bytes()).hexdigest() == "6ef5a6d47b15ced2d1f13d5fc350fb5978b23f09c53d1cf2ba94c75e793b080c"
assert hashlib.sha256(audit_path.read_bytes()).hexdigest() == "6d71460c3f393e6153aade338c77de0a0100fe1bb957c8a2a6123eb5a2daa5b5"
before = destination.read_bytes()
base = json.loads(before)
added = json.loads(added_path.read_bytes())
audit = json.loads(audit_path.read_bytes())
assert len(base) == 14 and len(added) == 22
assert len({item["name"].casefold() for item in base + added}) == 36
assert sum(item["size"] for item in added) == 41705605
assert audit["path_collisions"] == []
assert all(set(item) == {"name", "url", "size", "sha256"} for item in added)
profile = {
    "schema": 1,
    "purpose": "Explicit RecBole 1.2.1 runtime for four R01 routes",
    "models": ["NeuMF", "RecVAE", "DiffRec", "NGCF"],
    "target": "Windows amd64, existing embedded CPython 3.13",
    "unchanged_base_wheels_sha256": hashlib.sha256(before).hexdigest(),
    "base_wheels_preserved": 14,
    "added_wheels": 22,
    "added_download_bytes": 41705605,
    "added_uncompressed_bytes": 115256438,
    "full_recbole_declared_installation": False,
    "omitted_optional_requirements": audit["explicitly_omitted_recbole_requirements"],
    "disabled_or_unsupported_entrypoints": audit["disabled_or_unsupported_entrypoints"],
    "windows_artifact_audit": audit_path.relative_to(ROOT).as_posix(),
    "new_native_windows_acceptance": "PENDING",
    "scientific_qualification": "UNCHANGED",
}
profile_path = ROOT / "MAG_REAL/scripts/r01_library_runtime.json"
with profile_path.open("x", encoding="utf-8") as stream:
    json.dump(profile, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
destination.write_text(json.dumps(base + added, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
assert json.loads(destination.read_bytes())[:14] == base
print("PRESERVED_BASE_WHEELS:", len(base))
print("ADDED_WHEELS:", len(added))
print("ADDED_DOWNLOAD_BYTES:", sum(item["size"] for item in added))
print("WHEELS_SHA256:", hashlib.sha256(destination.read_bytes()).hexdigest())
print("RUNTIME_PROFILE:", profile_path.relative_to(ROOT).as_posix())
print("STATUS: MANIFEST_INTEGRATED; native Windows four-route acceptance pending")
