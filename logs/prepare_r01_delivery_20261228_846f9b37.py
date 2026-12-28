"""Refresh exact shipped hashes and create a fresh standalone student helper."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    if not path.is_file() or path.is_symlink():
        raise RuntimeError("Not an ordinary shipped file: " + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    destination = Path(sys.argv[1]).resolve()
    destination.mkdir(parents=False, exist_ok=False)
    helper = ROOT / "scripts/student_update_research.py"
    before = sha(helper)
    subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", "-u",
                    "scripts/build_manifest.py"], cwd=ROOT, check=True)
    source = helper.read_text(encoding="utf-8")
    assignments = [node for node in ast.parse(source).body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "PINS"]
    if len(assignments) != 1:
        raise RuntimeError("Unexpected helper PINS assignment")
    node = assignments[0]
    old = ast.literal_eval(node.value)
    if len(old) != 22:
        raise RuntimeError("Unexpected approved pin count")
    pins = {name: sha(ROOT / name) for name in old}
    lines = source.splitlines(keepends=True)
    replacement = "PINS = {\n" + "".join("    " + repr(k) + ": " + repr(v) + ",\n"
                                      for k, v in pins.items()) + "}\n"
    changed = "".join(lines[:node.lineno - 1]) + replacement + "".join(lines[node.end_lineno:])
    compile(changed, str(helper), "exec")
    helper.write_text(changed, encoding="utf-8")
    subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", "-u",
                    "scripts/build_manifest.py"], cwd=ROOT, check=True)
    shipped = destination / "STUDENT_UPDATE_RESEARCH.py"
    with shipped.open("xb") as stream:
        stream.write(helper.read_bytes())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    receipt = ROOT / "logs" / ("r01_delivery_preparation_" + stamp + ".json")
    receipt.write_text(json.dumps({
        "purpose": "Exact R01 engineering delivery preparation; no GitHub publication",
        "delivery_directory": str(destination), "student_helper_sha256": sha(shipped),
        "student_helper_previous_sha256": before,
        "pin_count": len(pins), "changed_pins": [name for name in pins if pins[name] != old[name]],
        "extension_sha256": sha(ROOT / "MAG_REAL/scripts/extension.json"),
        "manifest_sha256": sha(ROOT / "SHA256SUMS"),
        "scientific_launch": "NOT_PERFORMED", "windows_acceptance": "PENDING",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DELIVERY_DIRECTORY:", destination)
    print("STUDENT_HELPER_SHA256:", sha(shipped))
    print("PIN_COUNT:", len(pins), "CHANGED:", len([x for x in pins if old[x] != pins[x]]))
    print("RECEIPT:", receipt.relative_to(ROOT).as_posix())
    print("STATUS: PREPARED_LOCAL; PUBLICATION_ACTIONS: none")


if __name__ == "__main__":
    main()
