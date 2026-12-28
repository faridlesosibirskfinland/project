#!/usr/bin/env python3
"""Prepare the self-contained Windows site updater; never run it or access a remote."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "scripts/student_update_pilot.py"
target = ROOT / "scripts/student_update_research.py"
delivery = ROOT.parent / "delivery_FULL_STUDY/STUDENT_UPDATE_RESEARCH.py"
text = source.read_text(encoding="utf-8")
tree = ast.parse(text)
node = next(n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "PINS" for t in n.targets))
pins = ast.literal_eval(node.value)
additional = [
    "MAG_REAL/scripts/full_study_executor.py", "MAG_REAL/scripts/full_study_release.py",
    "MAG_REAL/scripts/full_study_approval.py", "MAG_REAL/scripts/executor_core.py",
    "MAG_REAL/scripts/r01_native_adapters.py", "MAG_REAL/scripts/r01_block.py",
    "MAG_REAL/scripts/thesis.py", "MAG_REAL/scripts/webapp.py",
    "MAG_REAL/web/thesis.html", "MAG_REAL/web/thesis.js",
    "MAG_REAL/scripts/extension.json", "MAG_REAL/science/stage.json",
]
for name in additional:
    path = ROOT / name
    if not path.is_file() or path.is_symlink():
        raise RuntimeError("Missing reviewed source: " + name)
    pins[name] = hashlib.sha256(path.read_bytes()).hexdigest()
lines = text.splitlines(keepends=True)
replacement = "PINS = {\n" + "".join("    " + repr(k) + ": " + repr(v) + ",\n" for k, v in pins.items()) + "}\n"
text = "".join(lines[:node.lineno - 1]) + replacement + "".join(lines[node.end_lineno:])
text = text.replace("STUDENT_UPDATE_PILOT_EASE.py", "STUDENT_UPDATE_RESEARCH.py")
text = text.replace("Update the student's existing Windows clone, preserve its pilot, then open MAG.",
                    "Update the student's Windows clone and open the full-study site.")
old_purpose = "Install the reviewed EASE fix in the existing Windows clone and preserve 37 confirmed results"
if text.count(old_purpose) != 1 or text.count('native_ease_fix_acceptance="PENDING"') != 1:
    raise RuntimeError("Unexpected purpose or acceptance label")
text = text.replace(old_purpose, "Update the full-study site and preserve 37 confirmed results")
text = text.replace('native_ease_fix_acceptance="PENDING"',
                    'native_site_acceptance="PENDING", scientific_launch="NOT_REQUESTED"')
text = text.replace('receipt.update(status="PASS_UPDATE_READY", exit=0)',
                    'receipt.update(status="PASS_SITE_UPDATED", exit=0)')
old = 'emit("START_MAG_LAUNCH_REQUESTED: select 3 hours, 1 part, Continue in the existing plan")'
new = 'emit("START_MAG_LAUNCH_REQUESTED: open Research and read the full-study status; no pilot or training was started")'
if text.count(old) != 1:
    raise RuntimeError("Unexpected student launch instruction; do not generate a misleading helper")
text = text.replace(old, new)
compile(text, str(target), "exec")
# Only constants, user-facing descriptions and receipt labels may differ.
original = ast.parse(source.read_text(encoding="utf-8"))
generated = ast.parse(text)
def behavior(tree):
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    for group in functions:
        for n in ast.walk(group):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                n.value = n.value.replace("Update the full-study site and preserve existing results", "Update the exact Windows pilot clone and preserve completed results")
                n.value = n.value.replace("START_MAG_LAUNCH_REQUESTED: open Research and read the full-study status; no pilot or training was started", "START_MAG_LAUNCH_REQUESTED: select 3 hours, 1 part, Continue in the existing plan")
    return functions
# The update/verification path remains the previously reviewed implementation.
old_functions = {n.name: ast.dump(n, include_attributes=False) for n in behavior(original)}
new_functions = {n.name: ast.dump(n, include_attributes=False) for n in behavior(generated)}
for name in old_functions.keys() - {"main"}:
    if old_functions[name] != new_functions.get(name):
        raise RuntimeError("Unexpected updater behavior change: " + name)
if target.exists() or delivery.exists():
    raise RuntimeError("Research helper already exists; preserve the earlier artifact and review any regeneration")
target.write_text(text, encoding="utf-8", newline="\n")
delivery.parent.mkdir(parents=True, exist_ok=True)
with delivery.open("xb") as output:
    output.write(target.read_bytes())
print("CANONICAL:", target.relative_to(ROOT).as_posix())
print("DELIVERY:", delivery)
print("SHA256:", hashlib.sha256(target.read_bytes()).hexdigest())
print("INSTALLED_PINS:", len(pins))
print("PRESERVED_UPDATE_BEHAVIOR: PASS")
print("SCIENTIFIC_LAUNCH: NOT_REQUESTED; PILOT_LAUNCH: NOT_REQUESTED; NETWORK_WRITES: none")
