"""Refresh exact student entry pins for the reviewed library delivery."""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "scripts/student_update_research.py"
source = path.read_text(encoding="utf-8")
nodes = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
         and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
         and node.targets[0].id == "PINS"]
assert len(nodes) == 1
node = nodes[0]
pins = ast.literal_eval(node.value)
assert len(pins) == 22
new = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in pins}
lines = source.splitlines(keepends=True)
replacement = "PINS = {\n" + "".join("    " + repr(name) + ": " + repr(value) + ",\n"
    for name, value in new.items()) + "}\n"
changed = "".join(lines[:node.lineno - 1]) + replacement + "".join(lines[node.end_lineno:])
compile(changed, str(path), "exec")
path.write_text(changed, encoding="utf-8")
print("UPDATED_EXACT_PINS:", sum(pins[key] != new[key] for key in pins))
print("TOTAL_PINS:", len(new))
print("STUDENT_ENTRY_SHA256:", hashlib.sha256(path.read_bytes()).hexdigest())
print("STATUS: updated exact code/extension pins; result-preservation logic retained")
