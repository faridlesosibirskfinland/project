"""Synchronize the existing standalone helper after rebuilding MAG_REAL manifests."""

import hashlib
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
path = root / "scripts/student_update_research.py"
text = path.read_text(encoding="utf-8")
a, b = text.index("PINS = {"), text.index("COMPLETED = {")


def update(match):
    name = match[1]
    value = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return f"    '{name}': '{value}',"


pins, count = re.subn(r"^    '([^']+)': '[0-9a-f]{64}',$", update, text[a:b], flags=re.M)
if count != 22:
    raise RuntimeError("REVIEW_PIN_SCOPE")
path.write_bytes((text[:a] + pins + text[b:]).encode())
print("Updated", count, "helper pins")
