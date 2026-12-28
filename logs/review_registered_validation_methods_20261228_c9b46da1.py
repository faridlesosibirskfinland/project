"""Independent instance-method binding probe; no study execution."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")]
from check_r01_registered_storage import RegisteredStorage, GO

case = RegisteredStorage()
case.setUp()
try:
    block = case.block()
    block.prepare("original", GO)
    engine = block._delegate.validation
    for name in ("prepare", "validate_trial_set"):
        original = getattr(engine, name)
        setattr(engine, name, lambda *args: {"fixture": "substituted"})
        try:
            try:
                block._guard()
            except RuntimeError as error:
                print("REJECTED:", name, str(error))
            else:
                print("FINDING: unregistered runtime method accepted:", name)
        finally:
            delattr(engine, name)
    print("SOURCE_SHA256:", hashlib.sha256((ROOT / "MAG_REAL/scripts/r01_registered_block.py").read_bytes()).hexdigest())
    print("SCIENTIFIC_EXECUTION: NOT_RUN")
finally:
    case.tearDown()
