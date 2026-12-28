"""Independent fixture-only probe of lazy backend input identity binding."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")]
from check_r01_registered_storage import RegisteredStorage, PAST, VALID, GO
from r01_event_store import EventRows, streaming_digest

case = RegisteredStorage()
case.setUp()
try:
    block = case.block()
    block.prepare("original", GO)
    original = block._delegate.past
    rows = list(PAST + VALID)
    when, user, item, positive = rows[0]
    rows[0] = (when, user, item, 1 - int(positive))
    other = EventRows.create(case.root / "different_input.sqlite", rows, stop=GO,
        max_events=10000, max_users=10000, max_items=10000, end=block._settings["final_cut"],
        identity={"fixture": "different input content"})
    assert streaming_digest(other) != streaming_digest(original)
    block._delegate.past = other
    block._guard()
    block._delegate._session("substitution")
    print("PURPOSE: independent input-object substitution review, temporary fixture only")
    print("FINDING: changed delegate.past passed wrapper guard and backend session with original design")
    print("REGISTERED_CACHE_OBJECT_RETAINED:", block._stores["final_training"] is original)
    print("ACTUAL_BACKEND_INPUT_DIFFERENT:", block._delegate.past is not original)
    print("SCIENTIFIC_EXECUTION: NOT_RUN")
finally:
    case.tearDown()
