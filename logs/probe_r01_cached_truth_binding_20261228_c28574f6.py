"""Synthetic counterexample for replacing an already admitted cached truth view."""
from pathlib import Path
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / name) for name in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")]
from r01_event_store import create, streaming_digest
from r01_block import R01Block
from check_r01_block import PAST, VALID, TRUTH, GO, arguments, validate, digest

with tempfile.TemporaryDirectory(prefix="truth_binding_probe_", dir=root / "logs") as folder:
    work = Path(folder)

    def rows(name, records, start, end):
        return create(work / (name + ".sqlite"), records, stop=GO,
                      max_events=100, max_users=20, max_items=20,
                      start=start, end=end, identity={"fixture": name})

    training = rows("training", PAST + VALID, None, 5)
    truth = rows("original_truth", TRUTH, 5, 7)
    alternative = [(TRUTH[0][0], TRUTH[0][1], TRUTH[0][2], 0), *TRUTH[1:]]
    changed = rows("changed_truth", alternative, 5, 7)
    holder = {}
    kwargs = arguments(work / "block", holder, lambda rid: truth)
    kwargs.update(validation_events=training, final_training=training)
    block = R01Block(**kwargs)
    validate(block, holder)
    lock, run = holder["lock"], "control"
    freeze = digest(lock)
    first, second = lock["choices"][:2]
    initial = block.evaluate(run, first["key"], first["config"], freeze, GO)
    block._truth_memory[(run, freeze)] = changed
    result = block.evaluate(run, second["key"], second["config"], freeze, GO)
    assert streaming_digest(changed) != block.expected_truth_sha
    assert result["truth_sha"] == block.expected_truth_sha
    assert initial["repeats"][0]["metrics"]["eligible"] == 5
    assert result["repeats"][0]["metrics"]["eligible"] == 4
    print("COUNTEREXAMPLE_CONFIRMED: valid cached truth replacement accepted")
    print("INITIAL_ELIGIBLE:", initial["repeats"][0]["metrics"]["eligible"])
    print("REPLACED_ELIGIBLE:", result["repeats"][0]["metrics"]["eligible"])
    print("REPORTED_SHA_STILL_ORIGINAL:", result["truth_sha"] == block.expected_truth_sha)
