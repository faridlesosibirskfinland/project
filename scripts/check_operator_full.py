"""Run the actual input preparation in an independent state directory."""

import sys, tempfile, json
from pathlib import Path

sys.path[:0] = [
    str(Path(x).resolve())
    for x in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")
]
from full_core import FullInputs
from thesis import compile_plan, read, need

with tempfile.TemporaryDirectory() as state:
    plan = compile_plan(read(Path("checked/scope.json")))
    inputs = FullInputs(Path.cwd(), Path(state), plan)
    inputs.command("start", "")
    inputs.thread.join()
    new = FullInputs(Path.cwd(), Path(state), plan)
    report = json.loads(new.export())
    need(
        report["id"] == inputs.snapshot()["id"] and len(report["cells"]) == 35,
        "RESTART",
    )
    need(new.ready() == (new.snapshot()["ok"] == 35), "GATE")
    print(
        "RESUMED_STATE", new.snapshot()["state"], "KEYS", new.snapshot()["ok"], "OF", 35
    )
    if not new.ready():
        sys.exit(2)
