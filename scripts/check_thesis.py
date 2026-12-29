"""Isolated scheduler tests with protocol markers only. No scientific adapter."""

import sys, tempfile, threading, contextlib, io, zipfile, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / p) for p in ("MAG_REAL/scripts", "MAG_Handoff/app")]
from thesis import Study, read, digest, Rejected, check_release

scope = read(root / "checked/scope.json")


class Markers:
    approved = True
    signature = "test-only"

    def __init__(self, q):
        self.adapters = {r["method"]: None for r in q.rows}
        self.evidence = {tuple(i[1:]): 1 for i in q.plan if i[0] == "test"}
        self.plan_sha = digest(q.plan)
        self.enter = threading.Event()
        self.leave = threading.Event()

    def verify(self, key):
        return True

    def execute(self, rid, job, previous):
        self.enter.set()
        if not self.leave.wait(8):
            raise TimeoutError()
        return {"ordinal": len(previous)}

    def validate(self, job, r):
        return "ordinal" in r


def denied(fn):
    try:
        fn()
    except Rejected:
        return
    raise AssertionError("not denied")


with tempfile.TemporaryDirectory() as d:
    state = Path(d)
    q = Study(state, scope, {"engine": "fixture"})
    assert q.snapshot()["state"] == "BLOCKED"
    for op in ("start", "resume"):
        denied(lambda op=op: q.command(dict(action=op, id="")))
    assert len(q.plan) == 1214
    r = Markers(q)
    for a in q.rows[:-1]:
        a["admission"] = "QUALIFIED"
    assert not check_release(q.rows, q.plan, r)
    q.rows[-1]["admission"] = "QUALIFIED"
    assert not q.allowed()
    q.release = r
    rid = q.command(dict(action="start", id=""))["id"]
    assert r.enter.wait(5)
    try:
        Study(state, scope, q.env)
    except OSError:
        pass
    else:
        raise AssertionError("parallel writer accepted")
    assert q.snapshot()["state"] == "RUNNING"
    q.command(dict(action="pause", id=rid))
    r.leave.set()
    q.worker.join()
    assert q.snapshot()["state"] == "PAUSED" and q.snapshot()["done"] == 1
    new = Study(state, scope, q.env)
    new.rows = q.rows
    new.release = Markers(new)
    new.command(dict(action="resume", id=rid))
    assert new.release.enter.wait(5)
    new.command(dict(action="stop", id=rid))
    new.release.leave.set()
    new.worker.join()
    assert new.snapshot()["state"] == "STOPPED" and new.snapshot()["done"] == 2
    with new.db() as db:
        assert new.verify(db, rid) == [{"ordinal": 0}, {"ordinal": 1}]
        db.execute("UPDATE results SET checksum='damaged' WHERE pos=1")
    denied(lambda: new.command(dict(action="resume", id=rid)))
    with zipfile.ZipFile(io.BytesIO(new.export())) as z:
        assert "verification_error.json" in z.namelist() and "results.json" not in z.namelist()
    with new.db() as db:
        db.execute("UPDATE run SET state='DONE'")
    assert new.snapshot()["state"] == "BLOCKED"
    with new.db() as db:
        db.execute("UPDATE run SET state='STOPPED'")
    print(
        "PASS 1214 planned operations, gate 0 and 121, no release, pause, reopen, resume, stop, corruption rejected; test markers only"
    )

    with new.db() as db:
        db.execute("DELETE FROM results WHERE pos=1")
    denied(lambda: new.command(dict(action="resume", id=rid)))
    print("PASS deleted final step rejected")


class Cooperative(Markers):
    def execute_interruptible(self, rid, job, previous, stop):
        self.enter.set()
        if not self.leave.wait(5):
            raise TimeoutError()
        if stop():
            raise InterruptedError()
        return dict(ordinal=len(previous))


with tempfile.TemporaryDirectory() as d:
    q = Study(Path(d), scope, {"engine": "fixture"})
    q.rows = new.rows
    q.release = Cooperative(q)
    rid = q.command(dict(action="start", id=""))["id"]
    assert q.release.enter.wait(5)
    q.command(dict(action="stop", id=rid))
    q.release.leave.set()
    q.worker.join()
    assert q.snapshot()["state"] == "STOPPED" and q.snapshot()["done"] == 0
    with contextlib.redirect_stdout(io.StringIO()):
        q.command(dict(action="resume", id=rid))
        q.worker.join()
    assert q.snapshot()["state"] == "DONE"
    with q.db() as db:
        assert q.verify(db, rid) == [dict(ordinal=i) for i in range(1214)]
    print("PASS mid-step cancellation and 1214 committed markers, same id")
    with zipfile.ZipFile(io.BytesIO(q.export())) as z:
        assert len(json.loads(z.read("results.json"))) == 1214
        assert {"events.json","analysis.json","metrics.csv","configurations.json","report.json"} <= set(z.namelist())
    with q.db() as db:
        payload = '{"ordinal":-1}'
        db.execute("UPDATE results SET payload=?,checksum=? WHERE pos=0",
                   (payload,digest([rid,0,q.plan[0],payload])))
    assert q.snapshot()["state"] == "BLOCKED"
    print("PASS concurrent writer denied, tampered DONE and resealed result blocked, error ZIP retained")


def check_session_limit():
    from unittest.mock import patch
    from types import SimpleNamespace
    import thesis

    clock = SimpleNamespace(monotonic=lambda: 0.0)
    with tempfile.TemporaryDirectory() as d, patch.object(thesis, "time", clock):
        q = Study(Path(d), scope, {"engine": "fixture"})
        q.rows = new.rows
        q.release = Cooperative(q)
        rid = q.command(dict(action="start", id=""))["id"]
        assert q.release.enter.wait(5)
        clock.monotonic = lambda: 43200.0
        q.release.leave.set()
        q.worker.join()
        saved = q.snapshot()
        assert saved["state"] == "PAUSED" and saved["done"] == 0
        assert saved["pause_reason"] == "SESSION_LIMIT"
        q.release = Cooperative(q)
        for hours in [False,0,13,1.5,"1"]:
            denied(lambda hours=hours: q.command(dict(action="resume",id=rid,hours=hours)))
        q.command(dict(action="resume", id=rid, hours=2))
        assert q.snapshot()["session_seconds"]==7200
        assert q.release.enter.wait(5)
        q.command(dict(action="pause", id=rid))
        q.release.leave.set()
        q.worker.join()
        assert q.snapshot()["state"] == "PAUSED" and not q.snapshot()["pause_reason"]
        print("PASS 12h cooperative pause, no incomplete result, fresh window on resume")


check_session_limit()
