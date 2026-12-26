"""Offline recovery, corruption and no-truncation checks without scientific execution."""

from pathlib import Path
import tempfile, sys, hashlib, io, json, tarfile, zipfile

sys.path[:0] = [
    str(Path(n).resolve())
    for n in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")
]
from full_core import CHUNK, validate, full_rows, need, FullInputs
from thesis import compile_plan, read


class Response(io.BytesIO):
    def __init__(self, data, start):
        super().__init__(data[start:])
        self.status = 206 if start else 200
        self.headers = {
            "Content-Length": str(len(data) - start),
            "Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}",
        }


class Net:
    def __init__(self):
        self.offsets = []

    def connect(self, url, start, system):
        self.offsets.append(start)
        return Response(b, start)


def fail(fn, code):
    try:
        fn()
    except RuntimeError as e:
        if str(e) == code:
            return
        raise
    raise AssertionError(code)


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    b = b"x" * (CHUNK * 2 + 10)
    net = Net()
    m = dict(
        file="test.zip",
        url="https://invalid.invalid",
        size=len(b),
        sha=hashlib.sha256(b).hexdigest(),
    )
    stop = []

    def fetch():
        return validate(
            root,
            m,
            net,
            lambda: bool(stop),
            lambda mode, n: (
                stop.append(n) if mode == "DOWNLOAD" and len(net.offsets) == 1 else None
            ),
        )

    try:
        fetch()
    except InterruptedError:
        pass
    else:
        raise AssertionError
    stop.clear()
    p = fetch()
    need(p.read_bytes() == b and net.offsets == [0, CHUNK], "RANGE")
    need(fetch() == p and len(net.offsets) == 2, "REUSE")
    p.write_bytes(b"0" * len(b))
    fail(fetch, "BAD_SHA256")
    need(p.read_bytes() == b"0" * len(b), "OVERWRITE")
    print("PASS stopped incomplete file, resume offsets, cache, corruption")
    path = root / "mini.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "train",
            "id,click,hour,"
            + ",".join(["a"] * 21)
            + "\n"
            + ("1,0,1," + ",".join(["x"] * 21) + "\n") * 1300,
        )
    need(len(list(full_rows(path, "AV", lambda: False))) == 1300, "LIMIT")
    fail(lambda: list(full_rows(path, "MP", lambda: False)), "MISSING_MEMBER")
    for profile in ["KS", "CR"]:
        with tarfile.open(root / "file.gz", "w:gz") as f:
            for n in (
                ["train.txt"]
                if profile == "CR"
                else [
                    "log_standard_4_08_to_4_21_pure.csv",
                    "log_standard_4_22_to_5_08_pure.csv",
                    "log_random_4_22_to_5_08_pure.csv",
                ]
            ):
                payload = (
                    ("0" + "\tx" * 39 + "\n") * 1300
                    if profile == "CR"
                    else "user_id,video_id,is_click\n" + "1,1,1\n" * 11001
                ).encode()
                m = tarfile.TarInfo(n)
                m.size = len(payload)
                f.addfile(m, io.BytesIO(payload))
        total = sum(1 for _ in full_rows(root / "file.gz", profile, lambda: False))
        need(total == (1300 if profile == "CR" else 33003), "LIMIT")
    print("PASS crossing former AV/CR/KS limits, partial MP denied")
from unittest.mock import patch
import threading
from full_core import FullInputs
from store import Rejected

plan = compile_plan(read(Path("checked/scope.json")))
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    worker = FullInputs(root, root, plan)
    entered = threading.Event()
    calls = []

    def resolve(root, meta, net, stop, update):
        calls.append(meta["file"])
        if len(calls) == 2:
            entered.set()
            if not worker.stop.wait(10):
                raise TimeoutError()
            raise InterruptedError()
        if meta["file"] == "KS.gz":
            raise RuntimeError("MISSING_KS")
        (root / meta["file"]).touch()
        return root / meta["file"]

    with patch("full_core.validate", side_effect=resolve):
        worker.command("start", "")
        need(entered.wait(10), "NOT_STARTED")
        rid = worker.snapshot()["id"]
        worker.command("stop", rid)
        worker.close()
        need(worker.snapshot()["state"] == "STOPPED", "STOP")
        restored = FullInputs(root, root, plan)
        need(restored.snapshot()["id"] == rid, "RESTORE")
        restored.command("resume", rid)
        restored.thread.join(10)
        state = restored.snapshot()
        need(
            state["state"] == "PARTIAL"
            and state["ok"] == 32
            and state["files"]["KS"] == "MISSING_KS",
            "PROFILE",
        )
        need(len(json.loads(restored.export())["cells"]) == 35, "KEYS")
        fail(
            lambda: list(restored.rows(["X08", "KS", "DDPG"], lambda: False)),
            "NO_FULL_INPUT",
        )
    print(
        "PASS controlled 35 keys, restart same ID, no fallback on missing full archive"
    )
