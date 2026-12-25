"""Reconstruct a disposable test DB from an exported report. Requires the MAG developer cache."""

import sys, os, zipfile, tempfile, json, shutil, collections
from pathlib import Path
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")
]
import queue_real as qr
import mag_data
from net_issue1 import Network

live = "--live" in sys.argv
real_connect = Network.connect


def check_connect(self, url, start, system):
    if live:
        return real_connect(self, url, start, system)
    import prepare52

    (name,) = [
        n
        for records in prepare52.SOURCES.values()
        for n, s in records.items()
        if s["url"] == url
    ]
    f = (Path(sys.argv[2]) / name).open("rb")
    f.status = 200
    return f


from queue_real import Real, js, digest, compatible_release
from boot import need, sha


class Idle:
    def snapshot(self):
        return {"running": False}


with zipfile.ZipFile(sys.argv[1]) as z:
    run = json.loads(z.read("run.json"))["run"]
    cells = json.loads(z.read("cells.json"))
    events = [json.loads(l) for l in z.read("events.jsonl").splitlines()]
rid = run["id"]
need(
    run["status"] == "PARTIAL"
    and len(cells) == 557
    and sum(c["status"] == "OK" for c in cells) == 505,
    "wrong report",
)
actual = json.loads(run["env"])
need(
    compatible_release(run, dict(actual, code=sha(qr.HERE / "extension.json"))),
    "Windows release signature",
)
print("WINDOWS_REPORT_SIGNATURE_OK", rid)
with tempfile.TemporaryDirectory() as work:
    home = Path(work)
    for n in (
        "checked/scope.json",
        "checked/tiers.json",
        "checked/inputs.json",
        "audit/npz_arrays.json",
        "scripts/manual_sources.json",
        "reports/inputs_needed.csv",
    ):
        (home / n).parent.mkdir(exist_ok=True)
        shutil.copyfile(root / n, home / n)
    cache = home / "data/mag_verified_cache"
    cache.mkdir(parents=True)
    for n in ("KS.gz", "RD.zip"):
        shutil.copyfile(root / "data/mag_verified_cache" / n, cache / n)
    q = Real(home, home, Idle(), {"test": "linux replay"})
    # Evaluate using the local engine, not a purported Windows run. The untouched Windows
    # environment and signature were checked separately above.
    old = dict(q.version, code=actual["code"])
    run.update(env=js(old), signature=digest(old))
    with q.db() as db:
        db.execute(
            "insert into series(id,created,status,signature,env,reason,settings,log) values(:id,:created,:status,:signature,:env,:reason,:settings,:log)",
            run,
        )
        for e in events:
            db.execute(
                "insert into events(run,stamp,what,detail) values(:run,:stamp,:what,:detail)",
                e,
            )
        for c in cells:
            keys = "run num profile task method tier status detail input checksum tries".split()
            raw = (
                js({k: v for k, v in c.items() if k not in keys + ["track"]})
                if c["status"] == "OK"
                else ""
            )
            db.execute(
                "insert into cells("
                + ",".join(keys)
                + ",result) values("
                + ",".join(["?"] * 12)
                + ")",
                [c[k] for k in keys] + [raw],
            )

    def saved():
        with q.db() as db:
            return {
                r["num"]: tuple(r)
                for r in db.execute("select * from cells where status='OK'")
            }

    before = saved()
    for code in qr.NAMES:
        (home / "data/manual" / code).mkdir(parents=True, exist_ok=True)
    # Avoid trailing whitespace when saving test output to a tracked log.
    emit = q.emit
    q.emit = lambda *args: emit(" ".join(map(str, args)).rstrip())
    called = []

    def measure(p, *args):
        called.append(p)
        need(
            p in ("KS", "RD", "IC", "CR", "AV", "MP", "Y3", "MI", "CI"),
            "UNEXPECTED_RECALCULATION",
        )
        return original(p, *args)

    original = qr.measure
    with (
        patch.object(Network, "connect", check_connect),
        patch.object(mag_data, "ROOT", home),
        patch.object(qr, "measure", measure),
    ):
        q.act(dict(id=rid, action="resume", online=True, doh=False, extra52=True))
        q.worker.join()
    after = saved()
    x = q.snapshot(rid, True)
    print(
        "FINAL",
        rid,
        x["run"]["status"],
        collections.Counter(c["status"] for c in x["cells"]),
        collections.Counter(called),
    )
    need(all(after.get(k) == v for k, v in before.items()), "successful cell changed")
    for row in x["cells"]:
        if row["status"] != "OK":
            print(row["profile"], row["method"], row["detail"])
    need(len(before) == 505 and len(after) == 557 and len(called) == 52, "incomplete")
    need(
        sum(e["what"] == "TRANSPORT_UPGRADE" for e in x["events"]) == 3,
        "missing migration",
    )
    import io

    with zipfile.ZipFile(io.BytesIO(q.export(rid))) as z:
        need(
            z.testzip() is None and len(z.read("missing.csv").splitlines()) == 1,
            "export",
        )
        need(len(json.loads(z.read("sources52.json"))) == 9, "export sources")
        need(len({c["method"] for c in x["cells"]}) == 122, "methods")
        for track, n in [("V2", 538), ("EXTRA", 19)]:
            need(
                sum(c["track"] == track and c["status"] == "OK" for c in x["cells"])
                == n,
                "track",
            )
        print("ZIP PASS V2=538 EXTRA=19 METHODS=122 MISSING=0")
    print("PASS 505 unchanged including tries, 52 new checks")
