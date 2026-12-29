"""Small engineering fixtures only. No scientific source or pilot execution."""

import io, json, tempfile, zipfile, threading, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from register_selected import protocol, ROOT, read, sha, compile_plan, selected_plan, EVIDENCE_KINDS
from thesis import Study, Rejected
from full_study_release import load_selected, ReleaseBlocked
import full_study_approval as anchor
from release_runtime import resources, startup
import release_runtime as runtime
from release_metrics import targets, view, evaluate, check_ranks
import ranking_core
import r01_sources


def reject(fn, errors=(RuntimeError, Rejected)):
    try:
        fn()
    except errors:
        return
    raise AssertionError("MISSING_REJECTION")


def reference():
    x = np.array([[1.0, 0, 0, 1], [0, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 0]])

    def actual(m, **params):
        score = ranking_core.fit(m, x, **params)
        return np.stack([score(i) for i in range(len(x))])

    np.testing.assert_equal(actual("MostPopular"), np.tile(x.sum(0), (4, 1)))
    z = x / np.linalg.norm(x, axis=0)
    w = z.T @ z
    np.fill_diagonal(w, 0)
    np.testing.assert_allclose(actual("ItemKNN", k=3), x @ w)
    assert not np.allclose(actual("ItemKNN", k=1), x @ w)
    ridge = np.zeros_like(x)
    for i in range(4):
        a = np.delete(x, i, axis=1)
        ridge[:, i] = a @ np.linalg.solve(a.T @ a + 100 * np.eye(3), a.T @ x[:, i])
    np.testing.assert_allclose(actual("EASE", reg=100), ridge)
    reject(lambda: actual("EASE", max_bytes=1))
    f = np.random.default_rng(17).normal(0, 0.1, (4, 3))

    def solve(rows, f):
        return np.stack(
            [np.linalg.solve(f.T @ np.diag(1 + 40 * r) @ f + 0.1 * np.eye(3), f.T @ (41 * r)) for r in rows]
        )

    for _ in range(3):
        u = solve(x, f)
        f = solve(x.T, u)
    np.testing.assert_allclose(actual("iALS", rank=3, steps=3, alpha=40), u @ f.T)
    v = view(np.array([[1, 1, 1, 1], [1, 1, 2, 0], [1, 2, 3, 1], [1, 2, 4, 0], [2, 1, 3, 1]], dtype="<i4"), 2)
    labels, coverage = targets(
        v, np.array([[2, 1, 3, 1], [2, 1, 2, 1], [2, 3, 1, 1], [2, 2, 7, 1]]), 3, dict(eligible=1, pairs=1)
    )
    assert coverage["excluded"] == dict(seen=1, no_positive_history=1, outside_catalog=1, nonpositive=0)
    ranks = [[3, 2], [0, 1]]
    assert evaluate(v, ranks, labels)[0] == {"nDCG@10": 1 / np.log2(3), "Recall@10": 1}
    reject(lambda: check_ranks(v, [[2, 1], [0, 1]]))
    assert ranking_core.top(np.ones(6), [1, 2], 3).tolist() == [0, 3, 4]
    print(
        "PASS independent MostPopular, cosine, ridge and weighted ALS, coverage, exclusions, ties, recall and discount"
    )


def run(root):
    scope = read(ROOT / "checked/scope.json")
    target = compile_plan(scope)
    p = protocol()
    path = root / "data/mag_verified_cache/ML1.zip"
    path.parent.mkdir(parents=True)
    rows = [(u, u, 5, 1) for u in range(1, 16)] + [(u, u + 1, 2, 1) for u in range(1, 6)]
    for cut in ("validation_cut", "final_cut"):
        rows.extend(
            [(u, u + (3 if cut == "validation_cut" else 6), 5, p["windows"][cut]) for u in range(1, 6)]
        )
    rows.append((1, 10, 2, p["windows"]["final_end"] - 1))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ml-1m/README", "USAGE LICENSE (synthetic)")
        archive.writestr("ml-1m/ratings.dat", "".join("::".join(map(str, row)) + "\n" for row in rows))
    p["source"] = dict(
        sha256=sha(path),
        rows=len(rows),
        end=p["windows"]["final_end"],
        validation=dict(eligible=5, pairs=5),
        test=dict(eligible=5, pairs=5),
    )
    p["pins"] = r01_sources.prepare(root, "ML1", p["source"], p["windows"], lambda: False)
    spec = root / "protocol"
    spec.write_text(json.dumps(p))
    manifest = dict(
        protocol=dict(path="protocol", sha256=sha(spec)),
        release_id=p["release_id"],
        cells=[[*p["block"], m] for m in p["methods"]],
        queue=selected_plan(p),
        checks=sorted(EVIDENCE_KINDS),
        code=[],
        evidence=[],
    )
    f = root / anchor.SELECTED_PATH
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(manifest))
    (root / "SHA256SUMS").write_bytes(b"fixture")
    state = root / "teststate"
    state.mkdir()
    py = Path(sys.executable)

    def install(base, result):
        result.update(commit="fixture", runtime_signature="fixture", manifest_sha256=sha(base / "SHA256SUMS"))

    with (
        patch.object(anchor, "SELECTED_SHA256", sha(f)),
        patch.object(runtime, "_windows", return_value=True),
        patch.object(runtime, "_installation", side_effect=install),
        patch("check_q10_windows.git", return_value="fixture"),
        patch("check_q10_windows.installed_python", return_value=(py, "fixture")),
    ):

        def create():
            q = Study(state, scope, dict(fixture=True))
            q.selected = True
            q.release = load_selected(root, state, target)
            q.plan = q.release.plan
            q.release_load = dict(status="FIXTURE")
            q.native = dict(ready=False, status="PENDING")
            reject(lambda: q.command(dict(action="start", id="")))
            q.env.update(code=sha(f), runtime="fixture")
            failure = OSError("hidden-path")
            failure.winerror = 203
            failure.operation = "CreateProcessW"
            with patch.object(runtime, "run_worker", side_effect=failure):
                q.native = startup(root, state, q.release, q.env)
            assert not q.allowed() and q.native["winerror"] == 203
            reject(lambda: q.command(dict(action="start", id="")))
            with zipfile.ZipFile(io.BytesIO(q.export())) as z:
                status = json.loads(z.read("state.json"))
                assert len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None
                assert status["state"] == "BLOCKED" and status["done"] in (0, 2)
                assert "hidden-path" not in z.read("native_diagnostics.json").decode()
                assert "CreateProcessW" in status["admission"]["next_action"]["text"]
            with patch.object(q, "_export", side_effect=OSError("private-path")):
                with zipfile.ZipFile(io.BytesIO(q.export())) as z:
                    assert json.loads(z.read("export_error.json"))["phase"] == "export"
            failed = q.native
            q.native = startup(root, state, q.release, q.env)
            assert q.native["ready"] and q.native["run_id"] != failed["run_id"]
            assert q.native["isolation"]["mode"].startswith("landlock-")
            other = load_selected(root, state, target)
            other.native = q.native
            assert not other.approved
            q.native["commit"] = "changed"
            assert not q.allowed()
            q.native["commit"] = "fixture"
            assert q.allowed()
            print(
                "PASS fixture only, injected WinError 203, ZIP on BLOCKED, export failure fallback, new preflight, foreign receipt denied"
            )
            return q

        q = create()
        original_zip = path.read_bytes()
        path.write_bytes(b"changed")
        assert not q.allowed()
        path.write_bytes(original_zip)
        assert q.allowed()
        reject(lambda: q.command(dict(action="start", id="", method="SLIM")))
        reject(lambda: q.release._test("bad", [], lambda: False))
        reject(lambda: q.release.execute_interruptible("bad", ["test", "R01", "ML1"], [], lambda: False))
        reject(
            lambda: q.release.execute_interruptible(
                "bad", ["validation", "R01", "ML1", "SLIM"], [], lambda: False
            )
        )
        with patch("shutil.disk_usage", return_value=type("Disk", (), dict(free=0))):
            reject(lambda: resources(state))
        event = threading.Event()
        original = q.release.execute_interruptible

        def pause(rid, job, previous, stop):
            if len(previous) == 2:
                event.set()
                q.halt.wait(10)
                raise InterruptedError
            try:
                return original(rid, job, previous, stop)
            except Exception:
                import traceback

                traceback.print_exc()
                raise

        q.release.execute_interruptible = pause
        rid = q.command(dict(action="start", id=""))["id"]
        while q.busy() and not event.wait(0.1):
            pass
        assert event.is_set(), q.snapshot()
        q.command(dict(action="pause", id=rid))
        q.worker.join()
        assert q.snapshot()["done"] == 2
        q.close()
        q = create()
        with zipfile.ZipFile(io.BytesIO(q.export())) as z:
            assert b"validation/" in z.read("metrics.csv") and b"final/" not in z.read("metrics.csv")
        q.command(dict(action="resume", id=rid))
        q.worker.join()
        s = q.snapshot()
        assert s["state"] == "DONE" and s["done"] == 19, s
        with zipfile.ZipFile(io.BytesIO(q.export())) as z:
            report = json.loads(z.read("report.json"))
            assert len(report["comparisons"]) == 3 and len(report["repeats"]) == 8
            assert len(z.read("metrics.csv").splitlines()) == 31
            assert all(not n.startswith("private") for n in z.namelist())
            assert sum(r[2] == "COMMITTED" for r in json.loads(z.read("events.json"))) == 19
        q.release._private(rid, q.plan[1]).write_bytes(b"changed")
        assert q.snapshot()["state"] == "BLOCKED"
        spec.write_bytes(b"changed")
        reject(lambda: load_selected(root, state, target), (ReleaseBlocked,))
        q.close()
        print(
            "PASS 19 fixture operations, 15 restricted fits, pause/reopen, validation and final ZIP, 3 paired 100000-draw intervals"
        )
        print(
            "PASS missing native receipt rejected, resource, Linux read/write probes, method, early test, tamper and recovery guards"
        )


if __name__ == "__main__":
    reference()
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp).resolve())
    print("PASS SELECTED CONTROLS Linux fixtures only, Windows PENDING_NATIVE, no scientific run")
