"""Small engineering fixtures only. No scientific source or pilot execution."""

import io, json, tempfile, zipfile, threading, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from register_a3 import protocol, EDITIONS, LENGTHS
from register_selected import ROOT, read, sha, compile_plan, selected_plan, EVIDENCE_KINDS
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
    norm = x / np.linalg.norm(x, axis=1, keepdims=True)
    cosine = norm @ norm.T
    np.fill_diagonal(cosine, 0)
    np.testing.assert_allclose(actual("UserKNN", k=3), cosine @ x)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    np.testing.assert_allclose(actual("PureSVD", rank=2), x @ vt[:2].T @ vt[:2], atol=1e-10)
    print("PASS UserKNN cosine and PureSVD projection vs dense reference")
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


def run(root, edition):
    scope = read(ROOT / "checked/scope.json")
    target = compile_plan(scope)
    p = protocol(edition)
    profile = p["block"][1]
    expected = LENGTHS[edition]
    import movies_metrics, retail_metrics

    metrics = retail_metrics if profile == "OR" else movies_metrics
    path = root / "data/mag_verified_cache" / (profile + ".zip")
    path.parent.mkdir(parents=True)
    import hashlib

    w = p["windows"]
    a, b, end = w["validation_cut"], w["final_cut"], w["final_end"]
    # Honest mini workbook, two sheets, alphanumeric codes, repeat invoices and exclusions.
    titles = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"]
    codes = ["001A", "01A", "1A"] + [str(i) for i in range(4, 17)]
    words = titles + codes
    train = [(u, u, a - 10) for u in range(1, 16)] + [(1, 1, a - 9), (1, 2, a - 8)]
    valid = [(u, u + 3, a) for u in range(1, 6)] + [(1, 4, a), (1, 2, a), (16, 1, a), (3, 16, a)]
    final = [(u, u + 6, b) for u in range(1, 6)] + [(1, 7, end - 1), (1, 4, b), (17, 1, b)]

    def sheet(rows):
        lines = []
        for i, values in enumerate(
            [range(6)]
            + [
                [10000 + j, 5 + item, 1, stamp / 86400 + 25569, 1, u]
                for j, (u, item, stamp) in enumerate(rows)
            ],
            1,
        ):
            cells = ""
            for col, value in zip("ABDEFG", values):
                attr = ' t="s"' if i == 1 or col == "B" else ""
                cells += f'<c r="{col}{i}"{attr}><v>{value}</v></c>'
            lines.append(f'<row r="{i}">{cells}</row>')
        return (
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            + "".join(lines)
            + "</sheetData></worksheet>"
        )

    if profile != "OR":
        train = [(u, u, a - 10) for u in range(1, 16)] + [(1, 2, a - 8)]
        valid = [(u, u + 3, a) for u in range(1, 6)] + [(16, 1, a), (3, 16, a)]
        final = [(u, u + 6, b) for u in range(1, 6)] + [(17, 1, end - 1)]
        sep = "," if profile == "ML20" else "::"
        content = "userId,movieId,rating,timestamp\n" if profile == "ML20" else ""
        for u, i, t in train + valid + final:
            content += sep.join(map(str, (u, i, 4, t))) + "\n"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("ml-20m/ratings.csv" if profile == "ML20" else "ml-1m/ratings.dat", content)
    else:
        book = io.BytesIO()
        with zipfile.ZipFile(book, "w") as archive:
            archive.writestr("xl/workbook.xml", "<workbook><sheets><sheet/><sheet/></sheets></workbook>")
            archive.writestr(
                "xl/sharedStrings.xml", "<sst>" + "".join(f"<si><t>{v}</t></si>" for v in words) + "</sst>"
            )
            archive.writestr("xl/worksheets/sheet1.xml", sheet(train))
            archive.writestr("xl/worksheets/sheet2.xml", sheet(valid + final))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("online_retail_II.xlsx", book.getvalue())
        p["xlsx_sha256"] = hashlib.sha256(book.getvalue()).hexdigest()
    p["source"] = dict(sha256=sha(path), rows=len(train + valid + final), end=end)
    p["coverage"] = {
        k: dict(
            train_users=15 if k == "validation" else 16,
            catalog=15 if k == "validation" else 16,
            events=n,
            pairs=n - 1,
            eligible_users=5,
            eligible_targets=5,
            excluded=dict(no_history=1, outside=int(k == "validation"), seen=1),
        )
        for k, n in (("validation", len(valid)), ("test", len(final)))
    }
    if profile != "OR":
        for v in p["coverage"].values():
            v["excluded"].update(nonpositive=0, seen=0)
            v["pairs"] = v["events"]
    # Tiny test ranks only. Registered grid is never rewritten.
    for i, params in enumerate(p["methods"].get("PureSVD", {}).get("effective", {}).values()):
        params["rank"] = 3 + i
    p["pins"] = r01_sources.prepare(root, profile, p["source"], w, lambda: False)
    assert p["pins"]["counts"] == list(map(len, (train, valid, final)))

    history = metrics.read_rows(root, p["pins"]["final_training"], lambda: False)
    axis = metrics.view(history, a)
    if profile == "OR":
        assert {"001A", "01A", "1A"} <= set(axis["items"])
    assert len(axis["train"]) == 16 * 12
    print("PASS", profile, "fixture full history")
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
    f = root / "MAG_REAL/science" / (edition + ".json")
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(manifest))
    (root / "SHA256SUMS").write_bytes(b"fixture")
    state = root / "teststate"
    state.mkdir()
    py = Path(sys.executable)

    def install(base, result):
        result.update(commit="fixture", runtime_signature="fixture", manifest_sha256=sha(base / "SHA256SUMS"))

    with (
        patch.object(anchor, "EDITIONS", {edition: dict(path=f.relative_to(root).as_posix(), sha256=sha(f))}),
        patch.object(runtime, "_windows", return_value=True),
        patch.object(runtime, "_installation", side_effect=install),
        patch("check_q10_windows.git", return_value="fixture"),
        patch("check_q10_windows.installed_python", return_value=(py, "fixture")),
    ):

        def create():
            q = Study(state, scope, dict(fixture=True))
            q.selected = True
            q.edition = edition
            q.release = load_selected(root, state, target, edition)
            q.plan = q.release.plan
            q.release_load = dict(status="FIXTURE")
            q.native = dict(ready=False, status="PENDING")
            reject(lambda: q.command(dict(action="start", id="")))
            q.env.update(code=sha(f), runtime="fixture")
            with patch.object(runtime, "_source", side_effect=RuntimeError("OR_WORKBOOK")):
                q.native = startup(root, state, q.release, q.env)
            assert not q.allowed() and q.native["status"] == "OR_WORKBOOK"
            with zipfile.ZipFile(io.BytesIO(q.export())) as z:
                assert len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None
                assert "OR_WORKBOOK" in json.loads(z.read("state.json"))["admission"]["next_action"]["text"]
            failed = q.native
            q.native = startup(root, state, q.release, q.env)
            assert q.native["ready"] and q.native["run_id"] != failed["run_id"]
            assert q.native["isolation"]["mode"].startswith("landlock-")
            other = load_selected(root, state, target, edition)
            other.native = q.native
            assert not other.approved
            q.native["commit"] = "changed"
            assert not q.allowed()
            q.native["commit"] = "fixture"
            assert q.allowed()
            print(
                "PASS fixture only, injected source rejection, ZIP on BLOCKED, new preflight, foreign receipt denied"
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
        reject(lambda: q.release.execute_interruptible("bad", ["test", "R01", "OR"], [], lambda: False))
        reject(
            lambda: q.release.execute_interruptible(
                "bad", ["validation", "R01", "OR", "SLIM"], [], lambda: False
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
        read_rows = metrics.read_rows

        def guarded_read(root, pin, stop):
            if pin == p["pins"]["truth"]:
                assert q.snapshot()["done"] == expected - 2
                assert (state / "private" / rid / "predictions.json").is_file()
                assert q._freeze_path(rid).is_file()
            return read_rows(root, pin, stop)

        with patch.object(metrics, "read_rows", side_effect=guarded_read):
            q.command(dict(action="resume", id=rid))
            q.worker.join()
        q.worker.join()
        s = q.snapshot()
        assert s["state"] == "DONE" and s["done"] == expected, s
        with zipfile.ZipFile(io.BytesIO(q.export())) as z:
            report = json.loads(z.read("report.json"))
            assert len(report["comparisons"]) == len(p["analysis"]["contrasts"]) and len(
                report["repeats"]
            ) == sum(len(v["final_seeds"]) for v in p["methods"].values())
            assert len(z.read("metrics.csv").splitlines()) == 2 * (expected - 4) + 1
            assert all(not n.startswith("private") for n in z.namelist())
            assert sum(r[2] == "COMMITTED" for r in json.loads(z.read("events.json"))) == expected
        q.release._private(rid, q.plan[1]).write_bytes(b"changed")
        assert q.snapshot()["state"] == "BLOCKED"
        spec.write_bytes(b"changed")
        reject(lambda: load_selected(root, state, target, edition), (ReleaseBlocked,))
        q.close()
        print("PASS", edition, expected, "fixture operations, pause/reopen, validation and final ZIP")
        print(
            "PASS missing native receipt rejected, resource, Linux read/write probes, method, early test, tamper and recovery guards"
        )


def large_solver():
    from scipy.sparse import csr_matrix
    import a3_ranking

    rng = np.random.default_rng(411)
    x = csr_matrix((rng.random((61, 47)) < 0.25).astype(float))
    seen = x.maximum(csr_matrix((rng.random(x.shape) < 0.07).astype(float))).tocsr()
    budget = 64 * (x.nnz + sum(x.shape) + 2) + 128 * 47 * 7
    for reg in (100.0, 500.0):
        ref = ranking_core.fit("EASE", x, reg=reg)
        actual = a3_ranking.ease(x, seen, reg, budget)
        assert actual == [ranking_core.top(ref(i), seen[i].indices, 10).tolist() for i in range(61)]
    for k in (3, 50):
        ref = ranking_core.fit("ItemKNN", x, k=k)
        score = a3_ranking.item_knn(x, k)
        for i in range(61):
            np.testing.assert_allclose(score(i), ref(i), atol=1e-13)
            assert (
                a3_ranking.top(score(i), seen[i].indices)
                == ranking_core.top(ref(i), seen[i].indices, 10).tolist()
            )
    print("PASS multi-panel exact disk Top10 vs dense ridge, ItemKNN transpose, all-rating mask")


if __name__ == "__main__":
    large_solver()
    for edition in EDITIONS:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp).resolve(), edition)
    print("PASS A3 CHAINS Linux fixtures only, Windows PENDING_NATIVE")
