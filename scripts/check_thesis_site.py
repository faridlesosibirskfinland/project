"""Maintainer integration test, only in a dedicated checkout with a populated real cache."""

from pathlib import Path
import json, os, queue, subprocess, sys, threading, zipfile
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def start():
    global url, proc
    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            "-B",
            "-u",
            "scripts/start_mag.py",
            "--no-browser",
            "--watch-stdin",
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    q = queue.Queue()

    def listen(p):
        for line in p.stdout:
            if line.startswith("MAG_URL="):
                q.put(line.strip().split("=", 1)[1])
            elif (
                line.startswith(
                    (
                        "END=",
                        "ERROR",
                        "FAILED_CALL",
                        "Traceback",
                        "RuntimeError",
                        "TASK=",
                        "LIBS",
                        "EXTRA_",
                    )
                )
                or "Error:" in line
            ):
                print(line.strip(), flush=True)
        q.put(None)

    threading.Thread(target=listen, args=(proc,), daemon=True).start()
    url = q.get(timeout=70)
    require(url, "no URL")
    page.goto(url)
    page.locator("#real").wait_for(state="visible")
    page.wait_for_function(
        "document.getElementById('rPhase').textContent!=='Подключение'", timeout=15000
    )


def close(kill=False):
    if proc.poll() is None:
        if kill:
            proc.kill()
        else:
            proc.stdin.write("stop\n")
            proc.stdin.flush()
        rc = proc.wait(timeout=45)
        require(kill or rc == 0, "server exit " + str(rc))


def click(btn):
    page.locator("#r" + btn).click(timeout=15000)


proc = None
errors = []
with sync_playwright() as pw:
    options = (
        {"executable_path": os.environ["MAG_CHROME"]}
        if os.environ.get("MAG_CHROME")
        else {}
    )
    browser = pw.chromium.launch(headless=True, **options)
    page = browser.new_page(viewport={"width": 1420, "height": 1000})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("dialog", lambda dialog: dialog.accept())
    try:
        start()
        page.locator('[data-go="thesis"]').click()
        page.wait_for_function(
            "document.querySelectorAll('#vRows tr').length===122", timeout=12000
        )
        assert page.locator("#vStage").is_visible()
        assert page.locator("#vEngineRows tr").count()==43
        page.locator("#vOpenMethods").click()
        assert page.locator("#vEngineRows").is_visible()
        assert "внутри расчёта — 21" in page.locator("#vTrainSummary").inner_text()
        assert page.locator("#vEngineRows").inner_text().count("Только история")==3
        assert "Генерация кодов AB" in page.locator("#vEngineRows").inner_text()
        page.locator("#vOpenData").click()
        assert "35 сочетаний" in page.locator("#vFullPanel h2").inner_text()
        print("PASS 43 controls, 35 full input cells, navigation")
        page.locator("#vStage summary").first.click()
        assert page.locator("#vMatrix tr").count() == 538
        assert page.locator("#vMethods").inner_text() == "122 / 122"
        assert page.locator("#vCovered").inner_text() == "538 / 538"
        assert page.locator("#vMatrix").inner_text().count("Сверено в Windows")==2
        assert "2 из 2" in page.locator("#vKSEvidence").inner_text()
        page.locator("#vFullStart:enabled").wait_for(timeout=10000)
        if all((ROOT/"data/full"/n).is_file() for n in ("IC.zip","AV.zip","CR.tar.gz","MP.zip")):
            for op in ("Start", "Resume"):
                page.locator("#vFull"+op).click()
                page.locator("#vFullStop").click(timeout=15000)
                page.locator("#vFullResume:enabled").wait_for(timeout=20000)
                report=page.request.get(url+"api/thesis-full.json").json()
                assert report["state"]=="STOPPED" and len(report["cells"])==35
                if op=="Start":
                    full_id=report["id"]
                assert report["id"]==full_id
            print("PASS full data start, stop, resume same ID, stop, export 35")
            if (ROOT/"data/full/KS.gz").is_file():
                page.locator("#vFullResume").click()
                page.locator("#vFullStop:enabled").wait_for(timeout=15000)
                page.locator("#vFullSave:visible").wait_for(timeout=240000)
                with page.expect_download() as save:
                    page.locator("#vFullSave").click()
                payload=save.value.path().read_bytes()
                report=json.loads(payload)
                assert report["state"]=="DONE" and report["id"]==full_id,report["files"]
                assert all(c["inputs_ok"] for c in report["cells"]) and len(report["cells"])==35
                assert page.locator("#vStart").is_disabled()
                if len(sys.argv)>2:
                    with Path(sys.argv[2]).open("xb") as out:
                        out.write(payload)
                print("FULL DONE 35/35", report["files"]["KS"]["counts"])
        page.locator("#vInputStart").click()
        page.locator("#vInputStop").click(timeout=10000)
        page.locator('#vInputResume:enabled').wait_for(timeout=20000)
        a=page.request.get(url+'api/thesis').json()['audit']
        assert a['state']=='STOPPED'
        close()
        start()
        page.locator('[data-go="thesis"]').click()
        page.locator("#vStage summary").first.click()
        page.locator("#vInputResume").click()
        page.locator("#vInputResume:disabled").wait_for(timeout=10000)
        page.locator('#vInputSave:visible').wait_for(timeout=90000)
        report=page.request.get(url+"api/thesis-inputs.json").json()
        assert report['id']==a['id'] and len(report['cells'])==538 and report['state'] in ('DONE','PARTIAL'), report.get('error')
        assert len(set(tuple(r['key']) for r in report['cells']))==538
        print("INPUTS", report['state'],sum(r['inputs_ok'] for r in report['cells']),len(report['files']))
        page.locator("#vKS").click()
        page.locator("#vSaveKS").wait_for(state="visible",timeout=30000)
        with page.expect_download() as downloaded:
            page.locator("#vSaveKS").click()
        result=json.loads(downloaded.value.path().read_bytes())
        assert result["admission"] is False
        assert result["status"] in ("COMPONENT_ONLY","BLOCKED")
        print("KS",result["status"],result.get("reason",""))
        assert page.locator("#vStart").is_disabled()
        page.locator("#vGaps").check()
        assert page.locator("#vMatrix tr").count() == 0
        page.locator("#vGaps").uncheck()
        page.locator("#vTask").select_option("R08")
        page.locator("#vProfile").select_option("AB")
        assert page.locator("#vMatrix tr").count() == 5
        assert "TIGER" in page.locator("#vMatrix").inner_text()
        page.locator("#vStage summary").first.click()
        assert "coreq.json" in page.locator("#vRows").text_content()
        assert page.locator("#vStart").is_disabled()
        assert page.locator("#vResume").is_disabled()
        page.locator("#vFind").fill("PureSVD")
        assert page.locator("#vRows tr").count() == 1
        for op in ["start", "resume"]:
            response = page.evaluate(
                """async op=>{try {await api('thesis',{action:op,id:''});return 'fail'}catch(e){return e.message}}""",
                op,
            )
            print(response)
            assert "122" in response
        import io

        with zipfile.ZipFile(
            io.BytesIO(page.request.get(url + "api/thesis.zip").body())
        ) as z:
            assert len(json.loads(z.read("q10.json"))["records"])==24
            assert z.testzip() is None and len(json.loads(z.read("queue.json"))) == 1214
            assert len(json.loads(z.read("stage.json"))["cells"]) == 538
            assert len(json.loads(z.read("blind.json"))) == 25
            assert len(json.loads(z.read("engine_controls.json"))["records"])==16
            assert len(json.loads(z.read("full_keys.json"))) == 35
            assert len(json.loads(z.read("full_sources.json"))) == 5
            assert "results.json" not in z.namelist()
            assert json.loads(z.read("ks_windows.json"))["admission"] is False
            assert {
                "PROTOCOL.md",
                "README_RU.md",
                "methods.csv",
                "coverage.csv",
                "contracts538.json",
                "q4_corrected.json", "q4_audit.json",
                "content.json", "factors.json", "seq3.json",
                "cells.csv",
                "tasks.csv",
            } <= set(z.namelist())
            if len(sys.argv) > 1:
                with Path(sys.argv[1]).open("xb") as out:
                    out.write(z.fp.getvalue())
        page.locator('[data-go="real"]').click()
        assert page.locator("#thesis").is_hidden()
        assert not errors, errors
        print("PASS 122 rows, search, server denial start/resume, ZIP, navigation")
    finally:
        if proc:
            close()
        browser.close()
