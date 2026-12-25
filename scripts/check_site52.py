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
        with zipfile.ZipFile(sys.argv[1]) as z:
            state = json.loads(z.read("run.json"))
            state["cells"] = json.loads(z.read("cells.json"))
        state.update(busy=False, history=[state["run"]])
        body = []

        def intercept(route):
            if route.request.method == "POST":
                body.append(route.request.post_data_json)
                route.fulfill(json={"id": state["run"]["id"]})
            else:
                route.fulfill(json=state)

        page.route("**/api/real*", intercept)
        start()
        page.locator("#rResume").wait_for(timeout=10000)
        assert not page.locator("#rExtra52").is_checked()
        page.locator("#rOnline").check()
        page.locator("#rExtra52").check()
        click("Resume")
        page.wait_for_timeout(600)
        assert (
            len(body) == 1
            and body[0]["action"] == "resume"
            and body[0]["id"] == "556e725912524645"
            and body[0]["extra52"]
            and body[0]["online"]
            and not errors
        ), (body, errors)
        print("BROWSER PASS intercepted resume request", body)
    finally:
        if proc:
            close()
        browser.close()
