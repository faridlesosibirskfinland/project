"""Local MAG site with separate real and synthetic queues."""

import sys, os, uuid, datetime, json, traceback, contextlib
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boot import EXT, home, verify, now

ROOT = home()
verify(ROOT)
for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path[:0] = [
    str(ROOT / p) for p in ("checked/scripts", "scripts", "MAG_Handoff/app")
]
from start_mag import Tee
import server
from store import Rejected


def main():
    try:
        import numpy, scipy, torch, pyarrow
        from mag_numeric import load_booster

        gb = load_booster()
        torch.set_num_threads(1)
        versions = {m.__name__: m.__version__ for m in (numpy, scipy, torch, gb, pyarrow)}
        print("LIBS", versions)
    except Exception:
        print(
            "LIBRARY_ERROR. Windows x64 requires Microsoft Visual C++ Redistributable x64. See README.md."
        )
        raise
    from queue_real import Real

    from thesis import Study
    from preflight_core import Preflight
    from full_core import FullInputs
    from pilot_control import Pilot
    real = study = audit = full = pilot = None
    orig = server.Store

    class WithReal(orig):
        def __init__(self, path):
            nonlocal real, study, audit, full, pilot
            super().__init__(path)
            real = Real(ROOT, path, jobs, versions)
            study = Study(path,real.scope,real.version)
            audit = Preflight(ROOT,path,study.plan)
            full=FullInputs(ROOT,path,study.plan)
            study.full_inputs=full
            pilot = Pilot(ROOT, path)

        def close(self):
            failures = []
            try:
                for component in (pilot, full, audit, study, real):
                    try:
                        component.close()
                    except Exception as error:
                        failures.append(error)
            finally:
                super().close()
            if failures:
                raise failures[0]

    jobs = server.Jobs()
    server.Jobs = lambda: jobs
    server.Store = WithReal
    web = EXT / "web"
    base = ROOT / "MAG_Handoff/web"

    class Interface(server.Handler):
        def serve(self):
            url = urlsplit(self.path)
            p = url.path
            host = "127.0.0.1:" + str(self.server.server_port)
            if self.headers.get("Host") != host:
                return self.send({"error": "Локальный доступ"}, 403)
            rid = parse_qs(url.query).get("id", [None])[0]
            if self.command == "POST":
                if p in ("/api/real","/api/thesis","/api/pilot"):
                    if (
                        self.headers.get("Origin") != "http://" + host
                        or self.headers.get("X-Mag") != server.TOKEN
                        or self.headers.get_content_type() != "application/json"
                    ):
                        return self.send({"error": "Обновите страницу."}, 403)
                    n = int(self.headers.get("Content-Length", 0))
                    if not 0 < n < 1024:
                        raise Rejected("Неверный размер команды.")
                    with real.guard:
                        pilot_request = json.loads(self.rfile.read(n)) if p == "/api/pilot" else None
                        if isinstance(pilot_request, dict) and pilot_request.get("action") == "stop":
                            return self.send(pilot.command(pilot_request), 202)
                        if any(
                            x["state"] in ("RUNNING", "STOPPING", "PAUSING")
                            for x in self.server.store.snapshot(None)["history"]
                        ):
                            raise Rejected("Сначала завершите демонстрацию.")
                        if p == "/api/pilot":
                            request = pilot_request
                            if isinstance(request, dict) and request.get("action") != "stop":
                                if real.busy() or study.busy() or audit.busy() or full.busy() or jobs.snapshot()["running"]:
                                    raise Rejected("Сначала остановите другие расчёты и загрузки.")
                            return self.send(pilot.command(request), 202)
                        if pilot.busy():
                            raise Rejected("Сначала остановите калибровочную часть.")
                        if p == "/api/thesis":
                            if real.busy() or jobs.snapshot()["running"]:
                                raise Rejected("Завершите техническую операцию.")
                            request=json.loads(self.rfile.read(n))
                            if isinstance(request,dict) and set(request)=={"full","id"}:
                                if study.busy() or audit.busy():
                                    raise Rejected("Завершите текущую проверку или серию.")
                                return self.send(full.command(request["full"],request["id"]),202)
                            if full.busy():
                                raise Rejected("Сначала остановите подготовку полных данных.")
                            if isinstance(request,dict) and set(request)=={"audit","id"}:
                                if study.busy():
                                    raise Rejected("Завершите научную операцию.")
                                return self.send(audit.command(request["audit"],request["id"]),202)
                            if audit.busy():
                                raise Rejected("Дождитесь проверки данных.")
                            if request=={"action":"check_ks"}:
                                if study.busy():
                                    raise Rejected("Завершите научную операцию.")
                                from ks_checks import local
                                return self.send(local(ROOT))
                            return self.send(study.command(request),202)
                        if study.busy() or audit.busy() or full.busy():
                            raise Rejected("Остановите научную серию.")
                        return self.send(real.act(json.loads(self.rfile.read(n))), 202)
                with real.guard:
                    if (real.busy() or study.busy() or audit.busy() or full.busy() or pilot.busy()) and p in (
                        "/api/datasets",
                        "/api/start",
                        "/api/resume",
                    ):
                        raise Rejected("Сначала приостановите реальную серию.")
                    return super().serve()
            if p == "/api/real":
                return self.send(real.snapshot(rid))
            if p == "/api/pilot":
                return self.send(pilot.snapshot())
            if p == "/api/pilot.zip":
                return self.send(pilot.export(rid), 200, "application/zip", "MAG_PILOT_" + (rid or "") + ".zip")
            if p == "/api/thesis":
                return self.send(dict(study.snapshot(),audit=audit.snapshot(),full=full.snapshot()))
            if p=="/api/thesis-full.json":
                return self.send(full.export().encode(),200,"application/json","MAG_FULL.json")
            if p=="/api/thesis-inputs.json":
                return self.send(audit.export().encode(),200,"application/json","MAG_INPUTS.json")
            if p == "/api/thesis-methods":
                return self.send(study.rows)
            if p == "/api/thesis.zip":
                return self.send(study.export(),200,"application/zip","MAG_VKR_AUDIT.zip")
            if p == "/api/real.zip":
                if not rid or not __import__("re").fullmatch("[a-f0-9]{16}", rid):
                    raise Rejected("Выберите серию.")
                return self.send(
                    real.export(rid), 200, "application/zip", "MAG_REAL_" + rid + ".zip"
                )
            if p in ("/real.css", "/real.js", "/thesis.js", "/pilot.js"):
                return self.send(
                    (web / p[1:]).read_bytes(),
                    200,
                    ("text/css" if p.endswith("css") else "text/javascript")
                    + "; charset=utf-8",
                )
            if p == "/":
                h = (base / "index.html").read_text(encoding="utf-8")
                h = h.replace("__TOKEN__", server.TOKEN).replace(
                    "MAG • Управление серией", "MAG • Реальные данные"
                )
                h = h.replace(
                    "</head>",
                    '<link rel="stylesheet" href="/real.css"><script defer src="/real.js"></script><script defer src="/thesis.js"></script><script defer src="/pilot.js"></script></head>',
                )
                h = h.replace(
                    "<nav>",
                    '<nav><button data-go="pilot" class="on">Части расчёта</button><button data-go="real">Реальная серия</button><button data-go="thesis">ВКР · наука</button>',
                ).replace('class="on" data-go="datasets"', 'data-go="datasets"')
                h = (
                    h.replace(">Эксперимент</button>", ">Демо</button>")
                    .replace(">История</button>", ">История демо</button>")
                    .replace(">Протокол</button>", ">Протокол демо</button>")
                )
                h = h.replace(
                    '<section id="datasets">',
                    (web / "pilot.html").read_text(encoding="utf-8")
                    + (web / "panel.html").read_text(encoding="utf-8").replace('<section id="real">', '<section id="real" hidden>')
                    + (web / "thesis.html").read_text(encoding="utf-8")
                    + '<section id="datasets" hidden>',
                )
                h = h.replace(
                    "Вкладка «Эксперимент» управляет шестью методами демонстратора на синтетических данных. Для научной серии потребуется отдельная интеграция.",
                    "Вкладка «Реальная серия» управляет техническими прогонами на реальных данных. Синтетика доступна отдельно во вкладке «Демо».",
                )
                h = h.replace(
                    "MAG · Проверка данных и демонстратор", "MAG · Инженерная проверка"
                )
                return self.send(h.encode(), 200, "text/html; charset=utf-8")
            if p == "/app.js":
                s = (
                    (base / "app.js")
                    .read_text(encoding="utf-8")
                    .replace(
                        "['datasets','series','history','details']",
                        "['pilot','real','thesis','datasets','series','history','details']",
                    )
                )
                return self.send(s.encode(), 200, "text/javascript; charset=utf-8")
            return super().serve()

    server.Handler = Interface
    flags = sys.argv[1:]
    sys.argv = ["server.py", "--port", "0"] + flags
    server.main()


if __name__ == "__main__":
    directory = ROOT / "logs"
    directory.mkdir(exist_ok=True)
    label = (
        "site_real_"
        + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
        + uuid.uuid4().hex[:8]
        + ".log"
    )
    rc = 1
    with (
        (directory / label).open("x", encoding="utf-8") as fp,
        contextlib.redirect_stdout(Tee(sys.stdout, fp)),
        contextlib.redirect_stderr(Tee(sys.stderr, fp)),
    ):
        print("TASK=SITE_REAL START=" + now(), "LOG=logs/" + label)
        try:
            main()
            rc = 0
        except SystemExit as exc:
            rc = exc.code or 0
        except Exception:
            traceback.print_exc(limit=7)
        finally:
            print(
                "END=" + now(),
                "STATUS=" + ("PASS" if rc == 0 else "ERROR"),
                "EXIT=" + str(rc),
            )
    sys.exit(rc)
