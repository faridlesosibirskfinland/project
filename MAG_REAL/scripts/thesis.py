"""Server-side all-or-nothing scientific admission. Never call probe or measure."""

import contextlib, hashlib, io, json, sqlite3, threading, uuid, zipfile
from pathlib import Path
from boot import EXT, read, sha, now, need
from store import Rejected

BASE = EXT / "science"


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def compile_plan(scope):
    keys = [(r["task"], r["dataset"], r["method"]) for r in scope["cells"]]
    need(
        len(set(keys)) == len(keys) == 538 and len(set(k[2] for k in keys)) == 122,
        "VKR_SCOPE",
    )
    blocks = sorted({k[:2] for k in keys})
    need(len(blocks) == 68, "VKR_BLOCKS")
    return (
        [["split", *b] for b in blocks]
        + [["validation", *k] for k in keys]
        + [["freeze"]]
        + [["test", *k] for k in keys]
        + [["analysis", *b] for b in blocks]
        + [["report"]]
    )


def check_release(rows, plan, release):
    methods = {r["method"] for r in rows}
    keys = {tuple(job[1:]) for job in plan if job[0] == "test"}
    if (
        len(rows) != 122
        or len(methods) != 122
        or methods != {k[2] for k in keys}
        or len(keys) != 538
    ):
        return False
    if not release or not all(r["admission"] == "QUALIFIED" for r in rows):
        return False
    if not release.approved or release.plan_sha != digest(plan):
        return False
    if set(release.adapters) != methods or set(release.evidence) != keys:
        return False
    return all(release.verify(key) is True for key in keys)


def approved_release():
    # No approved scientific bundle exists in this revision. A reviewed code
    # release is required. Neither HTTP nor a local edit of the CSV can enable it.
    return None


class Study:
    def __init__(self, state, scope, env):
        self.rows = read(BASE / "methods.json")
        self.plan = compile_plan(scope)
        stage = read(BASE / "stage.json")
        ledger = {
            (r["task"], r["dataset"], r["method"]): r["component"]
            for r in stage["cells"]
        }
        need(
            len(ledger) == len(stage["cells"]) == 538
            and set(ledger) == {tuple(j[1:]) for j in self.plan if j[0] == "test"},
            "VKR_STAGE",
        )
        need(stage["status"] == "COMPONENT_ONLY", "STAGE_TYPE")
        for rel, expected in stage["pins"].items():
            file = (EXT.parent / rel).resolve()
            need(
                file.is_relative_to(EXT.resolve())
                and file.is_file()
                and sha(file) == expected,
                "STAGE_DIGEST",
            )
        contracts = read(BASE / "contracts538.json")
        by_key = {(z["task"], z["profile"], z["method"]): z for z in contracts}
        need(
            len(contracts) == 538
            and set(by_key) == set(ledger)
            and all("error" not in z for z in contracts),
            "OUTPUT_CONTRACT",
        )
        controls = read(BASE / "engine_controls.json")["registry"]
        table = {r["method"]:r for r in controls}
        need(len(table)==len(controls)==43 and set(table)=={m["method"] for m in self.rows if m["tier"]!="CORE"}, "CONTROL_SCOPE")
        extra = read(BASE / "q10.json")
        pending = {name for name,r in table.items() if r["status"]!="TRAINING_REPLAY"}
        opened = set(extra["open_models"])
        need(extra["scope"]=="COMPONENT_ONLY" and len(extra["records"])==24 and
             {r["method"] for r in extra["records"]}==pending-opened and
             opened=={"TIGER","P5","KBRD","KGSF"}, "Q10_REGISTRY")
        for record in extra["records"]:
            name = record["method"]
            need(any((d,m)==(record["profile"],name) for t,d,m in ledger), "Q10_PROFILE")
            table[name].update(status=record["scope"], profiles=[record["profile"]])
        for name in opened:
            table[name].update(status="PREFIX_ONLY",profiles=sorted({d for t,d,m in ledger if m==name}))
        m = extra["tiger_ab_control"]
        table["TIGER"].update(status="GENERATION_CONTROL",profiles=["AB"],
            remaining=f"На фрагменте AB получено {m['distinct']} разных кодов за {m['generated']} запросов. Коллизий до суффикса — {m['collisions']}. Проверить исходный кодировщик и независимую выборку AB, AS, AT.")
        table["DDPG"]["remaining"]="Проверить пространство действий, калибровку симулятора и возврат на независимых траекториях."
        for r in self.rows:
            r["engine_control"]=table.get(r["method"])
            r["coverage"] = [
                dict(
                    task=t,
                    profile=d,
                    file=v,
                    ties=by_key[t, d, m].get("boundary_ties"),
                    split=by_key[t, d, m]["split"],
                )
                for (t, d, m), v in ledger.items()
                if m == r["method"]
            ]
            r["components"] = [
                f"{t} · {d} · {v}"
                for (t, d, m), v in ledger.items()
                if m == r["method"] and v
            ]
        self.full_inputs = None
        self.release = approved_release()
        self.env = env
        self.path = state / "thesis.sqlite3"
        self.lock = threading.RLock()
        self.worker = None
        self.halt = threading.Event()
        self.action = "STOPPED"
        self.error = ""
        self.active = ""
        with self.db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS run(id TEXT PRIMARY KEY,signature TEXT,state TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS results(id TEXT,pos INTEGER,payload TEXT,checksum TEXT,PRIMARY KEY(id,pos))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS progress(id TEXT PRIMARY KEY, completed INTEGER NOT NULL)"
            )
            db.execute(
                "UPDATE run SET state='INTERRUPTED' WHERE state IN ('RUNNING','STOPPING','PAUSING')"
            )

    @contextlib.contextmanager
    def db(self):
        with contextlib.closing(sqlite3.connect(self.path, timeout=10)) as db:
            with db:
                yield db

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def allowed(self):
        if self.full_inputs is not None and (
            not self.full_inputs.ready()
            or getattr(self.release, "full_inputs", None) is not self.full_inputs
        ):
            return False
        return check_release(self.rows, self.plan, self.release)

    def snapshot(self):
        with self.lock, self.db() as db:
            row = db.execute(
                "SELECT id,state FROM run ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            rid, state = row if row else ("", "READY")
            n = db.execute(
                "SELECT COUNT(*) FROM results WHERE id=?", (rid,)
            ).fetchone()[0]
            return dict(
                id=rid,
                state=state if self.allowed() else "BLOCKED",
                qualified=sum(
                    r["admission"] == "QUALIFIED"
                    and self.release is not None
                    and all(
                        self.release.verify(tuple(j[1:])) is True
                        for j in self.plan
                        if j[0] == "test" and j[3] == r["method"]
                    )
                    for r in self.rows
                ),
                reviewed_release=bool(self.release and self.release.approved),
                pending=sum(r["admission"] != "QUALIFIED" for r in self.rows),
                done=n,
                total=len(self.plan),
                active=self.active,
                error=self.error,
            )

    def command(self, x):
        with self.lock:
            if not isinstance(x, dict) or set(x) != {"action", "id"}:
                raise Rejected("Неверные параметры ВКР")
            op = x["action"]
            s = self.snapshot()
            if x["id"] != s["id"]:
                raise Rejected("Обновите номер серии ВКР")
            if op in ("pause", "stop") and self.busy() and s["state"] == "RUNNING":
                self.action = "PAUSED" if op == "pause" else "STOPPED"
                with self.db() as db:
                    db.execute(
                        "UPDATE run SET state=? WHERE id=?",
                        ("PAUSING" if op == "pause" else "STOPPING", s["id"]),
                    )
                self.halt.set()
                return s
            if not self.allowed():
                raise Rejected(
                    "Запуск ВКР закрыт до научного допуска всех 122 методов и проверки всех 538 сочетаний"
                )
            if self.busy():
                raise Rejected("ВКР уже выполняется")
            signature = digest([self.env, self.release.signature, self.plan])
            with self.db() as db:
                if op == "start" and s["state"] == "READY":
                    rid = uuid.uuid4().hex
                    db.execute(
                        "INSERT INTO run VALUES(?,?,'RUNNING')", (rid, signature)
                    )
                    db.execute("INSERT INTO progress VALUES(?,0)", (rid,))
                elif op == "resume" and s["state"] in (
                    "PAUSED",
                    "STOPPED",
                    "INTERRUPTED",
                    "ERROR",
                ):
                    rid = s["id"]
                    if (
                        db.execute(
                            "SELECT signature FROM run WHERE id=?", (rid,)
                        ).fetchone()[0]
                        != signature
                    ):
                        raise Rejected("Изменилась среда или программа ВКР")
                    self.verify(db, rid)
                    db.execute("UPDATE run SET state='RUNNING' WHERE id=?", (rid,))
                else:
                    raise Rejected("Недопустимый переход ВКР")
            self.halt.clear()
            self.error = ""
            self.worker = threading.Thread(
                target=self.process, args=(rid,), daemon=False
            )
            self.worker.start()
            return dict(id=rid)

    def verify(self, db, rid):
        previous = []
        for i, payload, check in db.execute(
            "SELECT pos,payload,checksum FROM results WHERE id=? ORDER BY pos", (rid,)
        ):
            if (
                i != len(previous)
                or i >= len(self.plan)
                or digest([rid, i, self.plan[i], payload]) != check
            ):
                raise Rejected("Повреждён шаг ВКР")
            item=json.loads(payload)
            if self.release is None or self.release.validate(self.plan[i],item) is not True:
                raise Rejected("Результат не соответствует шагу ВКР")
            previous.append(item)
        if db.execute(
            "SELECT completed FROM progress WHERE id=?", (rid,)
        ).fetchone() != (len(previous),):
            raise Rejected("Нарушена полнота сохранённых шагов ВКР")
        return previous

    def process(self, rid):
        state = "ERROR"
        try:
            with self.db() as db:
                previous = self.verify(db, rid)
            for pos in range(len(previous), len(self.plan)):
                if self.halt.is_set():
                    state = self.action
                    break
                job = self.plan[pos]
                self.active = " · ".join(job)
                print("THESIS", now(), rid, pos, self.active, flush=True)
                try:
                    handler = getattr(self.release, "execute_interruptible", None)
                    result = (
                        handler(rid, job, previous, self.halt.is_set)
                        if handler
                        else self.release.execute(rid, job, previous)
                    )
                except InterruptedError:
                    if not self.halt.is_set():
                        raise
                    state = self.action
                    break
                need(self.release.validate(job, result) is True, "VKR_OUTPUT")
                payload = encode(result)
                with self.db() as db:
                    db.execute(
                        "INSERT INTO results VALUES(?,?,?,?)",
                        (rid, pos, payload, digest([rid, pos, job, payload])),
                    )
                    changed = db.execute(
                        "UPDATE progress SET completed=? WHERE id=? AND completed=?",
                        (pos + 1, rid, pos),
                    )
                    need(changed.rowcount == 1, "VKR_PROGRESS")
                previous.append(result)
            else:
                state = "DONE"
        except Exception as e:
            self.error = type(e).__name__
            print("THESIS_ERROR", rid, self.error, flush=True)
        finally:
            with self.lock, self.db() as db:
                db.execute("UPDATE run SET state=? WHERE id=?", (state, rid))
                self.active = ""
                print("THESIS_END", now(), rid, state, flush=True)

    def close(self):
        self.action = "STOPPED"
        self.halt.set()
        if self.worker:
            self.worker.join()

    def export(self):
        buf = io.BytesIO()
        with (
            self.lock,
            self.db() as db,
            zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z,
        ):
            for f in BASE.iterdir():
                if (
                    f.is_file()
                    and not f.is_symlink()
                    and f.suffix in (".md", ".csv", ".json", ".txt")
                ):
                    z.write(f, f.name)
            s = self.snapshot()
            z.writestr("state.json", encode(s))
            z.writestr("queue.json", encode(self.plan))
            if self.full_inputs is not None:
                z.writestr("full_inputs.json", encode(self.full_inputs.snapshot()))
                z.writestr("full_sources.json", encode(self.full_inputs.sources))
                z.writestr("full_keys.json", encode(self.full_inputs.keys))
            if self.allowed() and s["id"]:
                z.writestr("results.json", encode(self.verify(db, s["id"])))
        return buf.getvalue()
