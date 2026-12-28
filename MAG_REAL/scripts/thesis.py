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


def approved_release(*, state=None, plan=None, full_inputs=None):
    # Study is constructed before FullInputs. The production binding follows
    # through bind_full_inputs; a missing reviewed release remains blocked.
    if state is None or plan is None:
        return None
    from full_study_release import load_reviewed_release
    return load_reviewed_release(EXT.parent, state, plan, full_inputs)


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
        changed_paths = []
        for rel, expected in stage["pins"].items():
            source = EXT.parent / rel
            file = source.resolve()
            need(
                file.is_relative_to(EXT.resolve())
                and file.is_file()
                and not source.is_symlink(),
                "STAGE_SOURCE_MISSING_OR_UNSAFE",
            )
            if sha(file) != expected:
                changed_paths.append(rel)
        # These pins describe historical component checks, not a scientific
        # release. boot.verify protects current delivered files separately.
        # Keep the original evidence intact and expose code changes explicitly.
        self.component_evidence = dict(
            scope="HISTORICAL_COMPONENT_ONLY", evidence_current=not changed_paths,
            changed_paths=sorted(changed_paths), scientific_admission=False,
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

    def bind_full_inputs(self, full_inputs):
        from full_study_release import ReleaseBlocked
        need(not self.busy(), "VKR_BUSY")
        self.full_inputs = full_inputs
        try:
            self.release = approved_release(state=self.path.parent, plan=self.plan,
                                            full_inputs=full_inputs)
            self.release_load = dict(status="READY", code="REVIEWED_SCIENTIFIC_RELEASE_BOUND")
        except ReleaseBlocked as error:
            self.release = None
            self.release_load = dict(status="BLOCKED", code=error.code, details=error.details)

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

    def admission_status(self, allowed, qualified, state):
        """Explain the existing gate without granting or changing admission."""
        keys = {tuple(job[1:]) for job in self.plan if job[0] == "test"}
        blocks = {key[:2] for key in keys}
        methods = {key[2] for key in keys}
        approved = bool(self.release and self.release.approved)
        release_load = getattr(self, "release_load", dict(status="NOT_REGISTERED"))
        describe = getattr(self.release, "status_snapshot", None)
        details = describe() if callable(describe) else {}
        need(isinstance(details, dict), "RELEASE_STATUS_CONTRACT")
        blockers = []
        if not approved:
            blockers.append(dict(code="FULL_RELEASE_NOT_APPROVED", owner="developer",
                message="Полный научный исполнитель ещё не принят: нужны все адаптеры, зарегистрированный протокол и независимое оценивание."))
        if qualified != len(methods):
            blockers.append(dict(code="METHOD_QUALIFICATION_PENDING", owner="developer",
                message=f"Научный допуск подтверждён для {qualified} из {len(methods)} методов. Требуется весь состав одновременно."))
        for item in details.get("blockers", []):
            need(isinstance(item, dict) and all(isinstance(item.get(k), str)
                 for k in ("code", "owner", "message")), "RELEASE_BLOCKER_CONTRACT")
            if item["code"] not in {row["code"] for row in blockers}:
                blockers.append(dict(item))
        data_ready = self.full_inputs is not None and self.full_inputs.ready()
        if self.full_inputs is None:
            data_state = "UNKNOWN"
        elif data_ready:
            data_state = "VERIFIED"
        else:
            current = self.full_inputs.snapshot()
            data_state = "NOT_CURRENT" if current.get("state") == "DONE" else "NOT_VERIFIED"
        if not data_ready:
            blockers.append(dict(code="CURRENT_INPUTS_NOT_VERIFIED", owner="student",
                message="Перед научным запуском требуется проверить доступность зарегистрированных входов на этом компьютере. Это не означает, что прежние файлы отсутствуют."))
        if allowed:
            if state == "DONE":
                action = dict(actor="owner", code="REVIEW_FULL_RESULTS",
                    text="Скачайте результаты ZIP и выполните итоговую проверку исследования.")
            elif state in ("RUNNING", "STOPPING", "PAUSING"):
                action = dict(actor="student", code="WAIT_FOR_SAVED_OPERATION",
                    text="Дождитесь сохранения текущей операции. Для перерыва используйте «Пауза».")
            elif state in ("STOPPED", "PAUSED", "INTERRUPTED", "ERROR"):
                action = dict(actor="student", code="RESUME_FULL_STUDY",
                    text="Продолжите существующую научную серию. Сохранённые операции будут проверены.")
            else:
                action = dict(actor="student", code="START_FULL_STUDY",
                    text="Запустите полное исследование кнопкой «Запустить исследование».")
        elif not approved or qualified != len(methods):
            action = dict(actor="developer", code="COMPLETE_FULL_RELEASE",
                text="Завершить полный научный исполнитель, проверку реализаций и регистрацию протокола. Дополнительный запуск для измерения скорости не требуется.")
        elif not data_ready:
            action = dict(actor="student", code="VERIFY_EXISTING_INPUTS",
                text="На вкладке «Данные» проверьте имеющиеся файлы. Готовые архивы используются повторно.")
        else:
            action = dict(actor="developer", code="RESOLVE_RELEASE_BINDING",
                text="Исправить привязку научного выпуска к плану и входам до запуска.")
        return dict(
            schema=1, goal="FULL_SCIENTIFIC_STUDY",
            scope=dict(methods=len(methods), combinations=len(keys), blocks=len(blocks),
                       operations=len(self.plan)),
            gate=dict(required=len(methods), qualified=qualified, launch_allowed=allowed),
            release=dict(present=self.release is not None, approved=approved,
                         adapters_registered=details.get("adapters_registered"),
                         evidence_verified=details.get("evidence_verified"), loader=release_load),
            protocol=dict(status=details.get("protocol_status", "NOT_REGISTERED")),
            data=dict(state=data_state),
            component_evidence=dict(self.component_evidence),
            blockers=blockers, next_action=action,
            phases=[dict(phase=name, operations=sum(job[0] == name for job in self.plan))
                    for name in ("split", "validation", "freeze", "test", "analysis", "report")],
        )

    def snapshot(self):
        with self.lock, self.db() as db:
            row = db.execute(
                "SELECT id,state FROM run ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            rid, state = row if row else ("", "READY")
            n = db.execute(
                "SELECT COUNT(*) FROM results WHERE id=?", (rid,)
            ).fetchone()[0]
            allowed = self.allowed()
            qualified = sum(
                r["admission"] == "QUALIFIED"
                and self.release is not None
                and all(self.release.verify(tuple(j[1:])) is True
                        for j in self.plan if j[0] == "test" and j[3] == r["method"])
                for r in self.rows
            )
            return dict(
                id=rid,
                state=state if allowed else "BLOCKED",
                qualified=qualified,
                reviewed_release=bool(self.release and self.release.approved),
                pending=sum(r["admission"] != "QUALIFIED" for r in self.rows),
                done=n,
                total=len(self.plan),
                active=self.active,
                error=self.error,
                admission=self.admission_status(allowed, qualified, state),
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
