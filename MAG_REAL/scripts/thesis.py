"""Server-side admission for pinned subsets and the legacy full plan. Never call probe or measure."""

import contextlib, csv, hashlib, io, json, re, sqlite3, threading, uuid, zipfile
import time
from ctr_full_block import _lock
from boot import EXT, read, sha, now, need
from store import Rejected
from native_diagnostics import diagnostic, reason as describe_failure

BASE = EXT / "science"
SESSION_SECONDS = 12 * 60 * 60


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
        self.session_seconds = SESSION_SECONDS
        self.rows = read(BASE / "methods.json")
        self.plan = self.target = compile_plan(scope)
        self.selected = False
        self.edition = "A3"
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
        self.lease = state / "study.lock"
        self.native = self.audit = None
        self.failures = []
        with _lock(self.lease), self.db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS events(id TEXT,utc TEXT,pos INTEGER,event TEXT,detail TEXT)")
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

    def bind_selected(self,edition="A3"):
        self.edition=edition
        from full_study_release import load_selected,ReleaseBlocked
        from release_runtime import startup
        self.selected=True
        try:
            self.release=load_selected(EXT.parent,self.path.parent,self.target,edition)
            self.plan=self.release.plan
            self.release_load=dict(status="REGISTERED",code=self.release.release_id)
            self.native=startup(EXT.parent,self.path.parent,self.release,self.env)
            self.env=dict(self.env,code=self.release.signature,runtime=self.native.get("runtime_signature"))
        except ReleaseBlocked as error:
            self.release=None
            self.plan=[]
            self.release_load=dict(status="BLOCKED",code=error.code,details=error.details)
            self.native=dict(run_id=uuid.uuid4().hex,ready=False,status=error.code,finished=now(),
                failure=diagnostic(error.__cause__ or error,"installation","load_selected"))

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
        if self.selected:
            return bool(self.release and self.native and self.native["ready"] and self.release.approved
                        and self.native is self.release.native and self.native["environment_sha256"]==digest(self.env)
                        and self.plan and self.plan==self.release.manifest["queue"])
        if self.audit is not None and not self.audit.ready():
            return False
        if self.native is not None and not self.native["ready"]:
            return False
        if self.full_inputs is not None and (
            not self.full_inputs.ready()
            or getattr(self.release, "full_inputs", None) is not self.full_inputs
        ):
            return False
        return check_release(self.rows, self.plan, self.release)

    def admission_status(self, allowed, qualified, state):
        if self.selected:
            from full_study_release import SCOPE
            methods=list(self.release.methods) if self.release else []
            reason=self.native["status"]
            text=f"Запустите {self.edition}. Передайте ZIP после первых метрик подбора и после завершения или при ошибке."
            if not allowed:
                reason=reason if not self.native["ready"] else "VERSION_OR_INPUT_CHANGED"
                item=self.native.get("failure")
                detail=describe_failure(item) if item else reason
                text="Запуск закрыт. " + detail + ". Скачайте ZIP и передайте владельцу."
                if reason in ("RAM_RESERVE","DISK_RESERVE","EASE_DISK"):
                    text+=" Освободите память или место на диске и перезапустите MAG."
            elif state=="ERROR":
                text="Операция остановлена. Скачайте ZIP и передайте владельцу."
            elif state=="DONE":
                text=f"{self.edition} завершён. Передайте ZIP для проверки результатов."
            elif state in ("RUNNING","STOPPING","PAUSING"):
                text="Дождитесь сохранения операции. Для перерыва нажмите «Пауза»."
            elif state!="READY":
                text="Продолжите исследование после проверки сохранённых операций."
            return dict(schema=1,goal="FULL_SCIENTIFIC_STUDY",
                scope=dict(methods=SCOPE["methods"],blocks=SCOPE["blocks"],combinations=SCOPE["cells"],operations=len(self.target)),
                gate=dict(required=len(methods),qualified=qualified,launch_allowed=allowed),
                release=dict(methods=methods,loader=self.release_load,block=self.release.protocol["block"] if self.release else None),
                protocol=dict(status=self.release_load["status"]),component_evidence=self.component_evidence,
                data=dict(state=reason),blockers=[] if allowed else [dict(code=reason,owner="student",message=text)],
                next_action=dict(actor="owner" if state=="DONE" and allowed else "student",code=reason,text=text),
                phases=[dict(phase=k,operations=sum(j[0]==k for j in self.plan)) for k in dict.fromkeys(j[0] for j in self.plan)])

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
        if release_load.get("code") == "SCIENTIFIC_RELEASE_NOT_REVIEWED":
            blockers.append(dict(code="PROTOCOL_REGISTRATION", owner="developer",
                message="Решения 1–10 утверждены. Разработчику нужно завершить регистрацию всех блоков и проверить доступ к официальной оценке MPD."))
        if qualified != len(methods):
            blockers.append(dict(code="METHOD_QUALIFICATION_PENDING", owner="developer",
                message=f"Научный допуск подтверждён для {qualified} из {len(methods)} методов. Требуется весь состав одновременно."))
        for item in details.get("blockers", []):
            need(isinstance(item, dict) and all(isinstance(item.get(k), str)
                 for k in ("code", "owner", "message")), "RELEASE_BLOCKER_CONTRACT")
            if item["code"] not in {row["code"] for row in blockers}:
                blockers.append(dict(item))
        data_ready = (self.full_inputs is not None and self.full_inputs.ready()
                      and (self.audit is None or self.audit.ready()))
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
        if self.native and not self.native["ready"]:
            blockers.append(dict(code="NATIVE_CHECKS_REQUIRED", owner="student",
                message="Проверка Windows не пройдена. Код " + self.native["status"]))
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
        elif self.native and not self.native["ready"]:
            action = dict(actor="student", code="NATIVE_CHECKS_REQUIRED",
                text="Передайте архив состояния с ошибкой проверки Windows.")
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
            db.execute("BEGIN")
            row = db.execute(
                "SELECT id,state FROM run ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            rid, state = row if row else ("", "READY")
            n = db.execute(
                "SELECT COUNT(*) FROM results WHERE id=?", (rid,)
            ).fetchone()[0]
            allowed = self.allowed()
            error = self.error
            pause_reason = None
            if rid:
                last = db.execute("SELECT event,detail FROM events WHERE id=? ORDER BY rowid DESC LIMIT 1", (rid,)).fetchone()
                if state == "PAUSED" and last and last[0] == "PAUSED":
                    pause_reason = last[1] or None
                if state == "ERROR" and last and last[0] == "ERROR":
                    error = last[1]
                if (state not in {"RUNNING", "PAUSING", "STOPPING", "STOPPED", "PAUSED", "ERROR", "INTERRUPTED", "DONE"}
                        or state == "DONE" and (n != len(self.plan) or not last or last[0] != "DONE") or
                        db.execute("SELECT completed FROM progress WHERE id=?", (rid,)).fetchone() != (n,)):
                    allowed, error = False, "VKR_INVALID_PROGRESS"
                if self.selected and self.release and db.execute("SELECT signature FROM run WHERE id=?",(rid,)).fetchone() != (digest([self.env,self.release.signature,self.plan]),):
                    allowed,error=False,"VKR_ENVIRONMENT_CHANGED"
                if allowed and state == "DONE":
                    try:
                        self.verify(db, rid)
                    except (Rejected, ValueError, RuntimeError, TypeError, KeyError, OSError):
                        allowed, error = False, "VKR_INVALID_RESULT"
            qualified = sum(
                r["admission"] == "QUALIFIED"
                and self.release is not None
                and all(self.release.verify(tuple(j[1:])) is True
                        for j in self.plan if j[0] == "test" and j[3] == r["method"])
                for r in self.rows
            )
            if self.selected:
                qualified=len(self.release.methods) if allowed else 0
            return dict(
                validation_metrics=sum(j[0]=="validation" for j in self.plan[:n]),
                final_metrics=any(j[0]=="test" for j in self.plan[:n]),
                id=rid,
                state=state if allowed else "BLOCKED",
                qualified=qualified,
                reviewed_release=bool(self.release and self.release.approved),
                pending=len(self.rows)-len(self.release.methods) if self.selected and self.release else len(self.rows)-qualified,
                pending_unit="methods_outside_release" if self.selected else "unqualified_methods",
                done=n,
                total=len(self.plan),
                active=self.active,
                pause_reason=pause_reason,
                session_seconds=self.session_seconds,
                error=error,
                native=self.native,
                release_id=getattr(self.release, "release_id", getattr(self.release,"signature",None)),
                protocol_sha256=getattr(self.release, "protocol_sha256", None),
                plan_sha256=digest(self.plan),
                next_phase=self.plan[n][0] if n < len(self.plan) else None,
                admission=self.admission_status(allowed, qualified, state),
            )

    def command(self, x):
        with self.lock:
            if not isinstance(x, dict) or set(x) not in ({"action", "id"},{"action","id","hours"}):
                raise Rejected("Неверные параметры ВКР")
            op = x["action"]
            hours=x.get("hours",12)
            if type(hours) is not int or not 1<=hours<=12 or ("hours" in x and op not in ("start","resume")):
                raise Rejected("Продолжительность сеанса от 1 до 12 целых часов")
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
                    "Запуск закрыт до проверки выпуска и входов на этом компьютере"
                )
            if self.busy():
                raise Rejected("ВКР уже выполняется")
            if not s["admission"]["gate"]["launch_allowed"]:
                raise Rejected("Повреждено состояние серии")
            lease = contextlib.ExitStack()
            try:
                lease.enter_context(_lock(self.lease))
                return self._launch(op, s, lease, hours)
            except OSError as exc:
                lease.close()
                raise Rejected("Не удалось заблокировать очередь ВКР") from exc
            except BaseException:
                lease.close()
                raise

    def _launch(self, op, s, lease, hours):
        if self.selected:
            from release_runtime import check_version
            try:
                check_version(self.release)
            except Exception as exc:
                self.failures.append(diagnostic(exc,"launch","check_version"))
                raise Rejected("Проверка версии не прошла. Передайте ZIP владельцу.") from exc
        signature = digest([self.env, self.release.signature, self.plan])
        with self.db() as db:
            latest = db.execute("SELECT id,state FROM run ORDER BY rowid DESC LIMIT 1").fetchone()
            if (latest or ("", "READY")) != (s["id"], s["state"]):
                raise Rejected("Серия изменилась в другом процессе")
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
            if self.selected:
                record=dict(study_id=rid,release_id=self.release.release_id,commit=self.native["commit"],
                            protocol_sha256=self.release.protocol_sha256,artifacts="private/"+rid,
                            versions=self.env,release_sha256=self.release.signature,
                            native_run_id=self.native["run_id"],native_sha256=digest(self.native),native=self.native)
                db.execute("INSERT INTO events VALUES(?,?,?,?,?)",(rid,now(),s["done"],"RELEASE",encode(record)))
                print("RELEASE",encode(record),flush=True)
            db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (rid, now(), s["done"], op, signature))
            db.execute("INSERT INTO events VALUES(?,?,?,?,?)",(rid,now(),s["done"],"SESSION_SECONDS",str(hours*3600)))
        self.session_seconds=hours*3600
        self.halt.clear()
        self.error = ""
        self.worker = threading.Thread(
            target=self._leased_process, args=(rid,lease), daemon=False
        )
        try:
            self.worker.start()
        except RuntimeError:
            self.worker = None
            with self.db() as db:
                db.execute("UPDATE run SET state='INTERRUPTED' WHERE id=?", (rid,))
            raise
        return dict(id=rid)

    def _leased_process(self, rid, lease):
        with lease:
            self.process(rid)

    def verify(self, db, rid):
        previous = []
        committed = db.execute("SELECT pos,detail FROM events WHERE id=? AND event='COMMITTED' ORDER BY rowid",
                               (rid,)).fetchall()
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
            if len(committed) <= i or committed[i] != (i, digest(item)):
                raise Rejected("Нарушена связь результата с журналом")
            if item.get("run", rid) != rid:
                raise Rejected("Неверная серия результата")
            if self.plan[i] == ["freeze"] and "body" in item:
                path = self._freeze_path(rid)
                if not path.is_file() or path.is_symlink() or read(path) != item["body"]:
                    raise Rejected("Нарушена общая фиксация")
            previous.append(item)
        if len(committed) != len(previous) or db.execute(
            "SELECT completed FROM progress WHERE id=?", (rid,)
        ).fetchone() != (len(previous),):
            raise Rejected("Нарушена полнота сохранённых шагов ВКР")
        return previous

    def _freeze_path(self, rid):
        return self.path.parent / "seals" / digest([rid, self.release.signature]) / "freeze.json"

    def process(self, rid):
        pos = -1
        state = "ERROR"
        deadline = time.monotonic() + self.session_seconds
        reason = ""

        def cancelled():
            nonlocal reason
            if not self.halt.is_set() and time.monotonic() >= deadline:
                with self.lock:
                    if not self.halt.is_set():
                        self.action = "PAUSED"
                        reason = "SESSION_LIMIT"
                        self.halt.set()
            return self.halt.is_set()

        try:
            with self.db() as db:
                previous = self.verify(db, rid)
            for pos in range(len(previous), len(self.plan)):
                if cancelled():
                    state = self.action
                    break
                job = self.plan[pos]
                self.active = " · ".join(map(str,job))
                if self.selected:
                    with self.db() as db:
                        db.execute("INSERT INTO events VALUES(?,?,?,?,?)",(rid,now(),pos,"OPERATION_STARTED",encode(job)))
                print("THESIS", now(), rid, pos, self.active, flush=True)
                try:
                    handler = getattr(self.release, "execute_interruptible", None)
                    result = (
                        handler(rid, job, previous, cancelled)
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
                if job == ["freeze"] and "body" in result:
                    from final_evaluator import seal
                    seal(self._freeze_path(rid), result["body"])
                with self.db() as db:
                    db.execute("INSERT INTO events VALUES(?,?,?,?,?)",
                               (rid, now(), pos, "COMMITTED", digest(result)))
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
            if self.selected:
                item=diagnostic(e,"operation",self.plan[pos][0] if 0<=pos<len(self.plan) else "verify")
                item.update(run_id=self.native["run_id"],study_id=rid,position=pos)
                self.failures.append(item)
                self.error=describe_failure(item)
                print("THESIS_DIAGNOSTIC",encode(item),flush=True)
            if re.fullmatch(r"[A-Z][A-Z_0-9]{2,100}", str(e)):
                self.error += " " + str(e)
            elif isinstance(e, OSError):
                self.error += " errno=" + str(e.errno)
            print("THESIS_ERROR", rid, self.error, flush=True)
        finally:
            with self.lock, self.db() as db:
                db.execute("UPDATE run SET state=? WHERE id=?", (state, rid))
                db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (rid, now(), pos, state, reason if state == "PAUSED" else self.error))
                self.active = ""
                print("THESIS_END", now(), rid, state, flush=True)

    def close(self):
        self.action = "STOPPED"
        self.halt.set()
        if self.worker:
            self.worker.join()

    def export(self):
        try:
            return self._export()
        except Exception as exc:
            if not self.selected:
                raise
            item=diagnostic(exc,"export","audit_zip")
            self.failures.append(item)
            print("THESIS_DIAGNOSTIC",encode(item),flush=True)
            # Start a new in-memory archive after a partial read/write failure.
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,"w") as archive:
                archive.writestr("export_error.json",encode(item))
                archive.writestr("native_diagnostics.json",encode(dict(native=self.native,failures=self.failures)))
            return buf.getvalue()

    def _export(self):
        buf = io.BytesIO()
        with (
            self.lock,
            self.db() as db,
            zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z,
        ):
            for f in BASE.iterdir():
                if self.selected and f.name.startswith(("A1","A2","A3")) and f.name not in (self.edition+".json",self.edition+"_protocol.json"):
                    continue
                if (
                    f.is_file()
                    and not f.is_symlink()
                    and f.suffix in (".md", ".csv", ".json", ".txt")
                ):
                    z.write(f, f.name)
            db.execute("BEGIN")
            s = self.snapshot()
            z.writestr("state.json", encode(s))
            if s["id"]:
                events = db.execute("SELECT utc,pos,event,detail FROM events WHERE id=? ORDER BY rowid",
                                    (s["id"],)).fetchall()
                z.writestr("events.json", encode(events))
            z.writestr("queue.json", encode(self.plan))
            if self.selected:
                z.writestr("native_diagnostics.json",encode(dict(native=self.native,failures=self.failures)))
                z.writestr("environment.json",encode(self.env))
                z.writestr("target_queue.json",encode(self.target))
            if self.audit is not None:
                z.writestr("local_inputs.json", self.audit.export())
            if self.full_inputs is not None:
                z.writestr("full_inputs.json", encode(self.full_inputs.snapshot()))
                z.writestr("full_sources.json", encode(self.full_inputs.sources))
                z.writestr("full_keys.json", encode(self.full_inputs.keys))
            if self.release and s["id"]:
                try:
                    current = db.execute("SELECT signature FROM run WHERE id=?", (s["id"],)).fetchone()
                    need(current == (digest([self.env, self.release.signature, self.plan]),), "VKR_EXPORT_SIGNATURE")
                    results = self.verify(db, s["id"])
                except (Rejected, RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
                    z.writestr("verification_error.json", encode(dict(error=type(error).__name__)))
                else:
                    z.writestr("results.json", encode(results))
                    self._tables(z, results)
        return buf.getvalue()


    def _tables(self, archive, results):
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["task", "profile", "method", "config", "seed", "metric", "value"])
        analyses = []
        grids = getattr(self.release, "cell_grids", {})
        for job, result in zip(self.plan, results):
            body = result.get("body", {})
            if job[0] == "freeze" and body:
                archive.writestr("freeze.json", encode(body))
            if self.selected and job[0]=="validation":
                for metric,value in body["metrics"].items():
                    writer.writerow([*job[1:4],body["config"],body["seed"],"validation/"+metric,value])
            if self.selected and job[0]=="test":
                analyses.append(dict(key=job[1:],analysis=body))
                for run in body["repeats"]:
                    for metric,value in run["metrics"].items():
                        writer.writerow([*job[1:],run["method"],run["config"],run["seed"],"final/"+metric,value])
                continue
            if job[0] == "test":
                runs=body.get("repeats", [])
                if "metrics" in body:
                    runs=[dict(seed=body.get("prediction",{}).get("seed"),metrics=body["metrics"])]
                for run in runs:
                    for metric, value in run["metrics"].items():
                        if type(value) in (float, int) or value is None:
                            writer.writerow([*job[1:], body["config"], run["seed"], metric, value])
                        elif metric.endswith("_interval") and type(value) is list and len(value)==2:
                            for end,limit in zip(("lower","upper"),value):
                                writer.writerow([*job[1:],body["config"],run["seed"],metric+"_"+end,limit])
            if job[0] == "analysis":
                analyses.append(dict(key=job[1:], analysis=body))
            if job[0] == "report":
                archive.writestr("report.json", encode(body))
        archive.writestr("metrics.csv", output.getvalue().encode("utf-8-sig"))
        archive.writestr("analysis.json", encode(analyses))
        archive.writestr("configurations.json", encode([[list(k), list(v.items())] for k,v in grids.items()]))
