"""Transactional real-data scheduler. Single writer, per-cell commits; a stopped run never implies success."""

import argparse, contextlib, collections, csv, datetime, hashlib, io, json, os, platform, sqlite3, sys, threading, uuid, zipfile, traceback
from pathlib import Path
from boot import EXT, HERE, read, sha, now, need
from mag_lock import lock_nowait
from store import Rejected
import numpy as np
from measure import measure, array_id
from adapters import required, inspect_inputs, convert, NAMES
import samples, fetch_data, real_inputs
from net_issue1 import Network


def js(x):
    return json.dumps(
        x, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def digest(x):
    return hashlib.sha256(js(x).encode()).hexdigest()


def safe_error(e):
    if (
        isinstance(
            e,
            (RuntimeError, FileNotFoundError, ValueError, KeyError, fetch_data.Invalid),
        )
        and getattr(e, "errno", None) is None
    ):
        text = str(e).replace("\n", " ")[:132]
        if "://" not in text and "\\" not in text and "/" not in text:
            return type(e).__name__ + " " + text
    return type(e).__name__ + " " + str(getattr(e, "errno", ""))


def arrhash(data):
    return {
        k: [
            a.dtype.str,
            list(a.shape),
            hashlib.sha256(a.tobytes(order="C")).hexdigest(),
        ]
        for k, a in data.items()
    }


Suspended = fetch_data.Suspended

def compatible_release(old, current):
    # This file lives outside extension.json to avoid hashing itself recursively.
    # A new build requires an explicit review of the EXACT old and new manifests.
    path = EXT / "resume_compat.json"
    if not path.is_file() or path.is_symlink():
        return False
    expected = read(path)
    if expected.get("to") != current["code"]:
        return False
    approved = {
        "d95ed3ec4722806ded4f12f427d2d67eabda32333dc9f61b79b162ef7ce81e02",
        "d697f9d03b3f5768286b424150364e502a474e76e12c8eb403451413fe23b913",
        "56eab697bf02c852021b7021c8ff8fdfe9378d5cb9a8508c073507817f3e1335",
        "e7fd41af2896075a15765c08d3bd8cf2293a27ff1f376de6b9aa87bcc61dd911",
        "2a86fb98d0ebfeceeca48addad7528c3eeb41ba6b219d3fbdab586fb8e21268f",
        "74a2071506109509f094f8dc8d624595af5c0d28255da3e29ddd5d7e7c54dfe4",
        "570e86ceb78feef7be0082b4c7b91ff82ff2d63d8263adc5d3419ce61df8f928",
        "a51ad5b9a375485e6ccfb876758aa1d8c0a1e0706d209bf27595ac64caf0454b",
        "725a245dc1f341fe426cf22f010d20edcf235995e405216007e752bc4db46ec4",
        "4c38027ee0c42d6b4b2d886ea815bd85339fa97ad431ace6a7015d43f42f0265",
        "42a93c6cb86d24b98a797929b29167529fec2c139364a0c281d627a55b5f9487",
        "63eadbfa93b1e226fb375acdbf4c2e97caf4d96e05f1cd1e90352e6cf49cdf71",
        "603e02217f86a2c33a1dd50fd424118ae5521366ed5b3660038477c42cbebcf5",
        "ca6c58c1cdabbf98ee0b92320b9207385839535cbae44f5c2abc75cfb30ba394",
    }
    for code in expected["from"]:
        if code in approved:
            prior = dict(current, code=code)
            if old["signature"] == digest(prior) and old["env"] == js(prior):
                return True
    return False


ACTIVE = ("RUNNING", "STOPPING", "PAUSING")


class Real:
    def __init__(self, root, state, jobs, versions):
        self.home = root
        self.jobs = jobs
        self.path = state / "real.sqlite3"
        self.scope = read(root / "checked/scope.json")
        self.tiers = read(root / "checked/tiers.json")
        self.rows = list(self.scope["cells"])
        self.registry = read(root / "checked/inputs.json")
        # Record the effective location used by fetch_data, preserving the original integrity registry.
        import pinned_crit
        self.registry["files"]["CRIT.zip"]["url"]=pinned_crit.URL
        self.refs = read(root / "audit/npz_arrays.json")
        self.sources = read(root / "scripts/manual_sources.json")
        self.version = dict(
            python=sys.version.split()[0],
            platform=platform.system(),
            machine=platform.machine(),
            code=sha(HERE / "extension.json"),
            versions=versions,
            engine="MAG_REAL_2",
            scope=sha(root / "checked/scope.json"),
        )
        self.sig = digest(self.version)
        self.guard = threading.RLock()
        self.worker = None
        self.closing = False
        self.log = None
        self.stage = ""
        self.current = ""
        self.rid = None
        self.home.joinpath("logs").mkdir(exist_ok=True)
        need(
            len(self.rows)
            == len(set((r["dataset"], r["task"], r["method"]) for r in self.rows))
            == 538,
            "KEYS",
        )
        need(
            set(r["method"] for r in self.rows) == set(self.tiers)
            and len(self.tiers) == 122,
            "METHODS",
        )
        for p,(label,names,task,methods) in real_inputs.EXTRA.items():
            need(p not in self.scope["dataset_profiles"] and task in self.scope["blocks"],"EXTRA_PROFILE")
            self.scope["dataset_profiles"][p]={"label":"Доп. · "+label}
            self.rows.extend(dict(dataset=p,task=task,method=m) for m in methods)
        need(len(self.rows)==557 and len(set(c["method"] for c in self.rows[538:]))==19,"EXTRA_COVERAGE")
        with self.db() as db:
            db.executescript("""PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS series(id TEXT PRIMARY KEY, created TEXT, status TEXT, signature TEXT, env TEXT, reason TEXT, settings TEXT, log TEXT);
            CREATE TABLE IF NOT EXISTS cells(run TEXT, num INTEGER, profile TEXT, task TEXT, method TEXT, tier TEXT, status TEXT, detail TEXT, input TEXT, result TEXT, checksum TEXT, tries INTEGER DEFAULT 0, PRIMARY KEY(run,num),UNIQUE(run,profile,task,method));
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,run TEXT,stamp TEXT,what TEXT,detail TEXT);""")
            for r in db.execute(
                "SELECT id FROM series WHERE status IN ('RUNNING','PAUSING','STOPPING')"
            ).fetchall():
                self.mark(
                    db,
                    r[0],
                    "INTERRUPTED",
                    "Сервер перезапущен. Продолжите сохранённую серию.",
                )

    @contextlib.contextmanager
    def db(self):
        with contextlib.closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN")
            with db:
                yield db

    def emit(self, *parts):
        s = " ".join(map(str, parts))
        print(s, flush=True)
        if self.log:
            print(s, file=self.log, flush=True)

    def mark(self, db, rid, s, note=""):
        db.execute("UPDATE series SET status=?,reason=? WHERE id=?", (s, note, rid))
        db.execute(
            "INSERT INTO events(run,stamp,what,detail) VALUES (?,?,?,?)",
            (rid, now(), s, note),
        )

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def act(self, x):
        with self.guard:
            if self.closing or not isinstance(x, dict):
                raise Rejected("Сервер завершает работу.")
            op = x.get("action")
            x = x.copy()
            if "extra52" in x and (op not in ("start","resume") or type(x["extra52"]) is not bool or "online" not in x):
                raise Rejected("Проверьте параметры источников.")
            extra52 = x.pop("extra52", False)
            rid = x.get("id")
            if op not in ("start", "pause", "stop", "resume"):
                raise Rejected("Недопустимая команда.")
            if op == "start":
                if set(x) != {"action", "online", "doh"} or any(
                    type(x[k]) != bool for k in ("online", "doh")
                ):
                    raise Rejected("Проверьте параметры сети.")
                rid = uuid.uuid4().hex[:16]
            elif op == "resume" and set(x) == {"action","id","online","doh"}:
                if not isinstance(rid,str) or any(type(x[k]) != bool for k in ("online","doh")):
                    raise Rejected("Проверьте параметры сети.")
            elif set(x) != {"action", "id"} or not isinstance(rid, str):
                raise Rejected("Проверьте номер серии.")
            if op in ("stop", "pause"):
                with self.db() as db:
                    row = db.execute(
                        "SELECT status FROM series WHERE id=?", (rid,)
                    ).fetchone()
                    if not row or row[0] != "RUNNING" or rid != self.rid:
                        raise Rejected("Серия уже приостановлена или завершена.")
                    self.mark(db, rid, "PAUSING" if op == "pause" else "STOPPING")
                return dict(id=rid)
            if self.busy() or self.jobs.snapshot()["running"]:
                raise Rejected("Дождитесь завершения активной операции.")
            if extra52 and x.get("online"):
                x["extra52"] = True
            label = (
                "real_"
                + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
                + uuid.uuid4().hex[:9]
            )
            with self.db() as db:
                if op == "start":
                    db.execute(
                        "INSERT INTO series VALUES(?,?,?,?,?,?,?,?)",
                        (
                            rid,
                            now(),
                            "NEW",
                            self.sig,
                            js(self.version),
                            "",
                            js(x),
                            label + ".log",
                        ),
                    )
                    db.executemany(
                        "INSERT INTO cells(run,num,profile,task,method,tier,status,detail,input,result,checksum) VALUES(?,?,?,?,?,?,'WAIT','','','','')",
                        [
                            (
                                rid,
                                n,
                                c["dataset"],
                                c["task"],
                                c["method"],
                                self.tiers[c["method"]],
                            )
                            for n, c in enumerate(self.rows, 1)
                        ],
                    )
                else:
                    old = db.execute(
                        "SELECT * FROM series WHERE id=?", (rid,)
                    ).fetchone()
                    if not old or old["status"] == "DONE" or old["status"] in ACTIVE:
                        raise Rejected("Выберите незавершённую серию.")
                    upgrade = old["signature"] != self.sig
                    if (upgrade and not compatible_release(old, self.version)) or (
                        not upgrade and old["env"] != js(self.version)
                    ):
                        raise Rejected(
                            "Сменились код или среда. Создайте отдельную серию."
                        )
                    saved = db.execute(
                        "SELECT * FROM cells WHERE run=? ORDER BY num", (rid,)
                    ).fetchall()
                    if len(saved) != len(self.rows):
                        raise Rejected("Нарушена целостность очереди.")
                    for i, (r, src) in enumerate(zip(saved, self.rows), 1):
                        if (r["num"], r["profile"], r["task"], r["method"]) != (
                            i,
                            src["dataset"],
                            src["task"],
                            src["method"],
                        ):
                            raise Rejected("Ключи очереди изменены.")
                        if r["tier"] != self.tiers[r["method"]] or r["status"] not in ("WAIT","BLOCKED","ERROR","OK"):
                            raise Rejected("Нарушена целостность шага " + str(i))
                        if r["status"] == "OK" and r["checksum"] != digest(
                            [rid, i, r["input"], r["result"]]
                        ):
                            raise Rejected("Повреждён результат шага " + str(i))
                    db.execute(
                        "UPDATE cells SET status='WAIT',detail='' WHERE run=? AND status IN ('ERROR','BLOCKED')",
                        (rid,),
                    )
                    opts = json.loads(old["settings"])
                    if "online" in x:
                        opts.update(online=x["online"], doh=x["online"] and x["doh"])
                    opts.pop("extra52", None)
                    if x.get("extra52"):
                        opts["extra52"] = True
                    if upgrade:
                        db.execute("INSERT INTO events(run,stamp,what,detail) VALUES(?,?,?,?)",
                                   (rid,now(),"TRANSPORT_UPGRADE",js(dict(
                                       before=json.loads(old["env"]),after=self.version,
                                       previous_signature=old["signature"],signature=self.sig,
                                       kept=sum(r["status"]=="OK" for r in saved)))))
                    if js(opts) != old["settings"]:
                        db.execute("INSERT INTO events(run,stamp,what,detail) VALUES(?,?,?,?)",
                                   (rid,now(),"NETWORK_OPTIONS",js(opts)))
                    db.execute(
                        "UPDATE series SET log=?,signature=?,env=?,settings=? WHERE id=?",
                        (label + ".log", self.sig, js(self.version), js(opts), rid)
                    )
                    x = opts
                self.mark(db, rid, "RUNNING", label)
            self.stage = "Проверка входов"
            self.rid = rid
            self.worker = threading.Thread(
                target=self.process, args=(rid, label, x), daemon=False
            )
            self.worker.start()
            return dict(id=rid)

    def checkpoint(self, rid):
        with self.guard, self.db() as db:
            s = db.execute("SELECT status FROM series WHERE id=?", (rid,)).fetchone()[0]
            if s != "RUNNING" or self.closing:
                raise Suspended()

    def fetch(self, rid, job, options, todo):
        import mag_data as mag

        m = mag.Manager(
            argparse.Namespace(
                offline=not options["online"], files_only=True, probe=False, cache=[]
            ),
            self.emit,
            job,
        )
        net = Network(fetch_data, self.emit, options["doh"])
        fetch_data.connect = net.connect
        m.local.insert(0, self.home / "data/manual_15")
        m.transfer = net.transfer

        def progress(name, pos, size):
            self.checkpoint(rid)
            self.stage = (
                f"{name} · {pos * 100 // size} %"
                if isinstance(pos, int)
                else name + " · " + str(size)
            )
            if isinstance(pos, int):
                self.emit("DATA", name, pos, size)
            else:
                self.emit("TRANSFER", name, pos, size)

        m.progress = progress
        # The existing loader checks disk, SHA-256, range replies and the member hashes of repacked sources.
        ps = {r["profile"] for r in todo}
        names = {n for p in ps for n in self.registry["profiles"].get(p, [])}
        extra_names={n for p in ps if p in real_inputs.EXTRA for n in real_inputs.EXTRA[p][1]}
        names.update(extra_names.intersection(self.registry["files"]))
        if len(todo) == len(self.rows):
            names = set(self.registry["files"])
        # Publish only complete-registry runs to the old data tab. A resumed subset keeps its own report.
        if len(names) < len(self.registry["files"]):
            m.status = m.out / "resume.json"
        else:
            m.publish("FILES")
        for n in sorted(names, key=lambda z: m.db["files"][z]["size"]):
            self.checkpoint(rid)
            self.stage = "Проверка файла " + n
            m.obtain(n)
            self.checkpoint(rid)
        m.publish(
            "REGISTRY_OK"
            if all(r.get("verified") for r in m.records.values())
            else "ERROR"
        )
        # Supplementary files have their own ledger. Never inflate the original 39 inputs.
        m.additional={}
        for name in sorted(extra_names.intersection(real_inputs.FILES)):
            self.checkpoint(rid)
            self.stage="Проверка файла "+name
            try:
                path,mode,scheme=net.transfer(name,dict(files=real_inputs.FILES,repack={}),
                    m.cache,m.local,options["online"],progress)
                m.additional[name]=(path,scheme)
                self.emit("EXTRA_INPUT",name,mode,scheme)
            except Suspended:
                raise
            except Exception as exc:
                reason=fetch_data.why(exc)
                m.additional[name]=(None,reason)
                self.emit("EXTRA_MISSING",name,reason)
        m.failed52 = {}
        if options.get("extra52") and options["online"]:
            import prepare52
            for p in sorted({r["profile"] for r in todo if required(r["profile"],r["method"])}):
                self.stage = "Дополнительный источник " + p
                self.checkpoint(rid)
                try:
                    raw = None
                    if p == "KS":
                        rec = m.records["KS.gz"]
                        need(rec["verified"], "KS_RAW")
                        raw = m.cache / rec["saved"]
                    mode = prepare52.prepare(self.home,p,net,raw,lambda:self.checkpoint(rid),self.emit)
                    self.emit("PROFILE52",p,mode)
                except Suspended:
                    raise
                except Exception as exc:
                    m.failed52[p] = safe_error(exc)
                    self.emit("PROFILE52",p,"FAILED",m.failed52[p])
        return m

    def prepare(self, p, loader):
        if p in real_inputs.EXTRA:
            raw=[]
            sources={}
            for name in real_inputs.EXTRA[p][1]:
                if name in real_inputs.FILES:
                    path,scheme=loader.additional[name]
                    if not path:
                        raise FileNotFoundError(name+" "+scheme)
                else:
                    row=loader.records[name]
                    if not row["verified"]:
                        raise FileNotFoundError(name+" "+row.get("error","missing"))
                    path=loader.cache/row["saved"]
                    scheme=row["scheme"]
                raw.append(path)
                sources[name]=scheme
            base=self.prepare("RD",loader)[0] if p=="RDG" else None
            return real_inputs.prepare(p,raw,base),raw,sources
        names = self.registry["profiles"].get(p, [])
        if not names:
            return None, [], {}
        bad = [
            n + " " + loader.records[n].get("error", "нет файла")
            for n in names
            if not loader.records[n]["verified"]
        ]
        if bad:
            raise FileNotFoundError(", ".join(bad))
        raw = [loader.cache / loader.records[n]["saved"] for n in names]
        a = loader.samples / (p + ".npz")
        base = None
        if a.is_file() and not a.is_symlink() and a.stat().st_size < 16000000:
            try:
                with np.load(a, allow_pickle=False) as pack:
                    old = dict(pack)
                if arrhash(old) == self.refs[p]:
                    base = old
            except Exception:
                pass
        if base is None:
            base = samples.make(p, raw)
            need(arrhash(base) == self.refs[p], "ARRAY_MISMATCH " + p)
            if not a.exists():
                tmp = loader.out / (p + ".npz")
                np.savez_compressed(tmp, **base)
                if not a.exists():
                    os.replace(tmp, a)
        loader.prepared[p] = "ARRAYS_OK"
        return base, raw, {n: loader.records[n]["scheme"] for n in names}

    def process(self, rid, label, options):
        state = "ERROR"
        note = ""
        logfile = self.home / "logs" / (label + ".log")
        try:
            self.log = logfile.open("x", encoding="utf-8")
            self.emit(
                "TASK=REAL START=" + now(), "ID=" + rid, "LOG=logs/" + label + ".log"
            )
            with (self.home / "logs/.mag_data.lock").open("a+b") as handle:
                lock_nowait(handle)
                with self.db() as db:
                    todo = db.execute(
                        "SELECT * FROM cells WHERE run=? AND status='WAIT' ORDER BY num",
                        (rid,),
                    ).fetchall()
                    pins = {
                        (r[0], r[1]): r[2]
                        for r in db.execute(
                            "SELECT profile,method,input FROM cells WHERE run=? AND status='OK'",
                            (rid,),
                        )
                    }
                by_profile = collections.defaultdict(list)
                for row in todo:
                    by_profile[row["profile"]].append(row)
                loader = self.fetch(rid, label + "_input", options, todo)
                for p, rows in by_profile.items():
                    self.stage = "Подготовка " + p
                    self.checkpoint(rid)
                    packs = {}
                    failure = ""
                    try:
                        base, raw, sources = self.prepare(p, loader)
                    except Exception as e:
                        failure = safe_error(e)
                    for r in rows:
                        self.checkpoint(rid)
                        t, m, idx = r["task"], r["method"], r["num"]
                        self.stage = "Расчёт"
                        self.current = " · ".join([p, t, m])
                        status = "BLOCKED"
                        reason = failure
                        result = ""
                        pin = ""
                        files = tuple(required(p, m))
                        folder = self.home / "data/manual" / p
                        if files and not any((folder / n).exists() for n in NAMES[p]):
                            folder = self.home / "data/verified52" / p
                        if not reason and files not in packs:
                            try:
                                if files and p in loader.failed52:
                                    raise RuntimeError(loader.failed52[p])
                                manual = inspect_inputs(folder, files)
                                data = convert(p, folder, raw, base, m)
                                pin = digest([p, array_id(data), manual])
                                frozen = [
                                    v
                                    for (k, name), v in pins.items()
                                    if k == p and tuple(required(p, name)) == files
                                ]
                                need(
                                    all(v == pin for v in frozen),
                                    "CHANGED_INPUT_NEW_SERIES",
                                )
                                packs[files] = (data, pin, manual, "")
                            except Exception as e:
                                packs[files] = (None, "", {}, safe_error(e))
                        if not reason:
                            data, pin, manual, reason = packs[files]
                        if not reason:
                            try:
                                outcome = measure(p, t, m, data)
                                origin = sources
                                if files and folder == self.home / "data/verified52" / p:
                                    origin = dict(sources, verified52=p)
                                outcome.update(source_check=origin, manual_sha=manual)
                                result = js(outcome)
                                status = "OK"
                            except Exception as e:
                                status = "ERROR"
                                reason = safe_error(e)
                                self.emit(
                                    "FAILED_CALL",
                                    idx,
                                    reason,
                                    ",".join(
                                        Path(z.filename).name + "@" + str(z.lineno)
                                        for z in traceback.extract_tb(e.__traceback__)[
                                            -5:
                                        ]
                                    ),
                                )
                        with self.guard, self.db() as db:
                            rc = db.execute(
                                """UPDATE cells SET status=?,detail=?,input=?,result=?,checksum=?,tries=tries+1
                             WHERE run=? AND num=? AND status='WAIT'""",
                                (
                                    status,
                                    reason,
                                    pin,
                                    result,
                                    digest([rid, idx, pin, result]),
                                    rid,
                                    idx,
                                ),
                            )
                            need(rc.rowcount == 1, "CELL_WRITE")
                            db.execute(
                                "INSERT INTO events(run,stamp,what,detail) VALUES(?,?,?,?)",
                                (
                                    rid,
                                    now(),
                                    status,
                                    str(idx) + " " + self.current + " " + reason,
                                ),
                            )
                        self.emit("CELL", idx, p, t, m, status, reason)
                    self.current = ""
                loader.publish(
                    "REGISTRY_OK"
                    if all(r.get("verified") for r in loader.records.values())
                    else "ERROR"
                )
                with self.db() as db:
                    ok = db.execute(
                        "SELECT count(*) FROM cells WHERE run=? AND status='OK'", (rid,)
                    ).fetchone()[0]
                state = "DONE" if ok == len(self.rows) else "PARTIAL"
        except Suspended:
            state = "STOPPED"
        except Exception as e:
            note = safe_error(e)
            self.emit(
                "ERROR",
                note,
                ",".join(
                    Path(z.filename).name + "@" + str(z.lineno)
                    for z in traceback.extract_tb(e.__traceback__)[-6:]
                ),
            )
        finally:
            with self.guard, self.db() as db:
                old = db.execute(
                    "SELECT status FROM series WHERE id=?", (rid,)
                ).fetchone()[0]
                if state == "STOPPED" and old == "PAUSING":
                    state = "PAUSED"
                self.mark(db, rid, state, note)
                self.stage = ""
                self.current = ""
                self.emit(
                    "END=" + now(),
                    "STATUS=" + state,
                    "EXIT="
                    + str(
                        {"DONE": 0, "PARTIAL": 2, "PAUSED": 0, "STOPPED": 0}.get(
                            state, 1
                        )
                    ),
                )
                if self.log:
                    self.log.close()
                self.log = None

    def snapshot(self, rid=None, full=False):
        with self.db() as db:
            history = [
                dict(r)
                for r in db.execute(
                    "SELECT id,status,created FROM series ORDER BY rowid DESC"
                )
            ]
            rid = rid or (history[0]["id"] if history else "")
            row = db.execute("SELECT * FROM series WHERE id=?", (rid,)).fetchone()
            cells = []
            events = []
            if row:
                for r in db.execute(
                    "SELECT * FROM cells WHERE run=? ORDER BY num", (rid,)
                ):
                    d = dict(r)
                    if d["status"] == "OK" and d["checksum"] != digest(
                        [rid, d["num"], d["input"], d["result"]]
                    ):
                        raise Rejected(
                            "Нарушена контрольная сумма шага " + str(d["num"])
                        )
                    value = json.loads(d.pop("result") or "{}")
                    if not full:
                        for k in ("input", "checksum", "run"):
                            d.pop(k, None)
                        value = {
                            k: v
                            for k, v in value.items()
                            if k
                            in (
                                "ms",
                                "ndcg10",
                                "recall10",
                                "hr10",
                                "n",
                                "rmse",
                                "mae",
                                "split",
                                "queries",
                            )
                        }
                    cells.append({**d, **value})
                if full:
                    events = [
                        dict(q)
                        for q in db.execute(
                            "SELECT * FROM events WHERE run=? ORDER BY seq", (rid,)
                        )
                    ]
            elif rid:
                raise Rejected("Неизвестная серия.")
            else:
                cells = [
                    dict(
                        num=i,
                        task=c["task"],
                        profile=c["dataset"],
                        method=c["method"],
                        tier=self.tiers[c["method"]],
                        status="WAIT",
                        detail="",
                    )
                    for i, c in enumerate(self.rows, 1)
                ]
        for c in cells:
            c["track"]="EXTRA" if c["profile"] in real_inputs.EXTRA else "V2"
        return dict(
            run=dict(row) if row else None,
            history=history,
            cells=cells,
            events=events,
            stage=self.stage,
            current=self.current,
            busy=self.busy(),
            env=json.loads(row["env"]) if row else self.version,
            labels={p: v["label"] for p, v in self.scope["dataset_profiles"].items()},
            tasks={t: v["label"] for t, v in self.scope["blocks"].items()},
            sources=self.sources,
            required=NAMES,
        )

    def export(self, rid):
        x = self.snapshot(rid, True)
        if not x["run"]:
            raise Rejected("Сначала запустите серию.")
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            from summary_real import add

            add(z, x)
            z.writestr(
                "sources.json", js({"registry": self.registry,
                                    "alternate_sources":{n:fetch_data.alternate(meta)
                                        for n,meta in self.registry["files"].items() if fetch_data.alternate(meta)},"supplementary_files":real_inputs.FILES,"supplementary_profiles":real_inputs.EXTRA,"signature": x["run"]["signature"]})
            )
            z.writestr(
                "run.json",
                js({k: v for k, v in x.items() if k not in ("cells", "events")}),
            )
            z.writestr("SOURCES52.md", (EXT / "SOURCES52.md").read_bytes())
            z.writestr("sources52.json", (HERE/"sources52.json").read_bytes())
            z.writestr("cells.json", js(x["cells"]))
            z.writestr("events.jsonl", "".join(js(r) + "\n" for r in x["events"]))
            for name, rows in [
                ("cells", x["cells"]),
                ("matrix_v2", [r for r in x["cells"] if r["track"]=="V2"]),
                ("supplementary", [r for r in x["cells"] if r["track"]=="EXTRA"]),
                ("missing", [r for r in x["cells"] if r["status"] != "OK"]),
            ]:
                buf = io.StringIO()
                w = csv.writer(buf)
                cols = "num track profile task method tier status detail tries ms split n ndcg10 recall10 hr10 rmse mae queries input scores checksum".split()
                w.writerow(cols)
                for r in rows:
                    w.writerow([r.get(k, "") for k in cols])
                z.writestr(name + ".csv", buf.getvalue().encode("utf-8-sig"))
            z.writestr("README_RU.txt", (EXT / "PROTOCOL_RU.md").read_bytes())
        return out.getvalue()

    def close(self):
        self.closing = True
        if self.worker:
            self.worker.join()
