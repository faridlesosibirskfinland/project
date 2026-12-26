"""Resumable read-only input verification. Never runs a recommendation or grants admission."""

import re, json, threading, uuid, os, hashlib
from pathlib import Path
from boot import now, read, need
from adapters import required, NAMES
from store import Rejected
from fetch_data import verified, alternate


class Preflight:
    def __init__(self, root, state, plan):
        self.root = root
        self.path = state / "vkr_inputs.json"
        self.lock = threading.RLock()
        self.thread = None
        self.stop = threading.Event()
        self.keys = [x[1:] for x in plan if x[0] == "test"]
        self.meta = read(root / "checked/inputs.json")
        self.record = dict(state="IDLE", id="", files={}, cells=[], total=0)
        if self.path.is_file():
            try:
                data = read(self.path)
                need(data["sha"] == self.seal(data["record"]), "INVALID")
                self.record = data["record"]
                if self.record["state"] in ("RUNNING", "STOPPING"):
                    self.record["state"] = "INTERRUPTED"
            except Exception:
                self.record["state"] = "INVALID"

    def seal(self, o):
        return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8") as f:
            json.dump(dict(record=self.record, sha=self.seal(self.record)), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def busy(self):
        return self.thread and self.thread.is_alive()

    def snapshot(self):
        with self.lock:
            d = self.record
            return dict(
                state=d["state"],
                id=d["id"],
                done=len(d["files"]),
                total=d["total"],
                ok=sum(c["inputs_ok"] for c in d["cells"]),
                error=d.get("error", ""),
            )

    def export(self):
        with self.lock:
            return json.dumps(self.record, ensure_ascii=False, indent=2)

    def inventory(self):
        files = {}
        groups = []
        for t, p, m in self.keys:
            group = []
            for n in self.meta["profiles"].get(p, []):
                rel = "data/mag_verified_cache/" + n
                meta = self.meta["files"][n]
                files[rel] = (meta["size"], meta["sha"], "REGISTERED")
                group.append(rel)
            extra = required(p, m)
            if extra:
                folder = "data/manual/" + p
                if not any((self.root / folder / n).exists() for n in NAMES[p]):
                    folder = "data/verified52/" + p
                manifest = self.root / folder / "SHA256SUMS"
                pins = {}
                if (
                    manifest.is_file()
                    and not manifest.is_symlink()
                    and manifest.stat().st_size < 100000
                ):
                    try:
                        for line in manifest.read_text(
                            encoding="utf-8-sig"
                        ).splitlines():
                            if line.strip():
                                if not re.fullmatch(r"[0-9a-f]{64}  [^/\\]+", line):
                                    raise ValueError()
                                h, n = line.split(maxsplit=1)
                                if n.lstrip("*") in pins:
                                    raise ValueError()
                                pins[n.lstrip("*")] = h.lower()
                    except (UnicodeError, ValueError):
                        pins = {}
                for n in extra:
                    rel = folder + "/" + n
                    files[rel] = (None, pins.get(n), "LOCAL_MANIFEST")
                    group.append(rel)
            need(group, "EMPTY_PROFILE")
            groups.append(([t, p, m], group))
        return files, groups

    def command(self, op, rid):
        with self.lock:
            if rid != self.record["id"]:
                raise Rejected("Обновите статус проверки")
            if op == "stop" and self.busy():
                self.record["state"] = "STOPPING"
                self.stop.set()
                return self.snapshot()
            if self.busy():
                raise Rejected("Идёт проверка")
            if op == "start":
                self.record = dict(
                    state="RUNNING",
                    id=uuid.uuid4().hex,
                    files={},
                    cells=[],
                    total=0,
                    started=now(),
                    purpose="INPUT_INTEGRITY_ONLY",
                )
            elif op == "resume" and self.record["state"] in (
                "STOPPED",
                "INTERRUPTED",
                "ERROR",
            ):
                self.record.update(state="RUNNING", error="", cells=[])
            else:
                raise Rejected("Недопустимая команда проверки")
            self.stop.clear()
            self.save()
            self.thread = threading.Thread(target=self.process)
            self.thread.start()
            return self.snapshot()

    def stamp(self, path):
        s = path.stat()
        return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]

    def process(self):
        state = "ERROR"
        d = self.record
        print("INPUT_CHECK", d["id"], now(), flush=True)
        try:
            files, groups = self.inventory()
            with self.lock:
                old = d["files"]
                d.update(files={}, total=len(files))
            for name, (size, pin, source) in sorted(files.items()):
                if self.stop.is_set():
                    raise InterruptedError
                path = self.root / name
                item = dict(source=source, expected=pin, status="MISSING")
                try:
                    if (
                        path.is_file()
                        and not path.is_symlink()
                        and path.resolve().is_relative_to(self.root.resolve())
                    ):
                        stamp = self.stamp(path)
                        item.update(stamp=stamp)
                        if not pin or stamp[0] == 0:
                            item.update(status="NO_CHECKSUM")
                        elif size is not None and stamp[0] != size:
                            item.update(status="SIZE")
                        elif (
                            old.get(name, {}).get("stamp") == stamp
                            and old[name].get("sha256") == pin
                            and old[name].get("status") == "OK"
                        ):
                            item.update(sha256=pin, status="OK", reused=True)
                        else:
                            h = hashlib.sha256()
                            with path.open("rb") as f:
                                while buf := f.read(1048576):
                                    if self.stop.is_set():
                                        raise InterruptedError
                                    h.update(buf)
                            item.update(
                                sha256=h.hexdigest(),
                                status="OK"
                                if h.hexdigest() == pin and self.stamp(path) == stamp
                                else "HASH_OR_CHANGED",
                            )
                except InterruptedError:
                    raise
                except OSError:
                    item.update(status="READ_ERROR")
                if source == "REGISTERED" and item["status"] != "OK":
                    meta = self.meta["files"][path.name]
                    members = self.meta["repack"].get(path.name)
                    candidates = [path] if members or alternate(meta) else []
                    if members:
                        candidates.extend(
                            sorted(path.parent.glob("open_" + path.stem + "_*.zip"))
                        )
                    for candidate in candidates:
                        if self.stop.is_set():
                            raise InterruptedError
                        if (
                            not candidate.is_file()
                            or candidate.is_symlink()
                            or not candidate.resolve().is_relative_to(
                                self.root.resolve()
                            )
                        ):
                            continue
                        before = self.stamp(candidate)
                        mode = verified(candidate, meta, members)
                        if mode and before == self.stamp(candidate):
                            item = dict(
                                source=mode,
                                status="OK",
                                stamp=before,
                                actual=candidate.name,
                                expected=pin,
                            )
                            break
                with self.lock:
                    d["files"][name] = item
                    self.save()
            with self.lock:
                if self.stop.is_set():
                    raise InterruptedError
                for name, row in d["files"].items():
                    if (
                        row["status"] == "OK"
                        and self.stamp(
                            (self.root / name).with_name(
                                row.get("actual", Path(name).name)
                            )
                        )
                        != row["stamp"]
                    ):
                        row["status"] = "CHANGED"
                for key, names in groups:
                    missing = [n for n in names if d["files"][n]["status"] != "OK"]
                    d["cells"].append(
                        dict(key=key, inputs_ok=not missing, blocked=missing)
                    )
                state = "DONE" if all(c["inputs_ok"] for c in d["cells"]) else "PARTIAL"
        except InterruptedError:
            state = "STOPPED"
        except Exception as exc:
            d["error"] = type(exc).__name__
        finally:
            with self.lock:
                d.update(state=state, updated=now())
                self.save()
                print("INPUT_END", now(), self.snapshot(), flush=True)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
