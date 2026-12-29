"""Full, immutable sources, distinct from engineering inputs and experiment results."""

import hashlib, os, json, shutil, threading, uuid, zipfile, tarfile, codecs, csv
from pathlib import Path
from boot import need, now, read, HERE
from store import Rejected
from preflight_core import Preflight
import fetch_data
from net_issue1 import Network

CHUNK = 1024**2


def interrupted(stop):
    if stop():
        raise InterruptedError


def fingerprint(path, stop, progress):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            interrupted(stop)
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
            progress(f.tell())
    return h.hexdigest()


def acquire(root, meta, net, stop, progress):
    folder = root / "data/full"
    folder.mkdir(exist_ok=True, parents=True)
    need(
        not folder.is_symlink() and folder.resolve().is_relative_to(root.resolve()),
        "UNSAFE_CACHE",
    )
    final = folder / meta["file"]
    partial = folder / (final.name + ".part")
    for f in (final, partial):
        need(not f.is_symlink(), "UNSAFE_FILE")
    if final.exists():
        return final
    if meta["file"] == "KS.gz":
        existing = root / "data/mag_verified_cache/KS.gz"
        if (
            existing.is_file()
            and not existing.is_symlink()
            and existing.resolve().is_relative_to(root.resolve())
        ):
            return existing
    need(net is not None, "LOCAL_SOURCE_MISSING")
    need(meta["file"] != "MP.zip", "MPD_LICENSED_LOCAL_SOURCE_REQUIRED")
    size = meta["size"]
    start = partial.stat().st_size if partial.exists() else 0
    need(start <= size, "PART_SIZE")
    need(shutil.disk_usage(folder).free > size - start + 64 * CHUNK, "DISK_SPACE")
    interrupted(stop)
    if start < size:
        with net.connect(meta["url"], start, False) as response:
            if response.status == 206:
                need(
                    response.headers.get("Content-Range")
                    == f"bytes {start}-{size - 1}/{size}",
                    "BAD_RANGE",
                )
            else:
                need(response.status == 200, "HTTP_STATUS")
                start = 0
            length = response.headers.get("Content-Length")
            need(length is None or int(length) == size - start, "HTTP_SIZE")
            with partial.open("ab" if start else "wb") as f:
                while True:
                    interrupted(stop)
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    need(f.tell() + len(chunk) <= size, "HTTP_OVERFLOW")
                    f.write(chunk)
                    progress(f.tell())
                f.flush()
                os.fsync(f.fileno())
    need(partial.stat().st_size == size, "INCOMPLETE")
    return partial


def validate(root, meta, net, stop, update):
    path = acquire(root, meta, net, stop, lambda n: update("DOWNLOAD", n))
    need(path.stat().st_size == meta["size"], "BAD_SIZE")
    update("SHA256", 0)
    initial = path.stat()
    if fingerprint(path, stop, lambda n: update("SHA256", n)) != meta["sha"]:
        if path.name.endswith(".part"):
            path.rename(path.with_suffix(".invalid-" + uuid.uuid4().hex))
        raise RuntimeError("BAD_SHA256")
    need(initial.st_mtime_ns == path.stat().st_mtime_ns, "CHANGED")
    if path.name.endswith(".part"):
        final = path.with_suffix("")
        need(not final.exists(), "CACHE_CONFLICT")
        path.rename(final)
        path = final
    return path


def streams(path, p, stop):
    """Yield one bounded stream at a time. Consume before advancing."""
    if p in ("CR", "KS"):
        with tarfile.open(path, "r|gz", bufsize=CHUNK) as z:
            found = set()
            for member in z:
                interrupted(stop)
                n = member.name.rsplit("/", 1)[-1]
                if not member.isfile():
                    continue
                if p == "CR" and n != "train.txt":
                    continue
                if p == "KS" and not (n.startswith("log_") and n.endswith(".csv")):
                    continue
                need(n not in found, "DUPLICATE_MEMBER")
                found.add(n)
                with z.extractfile(member) as f:
                    yield n, f
            need(
                found
                == (
                    {"train.txt"}
                    if p == "CR"
                    else {
                        "log_standard_4_08_to_4_21_pure.csv",
                        "log_standard_4_22_to_5_08_pure.csv",
                        "log_random_4_22_to_5_08_pure.csv",
                    }
                ),
                "MISSING_LOG",
            )
    else:
        with zipfile.ZipFile(path) as z:
            names = {
                "IC": [
                    "orders.csv",
                    "order_products__prior.csv",
                    "order_products__train.csv",
                    "products.csv",
                    "aisles.csv",
                    "departments.csv",
                ],
                "AV": ["train"],
            }.get(p)
            if p == "MP":
                names = [
                    f"data/mpd.slice.{i}-{i + 999}.json"
                    for i in range(0, 1000000, 1000)
                ]
            need(
                names
                and len(z.namelist()) == len(set(z.namelist()))
                and set(names) <= set(z.namelist()),
                "MISSING_MEMBER",
            )
            for n in names:
                interrupted(stop)
                with z.open(n) as f:
                    yield n, f


def full_rows(path, p, stop):
    for name, f in streams(path, p, stop):
        if p == "MP":
            doc = json.load(f)
            start = int(name.split(".")[2].split("-")[0])
            need(
                len(doc["playlists"]) == 1000
                and {a["pid"] for a in doc["playlists"]}
                == set(range(start, start + 1000)),
                "PLAYLIST_RANGE",
            )
            for a in doc["playlists"]:
                interrupted(stop)
                need(a["num_tracks"] == len(a["tracks"]), "TRACK_COUNT")
                yield name, a
        else:
            text = codecs.iterdecode(f, "utf-8-sig")
            if p in ("AV", "CR"):
                reader = csv.reader(
                    text, delimiter="," if p == "AV" else "\t", quoting=csv.QUOTE_NONE
                )
                if p == "AV":
                    need(next(reader)[:3] == ["id", "click", "hour"], "HEADER")
            else:
                reader = csv.DictReader(text)
            for i, r in enumerate(reader):
                if i % 4096 == 0:
                    interrupted(stop)
                if p in ("AV", "CR"):
                    if p == "AV":
                        r = r[1:]
                    need(
                        len(r) == (23 if p == "AV" else 40) and r[0] in ("0", "1"),
                        "CTR_ROW",
                    )
                if p=="AV":
                    need(len(r[1])==8 and r[1].isascii() and r[1].isdigit() and
                         141021<=int(r[1][:6])<=141030 and int(r[1][6:])<24, "AV_ABSOLUTE_HOUR")
                yield name, r


class FullInputs(Preflight):
    def __init__(self, root, state, plan):
        self.root = root
        self.path = state / "vkr_full.json"
        self.lock = threading.RLock()
        self.thread = None
        self.stop = threading.Event()
        self.sources = read(HERE / "full_sources.json")
        self.keys = [x[1:] for x in plan if x[0] == "test" and x[2] in self.sources]
        need(
            len(self.keys) == 35 and len(set(map(tuple, self.keys))) == 35, "FULL_SCOPE"
        )
        self.signature = self.seal([self.sources, self.keys])
        self.record = dict(state="IDLE", id="", files={}, cells=[], total=5)
        if self.path.is_file():
            try:
                data = read(self.path)
                need(
                    data["sha"] == self.seal(data["record"])
                    and data["record"]["signature"] == self.signature,
                    "INVALID",
                )
                self.record = data["record"]
                if self.record["state"] in ("RUNNING", "STOPPING"):
                    self.record["state"] = "INTERRUPTED"
            except Exception:
                self.record["state"] = "INVALID"

    def snapshot(self):
        with self.lock:
            d = self.record
            return dict(
                state=d["state"],
                id=d["id"],
                files={p: r["status"] for p, r in d["files"].items()},
                profile=d.get("profile", ""),
                phase=d.get("phase", ""),
                size=d.get("size", 0),
                current=d.get("current", 0),
                ok=sum(c["inputs_ok"] for c in d["cells"]),
                error=d.get("error", ""),
            )

    def command(self, op, rid, *, local_only=False):
        with self.lock:
            if rid != self.record["id"]:
                raise Rejected("Обновите страницу")
            if op == "stop" and self.busy():
                self.stop.set()
                self.record["state"] = "STOPPING"
                return self.snapshot()
            if self.busy():
                raise Rejected("Загрузка уже запущена")
            if op == "start":
                self.record = dict(
                    state="RUNNING",
                    id=uuid.uuid4().hex,
                    files={},
                    cells=[],
                    started=now(),
                    purpose="FULL_INPUTS_ONLY",
                    signature=self.signature,
                )
            elif op == "resume" and self.record["state"] in (
                "STOPPED",
                "INTERRUPTED",
                "ERROR",
                "PARTIAL",
            ):
                self.record.update(state="RUNNING", error="", cells=[])
            else:
                raise Rejected("Недопустимая команда загрузки")
            self.stop.clear()
            self.save()
            self.thread = threading.Thread(target=self.process, kwargs={"local_only": local_only})
            self.thread.start()
            return self.snapshot()

    def process(self, *, local_only=False):
        d = self.record
        status = "ERROR"
        print("FULL_START", d["id"], now(), flush=True)
        try:
            net = None if local_only else Network(fetch_data, lambda *a: None)
            for p, meta in self.sources.items():
                interrupted(self.stop.is_set)

                def update(phase, n):
                    with self.lock:
                        d.update(profile=p, phase=phase, current=n, size=meta["size"])

                update("OPEN", 0)
                try:
                    path = validate(self.root, meta, net, self.stop.is_set, update)
                    if p == "KS":
                        update("LOGS", 0)
                        counts = {}
                        for n, row in full_rows(path, p, self.stop.is_set):
                            need(
                                row["is_click"] in ("0", "1")
                                and row["user_id"]
                                and row["video_id"],
                                "KS_ROW",
                            )
                            counts[n] = counts.get(n, 0) + 1
                        need(
                            counts
                            == {
                                "log_standard_4_08_to_4_21_pure.csv": 1141112,
                                "log_standard_4_22_to_5_08_pure.csv": 295497,
                                "log_random_4_22_to_5_08_pure.csv": 1186059,
                            },
                            "KS_LOGS",
                        )
                    item = dict(
                        status="OK",
                        stamp=path.stat().st_mtime_ns,
                        path=path.relative_to(self.root).as_posix(),
                        sha256=meta["sha"],
                        size=meta["size"],
                        counts=counts if p == "KS" else meta["counts"],
                    )
                except InterruptedError:
                    raise
                except Exception as e:
                    code = (
                        str(e)
                        if isinstance(e, RuntimeError) and str(e).isidentifier()
                        else type(e).__name__
                    )
                    item = dict(status=code)
                with self.lock:
                    d["files"][p] = item
                    self.save()
                print("FULL_FILE", p, item["status"], flush=True)
            interrupted(self.stop.is_set)
            status = (
                "DONE"
                if all(d["files"][p]["status"] == "OK" for p in self.sources)
                else "PARTIAL"
            )
        except InterruptedError:
            status = "STOPPED"
        except Exception as e:
            d["error"] = type(e).__name__
        finally:
            with self.lock:
                d["cells"] = [
                    dict(
                        key=k, inputs_ok=d["files"].get(k[1], {}).get("status") == "OK"
                    )
                    for k in self.keys
                ]
                d.update(
                    state=status, updated=now(), phase="", profile="", size=0, current=0
                )
                self.save()
                print("FULL_END", now(), self.snapshot(), flush=True)

    def local_available(self):
        for profile, info in self.sources.items():
            paths = [self.root / "data/full" / info["file"]]
            if profile == "KS":
                paths.append(self.root / "data/mag_verified_cache/KS.gz")
            if not any(path.is_file() and not path.is_symlink() and
                       path.resolve().is_relative_to(self.root.resolve()) for path in paths):
                return False
        return True

    def ready(self):
        with self.lock:
            if self.busy() or self.record["state"] != "DONE":
                return False
            try:
                for p, meta in self.sources.items():
                    r = self.record["files"][p]
                    file = self.root / r["path"]
                    if file.is_symlink() or not file.resolve().is_relative_to(
                        self.root.resolve()
                    ):
                        return False
                    st = file.stat()
                    if (r["status"], r["sha256"], r["stamp"], st.st_size) != (
                        "OK",
                        meta["sha"],
                        st.st_mtime_ns,
                        meta["size"],
                    ):
                        return False
                return len(self.record["cells"]) == 35 and {
                    tuple(c["key"]) for c in self.record["cells"] if c["inputs_ok"]
                } == set(map(tuple, self.keys))
            except (OSError, ValueError, TypeError, KeyError):
                return False

    def rows(self, key, stop):
        need(list(key) in self.keys and not self.busy(), "FULL_KEY")
        p = key[1]
        item = self.record["files"].get(p, {})
        need(item.get("status") == "OK", "NO_FULL_INPUT")
        path = self.root / item["path"]
        need(
            path.resolve().is_relative_to(self.root.resolve())
            and not path.is_symlink()
            and fingerprint(path, stop, lambda n: None) == self.sources[p]["sha"],
            "FULL_CHANGED",
        )
        yield from full_rows(path, p, stop)
