"""Portable, private Python installation. The files shipped with MAG are read only."""

import datetime, hashlib, sys, json, shutil, subprocess, uuid, traceback, zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
EXT = HERE.parent
sys.path.insert(0, str(HERE))


def home():
    choices = [EXT.parent]
    for x in choices:
        if (x / "checked/scope.json").is_file() and (x / "START_MAG.cmd").is_file():
            return x.resolve()
    raise RuntimeError("MAG_WINDOWS folder missing")


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def need(x, message):
    if not x:
        raise RuntimeError(message)


def read(x):
    return json.loads(x.read_text(encoding="utf-8-sig"))


def verify(root):
    sys.path.insert(0,str(root/"scripts"))
    from repair_checkout import normalize
    normalize(root)
    for base, key in [(root, "original"), (EXT, "extension")]:
        for rel, digest in read(HERE / (key + ".json")).items():
            f = base / rel
            need(f.is_file() and sha(f) == digest, "VERSION_MISMATCH " + rel)


def wheel(root, item):
    import os, ssl, urllib.request, urllib.parse
    name = item["name"]
    need(Path(name).name == name and name.endswith(".whl"), "BAD_NAME")
    directory = EXT / "wheels"
    need(not directory.is_symlink(), "INVALID_WHEEL_DIR")
    directory.mkdir(exist_ok=True)
    target = directory / name
    def valid(p):
        return p.is_file() and not p.is_symlink() and p.stat().st_size==item["size"] and sha(p)==item["sha256"]
    for path in (target,root.parent/"MAG_REAL"/"wheels"/name):
        if valid(path):
            return path
    url = item["url"]
    need(url.startswith("https://files.pythonhosted.org/") and url.endswith("/"+name),"BAD_ORIGIN")
    class Policy(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):
            need(newurl.startswith("https://files.pythonhosted.org/"), "BAD_REDIRECT")
            return super().redirect_request(req,fp,code,msg,headers,newurl)
    ctx=ssl.create_default_context()
    ctx.load_verify_locations(cafile=str(HERE/"mozilla.pem"))
    opener=urllib.request.build_opener(Policy(),urllib.request.HTTPSHandler(context=ctx))
    for attempt in range(3):
        temp=target.with_name("." + uuid.uuid4().hex + ".tmp")
        try:
            print("GET_WHEEL", name, item["size"], "attempt",attempt+1,flush=True)
            with opener.open(url,timeout=120) as r, temp.open("xb") as out:
                need(r.status==200,"HTTP_STATUS")
                while chunk:=r.read(1024**2):
                    need(out.tell()+len(chunk)<=item["size"],"WHEEL_OVERSIZE")
                    out.write(chunk)
            need(valid(temp),"WHEEL_CHECKSUM "+name)
            if target.exists() and not valid(target):
                target.rename(directory/(name+".rejected."+uuid.uuid4().hex))
            os.replace(temp,target)
            return target
        except (OSError,RuntimeError) as exc:
            print("WHEEL_ERROR",name,type(exc).__name__)
            if attempt==2:
                raise
        finally:
            temp.unlink(missing_ok=True)

def unpack(root, kind):
    items = read(HERE / "wheels.json")
    files = read(HERE / "original.json")
    signature = hashlib.sha256((sha(HERE/"wheels.json") + json.dumps(
        {k:v for k,v in files.items() if k.startswith("runtime/")},sort_keys=True
    )).encode()).hexdigest()
    runtime = EXT / ("env313_"+signature[:16])
    if runtime.exists():
        need(
            (runtime / "READY").is_file()
            and (runtime / "READY").read_text() == signature,
            "ENV_VERSION_MISMATCH",
        )
        return runtime / "python.exe"
    stage = EXT / ("building_" + uuid.uuid4().hex[:8])
    need(shutil.disk_usage(EXT).free > 1800 * 1024**2, "Need 1.8 GiB for Python")
    stage.mkdir()
    try:
        # Only copy the original signed-off files of the embedded distribution.
        for rel, digest in read(HERE / "original.json").items():
            if rel.startswith("runtime/"):
                out = stage / Path(rel).name
                shutil.copyfile(root / rel, out)
                need(sha(out) == digest, "RUNTIME_COPY")
        site = stage / "Lib/site-packages"
        site.mkdir(parents=True)
        for item in items:
            whl = wheel(root,item)
            print("VERIFY_WHEEL", whl.name, flush=True)
            need(whl.is_file() and sha(whl) == item["sha256"], "BAD_WHEEL " + whl.name)
            with zipfile.ZipFile(whl) as z:
                for a in z.infolist():
                    name = PurePosixPath(a.filename)
                    need(
                        not name.is_absolute()
                        and ".." not in name.parts
                        and "\\" not in a.filename
                        and ":" not in a.filename,
                        "BAD_WHEEL_PATH",
                    )
                    if name.parts[0].endswith(".data"):
                        if len(name.parts) < 3 or name.parts[1] not in (
                            "purelib",
                            "platlib",
                        ):
                            continue
                        name = PurePosixPath(*name.parts[2:])
                    if a.is_dir():
                        continue
                    dest = site / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(a) as source, dest.open("xb") as target:
                        shutil.copyfileobj(source, target)
        (stage / "python313._pth").write_text(
            "python313.zip\n.\nLib/site-packages\nimport site\n", encoding="ascii"
        )
        (stage / "READY").write_text(signature)
        stage.rename(runtime)
        return runtime / "python.exe"
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def setup():
    import contextlib

    dest = EXT.parent / "logs"
    dest.mkdir(exist_ok=True)
    label = (
        "boot_"
        + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_")
        + uuid.uuid4().hex[:8]
        + ".log"
    )
    rc = 1
    with (dest / label).open("x", encoding="utf8") as log:

        class Tee:
            def write(self, s):
                try:
                    sys.__stdout__.write(s)
                    sys.__stdout__.flush()
                except Exception:
                    pass
                log.write(s)
                log.flush()

            def flush(self):
                log.flush()

        with contextlib.redirect_stdout(Tee()), contextlib.redirect_stderr(Tee()):
            print("TASK=BOOT_REAL START=" + now(), "LOG=logs/" + label)
            try:
                root = home()
                verify(root)
                print("VERIFIED MAG_WINDOWS")
                py = unpack(root, "install")
                cmd = [
                    str(py),
                    "-I",
                    "-X",
                    "utf8",
                    "-B",
                    "-u",
                    str(HERE / "webapp.py"),
                ] + sys.argv[1:]
                print("LAUNCH", py.name)
                with subprocess.Popen(
                    cmd,
                    cwd=root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    encoding="utf-8",
                    errors="replace",
                ) as p:
                    try:
                        for line in p.stdout:
                            print(line, end="")
                        rc = p.wait()
                    except KeyboardInterrupt:
                        try:
                            rc = p.wait(timeout=45)
                        except subprocess.TimeoutExpired:
                            p.terminate()
                            rc = 130
            except Exception:
                traceback.print_exc(limit=5)
            finally:
                print(
                    "END=" + now(),
                    "STATUS=" + ("PASS" if rc == 0 else "ERROR"),
                    "EXIT=" + str(rc),
                )
    if rc:
        archive=dest/(label+".zip")
        with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as out:
            lines=(dest/label).read_text(encoding="utf-8").splitlines()
            safe=[s for s in lines if s.startswith(("TASK=","END=","RELEASE_PREFLIGHT ","THESIS","RELEASE ","LIBRARY_ERROR","VERIFIED ","LAUNCH "))]
            out.writestr("boot.log","\n".join(safe))
            out.writestr("failure.json",json.dumps(dict(exit=rc,errors=[s.partition(":")[0] for s in lines
                if s.partition(":")[0].isidentifier() and "Error:" in s])))
        print("SEND_ARCHIVE=logs/"+archive.name)
    return rc


if __name__ == "__main__":
    sys.exit(setup())
