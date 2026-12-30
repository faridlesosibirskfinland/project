"""Read-only published aggregate. Never open an old training database or load a prior executor."""

import csv, io, json, zipfile
from boot import EXT, read, sha, need


HASHES = {
    "A1": "5b85dc14551baaaf8f404955582dbd2d9ec39790731530fdb640340fc084620a",
    "A2": "26f5ef46267b2cfca79c6d23f5b5ef53bfa338fd0880baa3213a44b4e5d19180",
}


def summary(edition="A1"):
    need(edition in HASHES, "ARCHIVE_EDITION")
    path = EXT / "science" / (edition + "_completed.json")
    need(sha(path) == HASHES[edition], "ARCHIVE_SUMMARY")
    return read(path)


def archive(edition="A1"):
    data = summary(edition)
    buf = io.BytesIO()
    table = io.StringIO(newline="")
    csv.writer(table).writerows(data["metrics_csv"])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        names = [edition + s for s in ("_completed.json", ".json", "_protocol.json")]
        if edition == "A1":
            names.append("A1_win203.json")
        for name in names:
            z.write(EXT / "science" / name, name)
        for key in ("freeze", "report"):
            z.writestr(key + ".json", json.dumps(data[key], ensure_ascii=False, indent=2))
        z.writestr("metrics.csv", table.getvalue().encode("utf-8-sig"))
    return buf.getvalue()


def combined():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for edition in HASHES:
            with zipfile.ZipFile(io.BytesIO(archive(edition))) as part:
                for name in part.namelist():
                    z.writestr(edition + "/" + name, part.read(name))
    return buf.getvalue()
