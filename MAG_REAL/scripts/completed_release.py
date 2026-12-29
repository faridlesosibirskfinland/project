"""Read-only published aggregate. Never open an old training database or load a prior executor."""

import csv, io, json, zipfile
from boot import EXT, read, sha, need


def summary():
    path = EXT / "science/A1_completed.json"
    need(sha(path) == "5b85dc14551baaaf8f404955582dbd2d9ec39790731530fdb640340fc084620a", "A1_SUMMARY")
    return read(path)


def archive():
    data = summary()
    buf = io.BytesIO()
    table = io.StringIO(newline="")
    csv.writer(table).writerows(data["metrics_csv"])
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("A1_completed.json", "A1.json", "A1_protocol.json", "A1_win203.json"):
            z.write(EXT / "science" / name, name)
        for key in ("freeze", "report"):
            z.writestr(key + ".json", json.dumps(data[key], ensure_ascii=False, indent=2))
        z.writestr("metrics.csv", table.getvalue().encode("utf-8-sig"))
    return buf.getvalue()
