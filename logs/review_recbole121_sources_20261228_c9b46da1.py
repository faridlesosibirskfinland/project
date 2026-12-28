"""Fetch the exact official RecBole 1.2.1 wheel for source review, without imports."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import stat
import urllib.request
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT.parent / "f04_recbole121_probe"
EXPECTED = "9c9948202011f37eb0a7c6768129313f00d6403ad221ec940d5e2d5d5f33a407"
URL = "https://files.pythonhosted.org/packages/ab/fe/7d606cb7cd2b166a36b100cb9435d21014ceee16c192d972deb0976967a8/recbole-1.2.1-py3-none-any.whl"
DEST.mkdir(exist_ok=True)
wheel = DEST / "recbole-1.2.1-py3-none-any.whl"
print("PURPOSE: pinned primary-source retrieval only; no RecBole imports/training")
if wheel.exists():
    payload = wheel.read_bytes()
else:
    request = urllib.request.Request(URL, headers={"User-Agent": "MAG-source-review/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read(8 * 2**20 + 1)
    assert len(payload) <= 8 * 2**20
    assert hashlib.sha256(payload).hexdigest() == EXPECTED, "WHEEL_HASH"
    with wheel.open("xb") as stream:
        stream.write(payload)
assert hashlib.sha256(payload).hexdigest() == EXPECTED, "WHEEL_HASH"
files = []
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    names = archive.infolist()
    assert sum(value.file_size for value in names) <= 64 * 2**20, "EXPANDED_BUDGET"
    for info in names:
        name = PurePosixPath(info.filename)
        assert not name.is_absolute() and ".." not in name.parts and "\\" not in info.filename
        assert not stat.S_ISLNK(info.external_attr >> 16), "SYMLINK"
        target = DEST.joinpath(*name.parts)
        assert target.resolve().is_relative_to(DEST.resolve())
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        data = archive.read(info)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert target.read_bytes() == data, "EXISTING_FILE_CHANGED"
        else:
            with target.open("xb") as stream:
                stream.write(data)
        files.append(dict(path=info.filename, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
receipt = ROOT / "logs" / ("recbole121_primary_full_" + stamp + "_" + uuid.uuid4().hex[:8] + ".json")
record = dict(purpose="primary-source read-only review", url=URL,
              wheel_sha256=EXPECTED, wheel_bytes=len(payload), destination=str(DEST),
              execution=False, installation=False, files=files)
with receipt.open("x", encoding="utf-8", newline="\n") as stream:
    json.dump(record, stream, indent=2, sort_keys=True)
    stream.write("\n")
print("WHEEL_SHA256", EXPECTED)
print("EXTRACTED_FILES", len(files))
print("DESTINATION", DEST)
print("RECEIPT", receipt.relative_to(ROOT))
