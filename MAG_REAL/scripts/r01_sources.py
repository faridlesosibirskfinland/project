"""Reproduce the two contiguous windows in science/windows.json on pinned archives.

Trusted preprocessing only. A receipt is input for independent review. This
module cannot approve the proposed cuts or publish event data in a release.
"""

import csv
from datetime import datetime
import gzip
import hashlib
import io
import math
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET
import zipfile

from boot import need, read
from ctr_full_block import _check, _file_sha, _atomic_json, _json
from thesis import digest

FILES = {"ML1": "ML1.zip", "ML20": "ML20.zip", "AB": "AB.csv", "GO": "GO.gz", "OR": "OR.zip"}


def retail(archive, *, invoices=False):
    # Both sheets, unlike the historical sample reader. Excel 1900 calendar.
    with archive.open("online_retail_II.xlsx") as xlsx, zipfile.ZipFile(xlsx) as book:
        root = ET.fromstring(book.read("xl/workbook.xml"))
        need(
            len(root.findall(".//{*}sheet")) == 2
            and all(x.get("date1904", "0") in ("0", "false") for x in root.findall(".//{*}workbookPr")),
            "R01_RETAIL_CALENDAR",
        )
        strings = ["".join(el.itertext()) for el in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        for sheet in (1, 2):
            with book.open(f"xl/worksheets/sheet{sheet}.xml") as f:
                for _, el in ET.iterparse(f):
                    if not el.tag.endswith("}row"):
                        continue
                    data = {}
                    for cell in el:
                        value = cell.findtext("{*}v")
                        if value:
                            data[cell.get("r").rstrip("0123456789")] = (
                                strings[int(value)] if cell.get("t") == "s" else value
                            )
                    header = el.get("r") == "1"
                    el.clear()
                    if header:
                        need(
                            [data.get(c) for c in "ABDEFG"]
                            == ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"],
                            "R01_RETAIL_COLUMNS",
                        )
                    elif (
                        all(data.get(k) for k in "ABDEFG")
                        and data["A"].isdigit()
                        and data["B"][0].isdigit()
                        and float(data["D"]) > 0
                        and float(data["F"]) > 0
                    ):
                        seconds = round((float(data["E"]) - 25569) * 86400)
                        user = float(data["G"])
                        need(user.is_integer() and user > 0, "R01_RETAIL_USER")
                        if invoices:
                            yield seconds, str(int(user)), data["B"], data["A"]
                        else:
                            yield seconds, str(int(user)), data["B"], 1


def events(profile, path):
    if profile == "GO":
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            for user, when, lat, lon, item in csv.reader(stream, delimiter="\t"):
                stamp = datetime.strptime(when, "%Y-%m-%dT%H:%M:%SZ")
                yield int((stamp - datetime(1970, 1, 1)).total_seconds()), int(user), int(item), 1
        return

    def rating(row):
        user, item, value, stamp = row
        need(user and item and math.isfinite(float(value)) and 0 < float(value) <= 5, "R01_RATING")
        return int(stamp), user, item, int(float(value) >= 4)

    if profile == "AB":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream):
                yield rating(row)
        return
    with zipfile.ZipFile(path) as archive:
        if profile == "OR":
            yield from retail(archive)
        elif profile == "ML1":
            with archive.open("ml-1m/ratings.dat") as stream:
                for line in stream:
                    yield rating(line.decode("ascii").strip().split("::"))
        else:
            need(profile == "ML20", "R01_SOURCE_PROFILE")
            with archive.open("ml-20m/ratings.csv") as f, io.TextIOWrapper(f, encoding="utf-8-sig") as stream:
                reader = csv.reader(stream)
                need(next(reader) == ["userId", "movieId", "rating", "timestamp"], "R01_ML20_HEADER")
                for row in reader:
                    yield rating(row)


def prepare(root, profile, source, windows, stop):
    """No prefix mode. Reuse committed parts or repeat interrupted conversion."""
    root = Path(root).resolve()
    src = root / "data/mag_verified_cache" / FILES[profile]
    need(
        not src.is_symlink()
        and src.resolve().is_relative_to(root)
        and _file_sha(src, stop) == source["sha256"],
        "R01_SOURCE_CHANGED",
    )
    a, b, c, d = [windows[k] for k in ("validation_cut", "validation_end", "final_cut", "final_end")]
    need(a < b == c < d == source["end"], "R01_SPLIT_WINDOWS")
    binding = digest([source, profile, windows, _file_sha(Path(__file__), stop)])
    base = root / "data/r01_prepared"
    base.mkdir(parents=True, exist_ok=True)
    need(not base.is_symlink() and base.resolve().is_relative_to(root), "R01_SPLIT_DIRECTORY")
    job = base / binding
    if not job.exists():
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp) / "complete"
            stage.mkdir()
            counts = [0, 0, 0]
            truth = hashlib.sha256(b"[")
            latest = None
            with (stage / "past.jsonl").open("xb") as past, (stage / "truth.jsonl").open("xb") as test:
                for event in events(profile, src):
                    _check(stop)
                    t = event[0]
                    need(t < d, "R01_EVENT_OUTSIDE")
                    latest = t if latest is None else max(t, latest)
                    part = 0 if t < a else 1 if t < b else 2
                    payload = _json(event)
                    if part == 2:
                        if counts[2]:
                            truth.update(b",")
                        truth.update(payload)
                    counts[part] += 1
                    (test if part == 2 else past).write(payload + b"\n")
                for f in (past, test):
                    f.flush()
                    os.fsync(f.fileno())
            truth.update(b"]")
            need(
                all(counts)
                and sum(counts) == source["rows"]
                and latest + 1 == d
                and _file_sha(src, stop) == source["sha256"],
                "R01_SOURCE_INCOMPLETE",
            )

            def pin(name, count):
                return dict(
                    path=(job / name).relative_to(root).as_posix(),
                    rows=count,
                    sha256=_file_sha(stage / name, stop),
                )

            history = pin("past.jsonl", sum(counts[:2]))
            receipt = dict(
                binding=binding,
                counts=counts,
                expected_truth_sha=truth.hexdigest(),
                validation_events=history,
                final_training=history,
                truth=pin("truth.jsonl", counts[2]),
            )
            _atomic_json(stage / "receipt.json", receipt)
            stage.rename(job)
    need(not job.is_symlink(), "R01_SPLIT_PATH")
    receipt = read(job / "receipt.json")
    need(
        receipt["binding"] == binding and receipt["validation_events"] == receipt["final_training"],
        "R01_SPLIT_BINDING",
    )
    for role, name in (("validation_events", "past.jsonl"), ("truth", "truth.jsonl")):
        path = job / name
        need(
            not path.is_symlink()
            and path == root / receipt[role]["path"]
            and _file_sha(path, stop) == receipt[role]["sha256"],
            "R01_SPLIT_CHANGED",
        )
    return receipt
