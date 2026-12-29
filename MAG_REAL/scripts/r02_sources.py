"""R02 static link reconstruction. The first event field is a fold, never a date."""

import csv
from contextlib import closing
import hashlib
import io
from pathlib import Path
import sqlite3
import tempfile
import zipfile
from boot import read, need
from ctr_full_block import _json, _file_sha, _atomic_json, _check
from study_masks import assignments
from thesis import digest

DOMAINS = {"KA": "amazon-book", "KL": "last-fm", "KY": "yelp2018"}
FOLDS = dict(validation_cut=1, validation_end=2, final_cut=2, final_end=3)


def links(src, profile):
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        need(len(set(names)) == len(names), "STATIC_DUPLICATE_MEMBER")
        if profile == "LF":
            paths = [s for s in names if s.split("/")[-1] == "user_artists.dat"]
            need(len(paths) == 1, "LF_ARCHIVE")
            with z.open(paths[0]) as stream:
                rows = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t")
                need(next(rows) == ["userID", "artistID", "weight"], "LF_HEADER")
                for u, i, w in rows:
                    need(int(w) > 0, "LF_WEIGHT")
                    yield int(u), int(i), 0
        else:
            suffix = DOMAINS[profile] + "/train.txt"
            paths = [s[:-9] for s in names if s == suffix or s.endswith("/" + suffix)]
            need(len(paths) == 1 and paths[0] + "test.txt" in names, "KGAT_STATIC_FILES")
            for file, part in (("train.txt", 0), ("test.txt", 2)):
                with z.open(paths[0] + file) as stream:
                    for line in stream:
                        u, *items = map(int, line.split())
                        for i in items:
                            yield u, i, part


def prepare(root, profile, stop, *, overlap_policy="reject"):
    # The KL alternative is for population review until registration. It never
    # changes a provider training edge based on a future target.
    need(
        overlap_policy == "reject" or (profile == "KL" and overlap_policy == "unseen_provider_test"),
        "STATIC_OVERLAP_POLICY",
    )
    root = Path(root).resolve()
    need(profile in {"LF", *DOMAINS}, "STATIC_PROFILE")
    name = "LF.zip" if profile == "LF" else "KG.zip"
    pin = read(root / "checked/inputs.json")["files"][name]
    src = root / "data/mag_verified_cache" / name
    need(
        not src.is_symlink()
        and src.resolve().is_relative_to(root)
        and src.stat().st_size == pin["size"]
        and _file_sha(src, stop) == pin["sha"],
        "STATIC_INPUT",
    )
    base = root / "data/r02_prepared"
    base.mkdir(exist_ok=True, parents=True)
    need(base.resolve() == base, "STATIC_BASE")
    binding = digest(
        [
            profile,
            pin,
            FOLDS,
            overlap_policy,
            17,
            _file_sha(Path(__file__), stop),
            _file_sha(Path(__file__).with_name("study_masks.py"), stop),
        ]
    )
    job = base / binding
    if not job.exists():
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp) / "ready"
            stage.mkdir()
            with closing(sqlite3.connect(Path(tmp) / "links.db")) as db:
                db.execute(
                    "CREATE TABLE links(u INTEGER NOT NULL CHECK(u>=0),i INTEGER NOT NULL CHECK(i>=0),part INTEGER, PRIMARY KEY(u,i)) WITHOUT ROWID"
                )
                raw = [0, 0, 0]
                db.execute(
                    "CREATE TABLE held(u INTEGER NOT NULL CHECK(u>=0),i INTEGER NOT NULL CHECK(i>=0), PRIMARY KEY(u,i)) WITHOUT ROWID"
                )
                for u, i, part in links(src, profile):
                    _check(stop)
                    raw[part] += 1
                    if part == 0:
                        db.execute("INSERT INTO links VALUES (?,?,0) ON CONFLICT(u,i) DO NOTHING", (u, i))
                    else:
                        db.execute("INSERT INTO held VALUES (?,?) ON CONFLICT(u,i) DO NOTHING", (u, i))
                held = db.execute("SELECT COUNT(*) FROM held").fetchone()[0]
                overlap = db.execute("SELECT COUNT(*) FROM held JOIN links USING(u,i)").fetchone()[0]
                need(not overlap or overlap_policy == "unseen_provider_test", "STATIC_TRAIN_TEST_OVERLAP")
                db.execute(
                    "INSERT INTO links SELECT u,i,2 FROM held WHERE NOT EXISTS (SELECT 1 FROM links l WHERE l.u=held.u AND l.i=held.i)"
                )
                n = db.execute("SELECT COUNT(*) FROM links WHERE part=0").fetchone()[0]
                need(16 * n <= 8 * 2**30, "STATIC_MASK_MEMORY")
                mask = iter(assignments(n, provider=profile != "LF"))
                counts = [0, 0, 0]
                truth = hashlib.sha256(b"[")
                with (stage / "past.jsonl").open("xb") as past, (stage / "truth.jsonl").open("xb") as test:
                    for u, i, part in db.execute("SELECT u,i,part FROM links ORDER BY u,i"):
                        _check(stop)
                        fold = part or int(next(mask))
                        data = _json([fold, u, i, 1])
                        if fold == 2:
                            truth.update((b"," if counts[2] else b"") + data)
                        (test if fold == 2 else past).write(data + b"\n")
                        counts[fold] += 1
                truth.update(b"]")
            need(all(counts) and _file_sha(src, stop) == pin["sha"], "STATIC_PARTITIONS")

            def record(name, count):
                return dict(
                    rows=count,
                    path=(job / name).relative_to(root).as_posix(),
                    sha256=_file_sha(stage / name, stop),
                )

            history = record("past.jsonl", sum(counts[:2]))
            _atomic_json(
                stage / "receipt.json",
                dict(
                    binding=binding,
                    counts=counts,
                    source_counts=raw,
                    duplicate_counts=[raw[0] - n, raw[2] - held],
                    overlap=overlap,
                    overlap_policy=overlap_policy,
                    axis="static_fold",
                    expected_truth_sha=truth.hexdigest(),
                    validation_events=history,
                    final_training=history,
                    truth=record("truth.jsonl", counts[2]),
                ),
            )
            stage.rename(job)
    need(not job.is_symlink() and not (job / "receipt.json").is_symlink(), "STATIC_PATH")
    receipt = read(job / "receipt.json")
    need(
        receipt["binding"] == binding and receipt["validation_events"] == receipt["final_training"],
        "STATIC_BINDING",
    )
    for role, filename in (("validation_events", "past.jsonl"), ("truth", "truth.jsonl")):
        path = job / filename
        need(
            not path.is_symlink()
            and root / receipt[role]["path"] == path
            and _file_sha(path, stop) == receipt[role]["sha256"],
            "STATIC_CHANGED",
        )
    return receipt
