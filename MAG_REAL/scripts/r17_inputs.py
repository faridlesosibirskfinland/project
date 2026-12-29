"""R17 data contract for the two pinned Amazon 2014 domains.

No pairing, threshold, sampler or fallback policy is inferred. A shared
reviewerID is required for every joint example. Both domains use the same cut.
"""

from contextlib import closing, contextmanager
import csv
import math
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
from boot import need, read
from ctr_full_block import _check, _file_sha
from conet_core import Batch

DIRECTIONS = {"CD": ("AB", "AS"), "DC": ("AS", "AB")}


@contextmanager
def history(root, profile, cut, stop):
    need(profile in DIRECTIONS and type(cut) is int and cut > 0, "R17_CONTRACT")
    root = Path(root).resolve()
    pins = read(root / "checked/inputs.json")["files"]
    with tempfile.TemporaryDirectory() as work, closing(sqlite3.connect(Path(work) / "past.sqlite")) as db:
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE events(domain TEXT, reviewer TEXT, asin TEXT, rating REAL, stamp INTEGER)")
        for domain, key in zip(("a", "b"), DIRECTIONS[profile]):
            name = key + ".csv"
            path = root / "data/mag_verified_cache" / name
            need(
                path.resolve().is_relative_to(root)
                and not path.is_symlink()
                and path.stat().st_size == pins[name]["size"]
                and _file_sha(path, stop) == pins[name]["sha"],
                "R17_SOURCE",
            )
            with path.open(encoding="utf-8-sig", newline="") as stream:

                def records(domain=domain):
                    for user, item, rating, stamp in csv.reader(stream):
                        _check(stop)
                        need(user and item and 0 < float(rating) <= 5 and int(stamp) > 0, "R17_ROW")
                        if int(stamp) < cut:
                            yield domain, user, item, float(rating), int(stamp)

                db.executemany("INSERT INTO events VALUES(?,?,?,?,?)", records())
            need(_file_sha(path, stop) == pins[name]["sha"], "R17_SOURCE_CHANGED")
        db.execute("CREATE INDEX users ON events(reviewer,domain)")
        db.execute("CREATE INDEX items ON events(asin,domain)")
        db.execute("""CREATE TABLE reviewers AS SELECT reviewer,
            ROW_NUMBER() OVER(ORDER BY reviewer)-1 AS uid, COUNT(DISTINCT domain)=2 AS shared
            FROM events GROUP BY reviewer""")
        db.execute("CREATE UNIQUE INDEX reviewer_id ON reviewers(reviewer)")
        db.execute("""CREATE TABLE catalogs AS SELECT domain,asin,
            ROW_NUMBER() OVER(PARTITION BY domain ORDER BY asin)-1 AS iid
            FROM events GROUP BY domain,asin""")
        db.execute("CREATE UNIQUE INDEX item_id ON catalogs(domain,asin)")
        users, shared = db.execute("SELECT COUNT(*),SUM(shared) FROM reviewers").fetchone()
        duplicates = db.execute("""SELECT COUNT(*) FROM catalogs a JOIN catalogs b USING(asin)
            WHERE a.domain='a' AND b.domain='b'""").fetchone()[0]
        sizes = dict(db.execute("SELECT domain,COUNT(*) FROM catalogs GROUP BY domain"))
        need(shared and sizes.keys() == {"a", "b"}, "R17_NO_SHARED_TRAIN_USERS")
        db.commit()
        db.execute("PRAGMA query_only=ON")
        yield (
            db,
            dict(
                profile=profile,
                cut=cut,
                users=users,
                shared=shared,
                duplicate_items=duplicates,
                items_a=sizes["a"],
                items_b=sizes["b"],
            ),
        )


def joint_batch(db, pairs, threshold):
    """Compile explicit observed source/target rowid pairs. Reject invented matches."""
    need(type(threshold) in (float, int) and math.isfinite(threshold) and 0 < threshold <= 5, "R17_THRESHOLD")
    rows = []
    for left, right in pairs:
        row = db.execute(
            """SELECT r.uid, x.iid, a.rating, y.iid, b.rating
            FROM events a JOIN events b ON a.reviewer=b.reviewer
            JOIN reviewers r ON r.reviewer=a.reviewer
            JOIN catalogs x ON x.domain=a.domain AND x.asin=a.asin
            JOIN catalogs y ON y.domain=b.domain AND y.asin=b.asin
            WHERE a.rowid=? AND b.rowid=? AND a.domain='a' AND b.domain='b'
            AND a.asin!=b.asin AND r.shared""",
            (left, right),
        ).fetchone()
        need(row is not None, "R17_UNMATCHED_PAIR")
        rows.append(row)
    need(rows, "R17_EMPTY")
    user, source, a, target, b = map(np.asarray, zip(*rows))
    mask = np.ones(len(rows), dtype=bool)
    return Batch(
        user,
        source,
        (a >= threshold).astype(float),
        mask,
        user.copy(),
        target,
        (b >= threshold).astype(float),
        mask.copy(),
    )
