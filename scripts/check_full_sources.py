"""Maintainer check. Never downloads or infers qualification from file presence."""

from pathlib import Path
import sys

sys.path[:0] = [
    str(Path(n).resolve())
    for n in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")
]
from boot import read, need, sha
from full_core import full_rows, streams
from collections import Counter
import itertools, zipfile, hashlib

for p, meta in read(Path("MAG_REAL/scripts/full_sources.json")).items():
    path = Path("data/full") / meta["file"]
    if p == "KS" and not path.exists():
        path = Path("data/mag_verified_cache/KS.gz")
    if p == "KS" and not path.exists():
        print("KS NOT_TESTED_HERE requires registered KS.gz on operator machine")
        continue
    need(
        path.stat().st_size == meta["size"] and sha(path) == meta["sha"], "SHA256_" + p
    )
    print("SHA256", p, meta["sha"])
    if p == "MP":
        with zipfile.ZipFile(path) as z:
            names = set(n for n in z.namelist() if n.startswith("data/mpd.slice."))
            need(
                names
                == {
                    f"data/mpd.slice.{i}-{i + 999}.json"
                    for i in range(0, 1000000, 1000)
                },
                "MPD",
            )
            print("MPD directory", len(names))
        sample = list(itertools.islice(full_rows(path, p, lambda: False), 1001))
        need(len(sample) == 1001 and sample[-1][0] != sample[0][0], "MPD_LIMIT")
    elif p in ("AV", "CR"):
        rows = list(itertools.islice(full_rows(path, p, lambda: False), 1030))
        need(len(rows) == 1030 and {r[1][0] for r in rows} == {"0", "1"}, "CTR")
    elif p == "KS":
        totals = Counter(n for n, r in full_rows(path, p, lambda: False))
        print(totals)
    else:
        need(
            len(list(itertools.islice(full_rows(path, p, lambda: False), 10001)))
            == 10001,
            "IC",
        )
    print("PASS READER", p)
