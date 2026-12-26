"""Reproduce the registered engineering controls only, never produce thesis splits."""

import sys, json, hashlib, zipfile, os
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")
]
from boot import sha, need, read
import samples

cache = root / "data/mag_verified_cache"
out = root / "data/controls10"
spec = read(root / "checked/inputs.json")


def build(p):
    out.mkdir(parents=True, exist_ok=True)
    if p == "MI":
        meta = read(root / "MAG_REAL/scripts/sources52.json")["MI"]["MI2"]
        with zipfile.ZipFile(cache / "MI.zip") as z:
            for n, (size, h) in meta["members"].items():
                b = z.read(next(k for k in z.namelist() if k.split("/")[-1] == n))
                need(len(b) == size and hashlib.sha256(b).hexdigest() == h, n)
                (out / n).write_bytes(b)
        print("MI MEMBERS OK")
        return
    files = []
    for f in spec["profiles"][p]:
        path = cache / f
        need(sha(path) == spec["files"][f]["sha"], "SOURCE_" + p)
        files.append(path)
    d = samples.make(p, files)
    np.savez(out / (p + ".npz"), **d)
    print(
        p,
        {
            k: a.shape
            for k, a in d.items()
            if k
            not in [
                "R",
                "mask",
                "seq",
                "orders",
                "prop",
                "freq",
                "clock",
                "response",
                "last",
                "nrows",
            ]
        },
        flush=True,
    )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        build(p)
