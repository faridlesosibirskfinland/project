"""Inspect contiguous public prefixes for technical time-split tests; never use these as full training sets."""

import json, struct, zlib, urllib.request, sys, collections, hashlib
from pathlib import Path

src = json.loads(Path("MAG_REAL/scripts/sources52.json").read_text())
root = Path(sys.argv[1])
for p in ("AV", "CR"):
    meta = next(iter(src[p].values()))
    h = hashlib.sha256()
    rows = 0
    counts = collections.Counter()
    pending = b""
    with urllib.request.urlopen(
        urllib.request.Request(meta["url"], headers={"Range": "bytes=0-67108863"}),
        timeout=120,
    ) as stream:
        first = stream.read(30)
        assert first[:4] == b"PK\x03\x04" and struct.unpack_from("<H", first, 8)[0] == 8
        stream.read(sum(struct.unpack_from("<HH", first, 26)))
        dec = zlib.decompressobj(-15)
        with (root / (p + ".part")).open("xb") as f:
            for i in range(64):
                block = stream.read(1048576)
                if not block:
                    break
                records = (pending + dec.decompress(block)).split(b"\n")
                pending = records.pop()
                for r in records:
                    if rows < 1024 + int(p == "AV"):
                        h.update(r + b"\n")
                    if p == "AV" and rows:
                        counts[r.split(b",", 3)[2]] += 1
                    f.write(r + b"\n")
                    rows += 1
                if (p == "AV" and len(counts) >= 5) or (p == "CR" and rows >= 20000):
                    break
    print(p, rows, counts, "PREFIX_MATCH", h.hexdigest() == meta["prefix"], flush=True)
    assert h.hexdigest() == meta["prefix"]
