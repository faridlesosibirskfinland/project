"""Opt-in, pinned technical inputs. Never replace operator data."""

import hashlib, itertools, os, re, struct, tempfile, zipfile, zlib
from pathlib import Path
from adapters import NAMES, inspect_inputs
from boot import need, sha, read

SOURCES = read(Path(__file__).with_name("sources52.json"))


def receive(net, meta, path, check):
    prefix = "prefix" in meta
    limit = meta["size"] + (65536 if "members" in meta else 0)
    with net.connect(meta["url"], 0, False) as src, path.open("xb") as f:
        need(
            src.status == 200
            or (
                src.status == 206
                and src.headers.get("Content-Range", "").startswith("bytes 0-")
            ),
            "RESPONSE",
        )
        while True:
            check()
            block = src.read(min(1048576, limit + int(not prefix) - f.tell()))
            if not block:
                break
            f.write(block)
            need(f.tell() <= limit, "SIZE_LIMIT")
            if prefix and f.tell() == limit:
                break
    if "sha" in meta:
        need(sha(path) == meta["sha"], "SOURCE_SHA256")
    if prefix:
        need(path.stat().st_size == limit, "SHORT_PREFIX")


def archive(p, path, meta, out, check):
    with zipfile.ZipFile(path) as z:
        for i, (name, (size, pin)) in enumerate(meta["members"].items()):
            need(z.getinfo(name).file_size == size, "ZIP_SIZE")
            dest = out / NAMES[p][i]
            h = hashlib.sha256()
            with z.open(name) as src, dest.open("xb") as dst:
                if p == "IC":
                    # Same order prefix as adapters.orders, retain all matching product rows.
                    if i:
                        keep = {
                            line.partition(b",")[0]
                            for line in (out / "orders.csv")
                            .read_bytes()
                            .splitlines()[1:]
                        }
                    for j, line in enumerate(src):
                        if j % 65536 == 0:
                            check()
                        h.update(line)
                        if (
                            j == 0
                            or (not i and j <= 10000)
                            or (i and line.partition(b",")[0] in keep)
                        ):
                            dst.write(line)
                else:
                    for b in iter(lambda: src.read(1048576), b""):
                        check()
                        h.update(b)
                        dst.write(b.replace(b",", b"\t") if p == "Y3" else b)
            need(h.hexdigest() == pin, "MEMBER_SHA256")


def graph_table(path):
    # Decode inert literals only. Never invoke pickle.load, constructors or globals.
    import pickletools

    ops = pickletools.genops(path.read_bytes())
    stack = []
    if path.name == "subkg.pkl":
        need(
            [op.name for op, v, pos in itertools.islice(ops, 9)]
            == "PROTO GLOBAL BINPUT GLOBAL BINPUT TUPLE1 BINPUT REDUCE BINPUT".split(),
            "KG_HEADER",
        )
        stack = [{}]
    marks = []
    for op, v, _ in ops:
        k = op.name
        if k in ("PROTO", "BINPUT", "LONG_BINPUT"):
            continue
        if k == "EMPTY_DICT":
            stack.append({})
        elif k == "EMPTY_LIST":
            stack.append([])
        elif k == "MARK":
            marks.append(len(stack))
        elif k in ("BININT", "BININT1", "BININT2", "BINUNICODE", "NONE"):
            stack.append(v)
        elif k == "TUPLE2":
            stack[-2:] = [tuple(stack[-2:])]
        elif k == "APPEND":
            item = stack.pop()
            stack[-1].append(item)
        elif k in ("APPENDS", "SETITEMS"):
            mark = marks.pop()
            values = stack[mark:]
            del stack[mark:]
            if k == "APPENDS":
                stack[-1].extend(values)
            else:
                stack[-1].update(zip(values[::2], values[1::2], strict=True))
        elif k == "STOP":
            need(len(stack) == 1 and not marks, "KG_END")
            return stack[0]
        else:
            raise ValueError("KG_OPCODE")
    raise ValueError("KG_TRUNCATED")


def redial(src, out, check):
    names, ids, edges = [
        graph_table(src / n)
        for n in ("id2entity.pkl", "entity2entityId.pkl", "subkg.pkl")
    ]
    check()
    with (
        (out / "redial_kg.tsv").open("wb") as kg,
        (out / "item_words.tsv").open("wb") as words,
    ):
        for movie, uri in names.items():
            if not uri:
                continue
            for rel, end in edges.get(ids.get(uri), []):
                kg.write(f"{movie}\t{rel}\t{end}\n".encode())
            title = uri.rsplit("/", 1)[-1].split("_(")[0].lower()
            for word in re.findall("[a-z0-9]+", title):
                words.write(f"{movie}\t{word}\n".encode())
    with (out / "word_edges.tsv").open("wb") as f:
        for row in (src / "conceptnet_edges2nd.txt").read_bytes().splitlines():
            rel, a, b = row.split(b"\t")[:3]
            f.write(a.split(b"/")[0] + b"\t" + b.split(b"/")[0] + b"\n")


def build(p, src, out, raw, check):
    name, meta = next(iter(SOURCES[p].items()))
    dest = out / NAMES[p][0]
    if "members" in meta:
        archive(p, src / name, meta, out, check)
    elif p in ("CR", "AV"):
        b = (src / name).read_bytes()
        need(
            b[:4] == b"PK\x03\x04" and struct.unpack_from("<H", b, 8)[0] == 8, "CTR_ZIP"
        )
        start = 30 + sum(struct.unpack_from("<HH", b, 26))
        data = zlib.decompressobj(-15).decompress(b[start:], 2097152)
        prefix = b"".join(data.splitlines(keepends=True)[: 1024 + (p == "AV")])
        need(hashlib.sha256(prefix).hexdigest() == meta["prefix"], "CTR_PREFIX_SHA256")
        dest.write_bytes(prefix)
    elif p == "MP":
        os.rename(src / name, dest)
    elif p == "CI":
        import numpy as np
        from scipy.io import loadmat

        for key, file, cols in [
            ("rating", "ratings.tsv", [0, 1, 3]),
            ("trustnetwork", "trust.tsv", [0, 1]),
        ]:
            matrix = loadmat(src / (key + ".mat"))[key][:, cols]
            need(
                np.isfinite(matrix).all() and (matrix == matrix.astype(int)).all(),
                "CI_FORMAT",
            )
            if key == "rating":
                valid = matrix[:, 2] != 0
                need(len(matrix) == 284086 and valid.sum() == 284052, "CI_SCALE_COUNTS")
                matrix = matrix[valid]
            with (out / file).open("wb") as f:
                np.savetxt(f, matrix, delimiter="\t", fmt="%d")
    elif p == "RD":
        redial(src, out, check)
    elif p == "KS":
        from kuai_trace import trace

        trace(src, out, raw, check)
    sums = "".join(sha(out / n) + "  " + n + "\n" for n in NAMES[p])
    (out / "SHA256SUMS").write_bytes(sums.encode())
    inspect_inputs(out, NAMES[p])


def prepare(home, p, net, raw, check, emit):
    if any((home / "data/manual" / p / n).exists() for n in NAMES[p]):
        return "MANUAL"
    root = home / "data/verified52"
    root.mkdir(exist_ok=True, parents=True)
    target = root / p
    if target.exists():
        inspect_inputs(target, NAMES[p])
        return "CACHED"
    with tempfile.TemporaryDirectory(dir=root) as work:
        src = Path(work)
        out = src / "verified"
        out.mkdir()
        for name, meta in SOURCES[p].items():
            check()
            emit("SOURCE52", p, name)
            receive(net, meta, src / name, check)
        build(p, src, out, raw, check)
        check()
        os.rename(out, target)
    return "VERIFIED"
