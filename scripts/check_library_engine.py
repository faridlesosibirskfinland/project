from pathlib import Path
import os, sys, zipfile, io, json, tempfile, traceback, hashlib, shutil
import numpy as np, itertools

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "MAG_REAL/scripts"))
from library_engine import *
from boot import read

torch.set_num_threads(1)


def archive(n):
    p = ROOT / "data/mag_verified_cache" / n
    need(sha(p) == read(ROOT / "checked/inputs.json")["files"][n]["sha"], "INPUT")
    return zipfile.ZipFile(p)


def graph(path):
    with archive("KG.zip") as z:
        base = next(n[:-9] for n in z.namelist() if n.endswith("/last-fm/train.txt"))
        items = set()
        with (path / "train.inter").open("w") as f:
            print("user_id:token", "item_id:token", sep="\t", file=f)
            for line in list(itertools.islice(z.open(base + "train.txt"), 32)):
                u, *ids = line.decode().split()
                for i in ids[:30]:
                    items.add(i)
                    print(u, i, sep="\t", file=f)
        with (path / "train.link").open("w") as f:
            print("item_id:token", "entity_id:token", sep="\t", file=f)
            for i in sorted(items):
                print(i, i, sep="\t", file=f)
        with (path / "train.kg").open("w") as f:
            print(
                "head_id:token", "relation_id:token", "tail_id:token", sep="\t", file=f
            )
            for l in z.open(base + "kg_final.txt"):
                h, r, t = l.decode().split()
                if h in items or t in items:
                    print(h, r, t, sep="\t", file=f)


def ctr(path, p):
    import struct, zlib

    saved = (
        ROOT / "data/verified52" / p / read(ROOT / "MAG_REAL/scripts/names.json")[p][0]
    )
    if saved.is_file():
        with saved.open("rb") as file:
            rows = list(itertools.islice(file, 1024 + (p == "AV")))
    else:
        b = (ROOT / "data/q9" / p).read_bytes()
        off = 30 + sum(struct.unpack_from("<HH", b, 26))
        rows = (
            zlib.decompressobj(-15)
            .decompress(b[off:], 2097152)
            .splitlines(keepends=True)[: 1024 + (p == "AV")]
        )
    need(
        hashlib.sha256(b"".join(rows)).hexdigest()
        == next(iter(read(ROOT / "MAG_REAL/scripts/sources52.json")[p].values()))[
            "prefix"
        ],
        "CTR_PIN",
    )
    if p == "AV":
        rows = rows[1:]
    with (path / "train.inter").open("w") as f:
        for j, b in enumerate(rows):
            fields = b.decode().rstrip("\r\n").split("," if p == "AV" else "\t")
            if p == "AV":
                fields = fields[1:]
            if j == 0:
                print(
                    "label:float",
                    "user_id:token",
                    "item_id:token",
                    *["x%d:token" % k for k in range(len(fields) - 3)],
                    sep="\t",
                    file=f,
                )
            print(*(x or "MISSING" for x in fields), sep="\t", file=f)


def build(path, group):
    if group == "KL":
        return graph(path)
    if group in ("AV", "CR"):
        return ctr(path, group)
    with (path / "train.inter").open("w") as f:
        f.write("user_id:token\titem_id:token\ttimestamp:float\n")
        if group == "DG":
            with archive("DG.zip") as z:
                for s in z.open("diginetica/v2/train.csv"):
                    u, sid, i, t = s.decode().strip().split(",")
                    print(u + "_" + sid, i, int(t) - 1450000000, sep="\t", file=f)
        else:
            with archive("ML1.zip") as z:
                for line in z.open("ml-1m/ratings.dat"):
                    u, i, r, t = map(int, line.split(b"::"))
                    if u > 50:
                        break
                    if r >= 4:
                        print(u, i, t - 900000000, sep="\t", file=f)


def check(path, m):
    params = {"MAX_ITEM_LIST_LENGTH": 20} if m in SEQUENCE else {}
    w = Worker(path, m, 42, 128, params)
    try:
        before = [p.clone().detach() for p in w.model.parameters()]
        loss = w.epoch(lambda: False)
        need(
            any(not torch.equal(p, q) for p, q in zip(before, w.model.parameters())),
            "NO_UPDATE",
        )
        b = w.data.inter_feat[:4]
        fields = ["user_id"] + (
            ["item_id_list", "item_length"] if m in SEQUENCE else []
        )
        if m == "DCN-V2":
            fields = [k for k in b.interaction if k != "label"]
        query = Interaction({k: b[k] for k in fields})
        y = w.scores(query)
        if m == "DCN-V2":
            need(
                y.shape == (4,) and np.ptp(y) > 0 and y.min() >= 0 and y.max() <= 1,
                "CTR",
            )
        else:
            need(
                y.shape == (4, w.data.item_num - 1) and np.ptp(y, axis=1).min() > 0,
                "CONSTANT",
            )
        path_cp = path / "resume.pt"
        w.save(path_cp)
        second = w.epoch(lambda: False)
        y2 = w.scores(query)
        w.close()
        w = Worker(path, m, 42, 128, params)
        if m == "NeuMF":
            bad = path / "corrupt.pt"
            bad.write_bytes(path_cp.read_bytes()[:-1])
            try:
                w.restore(bad)
            except RuntimeError as err:
                need(str(err) == "CHECKPOINT_HASH", "WRONG_ERROR")
            else:
                raise AssertionError("CORRUPT_ACCEPTED")
        w.restore(path_cp)
        restored = w.epoch(lambda: False)
        replay = w.scores(query)
        need(
            np.allclose(restored, second, rtol=1e-6, atol=1e-7)
            and np.allclose(replay, y2, rtol=1e-6, atol=1e-7),
            "REPLAY_DRIFT",
        )
        if m == "NeuMF":
            counter = iter([False, False, True])
            try:
                w.epoch(lambda: next(counter))
            except InterruptedError:
                need(w.dirty, "NOT_DIRTY")
            else:
                raise AssertionError("CANCEL_IGNORED")
            try:
                w.save(path_cp)
            except RuntimeError as err:
                need(str(err) == "PARTIAL_EPOCH", "PARTIAL_ERROR")
            else:
                raise AssertionError("PARTIAL_SAVED")
            print("PASS mid-epoch cancellation, damaged and partial snapshots rejected")
        print(
            "PASS",
            m,
            len(w.data),
            y.shape,
            w.source,
            "resume_max_abs",
            float(np.max(abs(replay - y2))),
            flush=True,
        )
        return dict(
            method=m,
            train_rows=len(w.data),
            shape=list(y.shape),
            source=w.source,
            resume_max_abs=float(np.max(abs(replay - y2))),
            scope="TRAINING_CONTROL_ONLY",
        )
    finally:
        w.close()


if __name__ == "__main__":
    errors = []
    evidence = []
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        for group, names in [
            ("AV", {"DCN-V2"}),
            ("CR", {"DCN-V2"}),
            ("KL", KNOWLEDGE),
            ("ML1", GENERAL | (SEQUENCE - {"NARM", "SR-GNN"})),
            ("DG", {"NARM", "SR-GNN"}),
        ]:
            if os.getenv("ONLY") and group not in os.getenv("ONLY").split(","):
                continue
            print("PROFILE", group, flush=True)
            d = Path(tmp) / group
            (d / "train").mkdir(parents=True)
            build(d / "train", group)
            for m in sorted(names):
                try:
                    evidence.append(dict(check(d, m), profile=group))
                except Exception:
                    errors.append(m)
                    traceback.print_exc()
    if os.getenv("REPORT"):
        (ROOT / os.environ["REPORT"]).write_text(json.dumps(evidence, indent=2) + "\n")
    need(not errors, str(errors))
