"""Bounded conversions of operator-supplied real research data. No fixtures or executable imports."""

import csv, io, json, zipfile, re, itertools, collections, math
from pathlib import Path
import numpy as np
from boot import sha, need
from samples import encode, tokens

NAMES = json.loads(Path(__file__).with_name("names.json").read_text(encoding="utf-8"))


def required(p, m):
    if p == "RD":
        if m not in ("KBRD", "KGSF"):
            return []
        if m == "KBRD":
            return NAMES[p][:1]
    return NAMES.get(p, [])


def inspect_inputs(folder, files):
    if not files:
        return {}
    missing = [n for n in files if not (folder / n).is_file()]
    if missing:
        raise FileNotFoundError(" + ".join(missing))
    sums = folder / "SHA256SUMS"
    if not sums.is_file():
        raise FileNotFoundError("SHA256SUMS")
    known = {}
    for line in sums.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            need(re.fullmatch(r"[0-9a-f]{64}  [^/\\]+", line), "MANIFEST_FORMAT")
            need(line[66:] not in known, "MANIFEST_DUPLICATE")
            known[line[66:]] = line[:64]
    for n in files:
        f = folder / n
        need(
            not f.is_symlink()
            and f.stat().st_size > 0
            and n in known
            and sha(f) == known[n],
            "SHA256 " + n,
        )
    return {n: known[n] for n in files}


def lines(f, lim, sep="\t"):
    with f.open(encoding="utf-8-sig", newline="") as h:
        for row in itertools.islice(
            csv.reader(h, delimiter=sep, quoting=csv.QUOTE_NONE), lim
        ):
            if row:
                yield row


def index(rows, n):
    return {k: i for i, (k, _) in enumerate(collections.Counter(rows).most_common(n))}


def ctr(folder, p):
    it = lines(folder / NAMES[p][0], 1025, "," if p == "AV" else "\t")
    if p == "AV":
        hdr = next(it)
        need(hdr[:3] == ["id", "click", "hour"] and len(hdr) == 24, "AV_HEADER")
    rows = [r[1:] if p == "AV" else r for r in itertools.islice(it, 1024)]
    need(
        len(rows) == 1024 and all(len(r) == (23 if p == "AV" else 40) for r in rows),
        "CTR_TRAIN_1024",
    )
    return pack_clicks(rows)


def pack_clicks(rows):
    need(set(r[0] for r in rows) == {"0", "1"}, "CTR_LABELS")
    y = np.array([float(r[0]) for r in rows]).reshape(-1, 16)
    # Pack examples into rows, without treating them as actual people.
    codes = []
    for col in list(zip(*rows))[1:]:
        seen = {}
        codes.append([seen.setdefault(x, len(seen)) for x in col])
    return dict(
        mask=np.ones_like(y),
        R=y,
        clicks=y,
        fields=np.array(codes, dtype=np.int32).T.reshape(*y.shape, -1),
    )


def mind(folder):
    # Keep one full logged impression per scoring call. All clicks and histories are observed.
    news = {r[0]: r[1:5] for r in lines(folder / "news.tsv", 100000) if len(r) >= 5}
    records = []
    from datetime import datetime

    for i, r in enumerate(lines(folder / "behaviors.tsv", 12000)):
        need(len(r) == 5, "MIND_COLUMNS")
        tm = datetime.strptime(r[2], "%m/%d/%Y %I:%M:%S %p")
        shown = [x.rsplit("-", 1) for x in r[4].split()]
        if any(len(x) != 2 or x[1] not in ("0", "1") for x in shown):
            raise ValueError("MIND_TRAIN_LABELS")
        records.append((tm, i, r[3].split(), shown))
    return news_arrays(news,records)


def news_arrays(news,records):
    records.sort()
    views = collections.Counter()
    clicks = collections.Counter()
    keep = []
    for tm, _, hist, shown in records[len(records) // 3 :]:
        if (
            hist
            and 5 <= len(shown) <= 40
            and len(set(k for k, _ in shown)) == len(shown)
            and {v for k, v in shown} == {"0", "1"}
            and all(k in news for k in hist[-16:] + [k for k, _ in shown])
        ):
            keep.append((tm, hist[-16:], shown))
            if len(keep) == 32:
                break
    need(len(keep) >= 4, "MIND_NO_IMPRESSIONS")
    cutoff = keep[0][0]
    for tm, _, _, shown in records:
        if tm >= cutoff:
            break
        for k, v in shown:
            views[k] += 1
            clicks[k] += int(v)
    ids = {
        k: j
        for j, k in enumerate(
            dict.fromkeys(k for _, h, sh in keep for k in h + [i for i, _ in sh])
        )
    }
    n, b = len(keep), len(ids)
    mask = np.zeros((n, b))
    seen = np.zeros_like(mask)
    hit = np.zeros_like(mask)
    seq = np.full((n, 16), -1, dtype=int)
    for u, (_, hist, shown) in enumerate(keep):
        h = [ids[k] for k in hist]
        seq[u, -len(h) :] = h
        mask[u, h] = 1
        for i, v in shown:
            seen[u, ids[i]] = 1
            hit[u, ids[i]] = int(v)
    words = {}
    topics = {}

    def vec(k, length):
        a = np.zeros((b, length), int)
        for i, j in ids.items():
            terms = tokens(news[i][k])[:length]
            a[j, : len(terms)] = [words.setdefault(z, len(words) + 1) for z in terms]
        return a

    # Label-free features for each recorded exposure.
    title = vec(2, 12)
    abstract = vec(3, 20)
    topic = np.array([topics.setdefault(news[i][0], len(topics)) for i in ids])
    prev = np.array([clicks[i] for i in ids])
    tot = np.array([views[i] for i in ids])
    fields = np.stack(
        [np.broadcast_to(z, (n, b)) for z in (topic, prev, tot)]
        + [mask, mask @ (topic[:, None] == topic[None, :])],
        axis=-1,
    ).astype(float)
    return dict(
        mask=mask,
        seq=seq,
        title=title,
        abstract=abstract,
        text=encode([tokens(" ".join(news[k])) for k in ids]),
        topic=topic,
        clicks=hit,
        shown=seen,
        fields=fields,
        history_clicks=prev,
        impressions=tot,
    )


def matrix(rows):
    us = index((r[0] for r in rows), 64)
    it = index((r[1] for r in rows if r[0] in us), 160)
    need(len(us) >= 6 and len(it) >= 10, "INSUFFICIENT_REAL_ROWS")
    r = np.zeros((len(us), len(it)))
    last = np.zeros_like(r)
    for u, k, v, t in rows:
        if u in us and k in it:
            need(math.isfinite(v) and v > 0, "NONPOSITIVE_RATING")
            r[us[u], it[k]] = v
            last[us[u], it[k]] = t
    return dict(R=r, mask=(r > 0).astype(float), last=last), us, it


def playlists(folder):
    f = folder / NAMES["MP"][0]
    need(f.stat().st_size < 160000000, "MP_SIZE")
    src = json.loads(f.read_text(encoding="utf-8"))["playlists"]
    rows = []
    seen = set()
    for pl in src:
        u = pl["pid"]
        need(u not in seen, "REPEATED_PLAYLIST")
        seen.add(u)
        for j, q in enumerate(pl["tracks"]):
            need(
                j == q["pos"] and q["track_uri"].startswith("spotify:track:"),
                "MP_FIELDS",
            )
            rows.append((u, q["track_uri"], 1.0, j + 1))
    # Keep frequent tracks to preserve overlap between playlists.
    pool = index((r[1] for r in rows), 160)
    return matrix([r for r in rows if r[1] in pool])[0]


def orders(folder):
    idx = {}
    users = set()
    with (folder / "orders.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in itertools.islice(csv.DictReader(fh), 10000):
            if row["eval_set"] != "prior":
                continue
            u = row["user_id"]
            if u not in users and len(users) == 200:
                break
            users.add(u)
            idx[row["order_id"]] = (u, int(row["order_number"]))
    baskets = collections.defaultdict(lambda: collections.defaultdict(list))
    with (folder / "order_products__prior.csv").open(
        encoding="utf-8-sig", newline=""
    ) as fh:
        for row in csv.DictReader(fh):
            order = idx.get(row["order_id"])
            if order:
                baskets[order[0]][order[1]].append(row["product_id"])
    it = index((k for a in baskets.values() for g in a.values() for k in g), 160)
    packed = []
    for u, group in baskets.items():
        tail = [[it[k] for k in group[t] if k in it] for t in sorted(group)]
        tail = [g for g in tail if g][-12:]
        if len(tail) >= 2:
            packed.append(tail)
        if len(packed) >= 64:
            break
    need(len(packed) >= 5 and len(it) > 9, "IC_EMPTY_DOMAIN")
    o = np.zeros((len(packed), 12, len(it)))
    for a, items in enumerate(packed):
        for j, g in enumerate(items):
            o[a, j - len(items), g] = 1.0
    return dict(mask=o.max(1), R=o.max(1), orders=o)


def explicit(folder, p):
    def ratings(name):
        for q in lines(folder / name, 500000):
            need(len(q) >= 3 and 0 < float(q[2]) <= 5, "RATING_SCALE")
            yield (q[0], q[1], float(q[2]), 0)

    src = list(ratings(NAMES[p][0]))
    d, users, items = matrix(src)
    if p == "CI":
        g = np.zeros((len(users), len(users)))
        for r in lines(folder / "trust.tsv", 1000000):
            if (
                r[0] in users
                and r[1] in users
                and r[0] != r[1]
                and (len(r) == 2 or float(r[2]) > 0)
            ):
                g[users[r[0]], users[r[1]]] = 1
        need(g.any(), "CIAO_NO_TRUST")
        d["trust"] = g
    else:
        # Use the random panel for testing only. Propensities must be supplied for IPS.
        target = np.zeros_like(d["mask"])
        for u, i, v, _ in ratings(NAMES[p][1]):
            if u in users and i in items and not d["mask"][users[u], items[i]]:
                target[users[u], items[i]] = v
        need(target.any(), "YAHOO_NO_SHARED_DOMAIN")
        d["target"] = target
        # Item exposure frequency in the observed training panel, tagged as an estimate.
        d["prop"] = np.broadcast_to(
            (d["mask"].sum(0) + 1) / (len(users) + 2), target.shape
        ).copy()
    return d


def redial(folder, raw, d, words):
    # Reconstruct the exact catalogue indexing used by the registered ReDial reader.
    with zipfile.ZipFile(raw) as z:
        if "website-data/redial_dataset.zip" in z.namelist():
            z = zipfile.ZipFile(io.BytesIO(z.read("website-data/redial_dataset.zip")))
        freq = collections.Counter()
        for line in itertools.islice(z.open("train_data.jsonl"), 3500):
            for m in json.loads(line)["messages"]:
                freq.update(re.findall(r"@(\d+)", m["text"]))
    movie = index(freq, 160)
    need(len(movie) == d["mask"].shape[1], "ITEM_ALIGNMENT")
    edges = [
        (movie[r[0]], int(r[1]), int(r[2]))
        for r in lines(folder / "redial_kg.tsv", 300000)
        if r[0] in movie
    ]
    need(len({e[0] for e in edges}) >= 10, "RD_ALIGNMENT")
    d = dict(d, kg=np.array(edges[:8000], int))
    if words:
        vocab = {}
        items = []
        for r in lines(folder / "item_words.tsv", 150000):
            if r[0] in movie and (r[1] in vocab or len(vocab) < 256):
                items.append((movie[r[0]], vocab.setdefault(r[1], len(vocab))))
        v = np.zeros((len(movie), len(vocab)))
        g = np.zeros((len(vocab), len(vocab)))
        for i, j in items:
            v[i, j] = 1
        for a, b, *_ in lines(folder / "word_edges.tsv", 300000):
            if a in vocab and b in vocab:
                g[vocab[a], vocab[b]] = 1
        need(g.any() and (v @ g).any(), "NO_WORD_GRAPH")
        d.update(word_graph=g, item_words=v)
    return d


def kuai(folder, raw):
    # Explicit, precomputed output from an external KuaiSim run. Never load a model pickle.
    import tarfile

    desc = json.loads((folder / "kuaisim.json").read_text(encoding="utf-8-sig"))
    need(
        desc["source"] == "KuaiSim"
        and desc["version"]
        and re.fullmatch("[a-f0-9]{64}", desc["weights_sha256"]),
        "SIMULATOR_METADATA",
    )
    actions = [str(z) for z in desc["video_ids"]]
    need(5 <= len(actions) <= 160 and len(actions) == len(set(actions)), "KS_ACTIONS")
    states = []
    seen = set()
    with (folder / "transitions.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in itertools.islice(csv.DictReader(f), 512):
            key = (row["user_id"], row["video_id"], row["time_ms"])
            need(key not in seen and key[1] in actions, "KS_ID")
            seen.add(key)
            state, nxt, immed = (
                json.loads(row[x]) for x in ("state", "nextstate", "immediate")
            )
            need(
                1 <= len(state) == len(nxt) <= 256 and len(immed) == len(actions),
                "KS_DIM",
            )
            states.append(
                (state, nxt, immed, actions.index(key[1]), float(row["reward"]))
            )
    need(len(seen) >= 8, "KS_TRANSITIONS")
    with tarfile.open(raw, "r|gz") as archive:
        for item in archive:
            if item.name != "KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv":
                continue
            for t in csv.DictReader(
                (s.decode("utf-8-sig") for s in archive.extractfile(item))
            ):
                seen.discard((t["user_id"], t["video_id"], t["time_ms"]))
                if not seen:
                    break
            break
    need(not seen, "KS_TRACE_MISMATCH")
    state, nxt, immed, a, r = zip(*states)
    act = np.eye(len(actions))[list(a)]
    out = dict(
        state=np.array(state, float),
        nextstate=np.array(nxt, float),
        immediate=np.array(immed, float),
        action=act,
        reward=np.array(r),
        mask=act,
    )
    need(all(np.isfinite(v).all() for v in out.values()), "KS_NUMERIC")
    return dict(out, simulator="OFFLINE_KUAISIM_TRACE_ONLY")


def convert(p, folder, raw, base, m):
    if p == "MI":
        return mind(folder)
    if p in ("CR", "AV"):
        return ctr(folder, p)
    if p == "MP":
        return playlists(folder)
    if p == "IC":
        return orders(folder)
    if p in ("CI", "Y3"):
        return explicit(folder, p)
    if p == "RD" and m in ("KBRD", "KGSF"):
        return redial(folder, raw[0], base, m == "KGSF")
    if p == "KS":
        return kuai(folder, raw[0])
    return base
