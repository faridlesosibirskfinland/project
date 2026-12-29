"""Independent impression partitions. Scores are functions of train labels and label-free requests only."""

from dataclasses import dataclass
import collections, math, hashlib, io, os, tempfile, struct, json
from pathlib import Path
import numpy as np
import torch as T
from torch import nn
from torch.nn import functional as F
from boot import need
from study_metrics import clicks, ranking

CTR = (
    "PriorCTR",
    "LR",
    "FM",
    "FFM",
    "Wide&Deep",
    "DeepFM",
    "DCN-V2",
    "AutoInt",
    "LightGBM",
)
NEWS = ("Random", "PastCTR", "TFIDF-Cos", "NRMS", "NAML", "LSTUR", "LambdaMART")


@dataclass(frozen=True)
class Request:
    features: np.ndarray
    keys: tuple
    sizes: tuple
    context: dict

    def __post_init__(self):
        need(
            len(self.keys) == len(set(self.keys)) == len(self.sizes)
            and min(self.sizes) > 0
            and sum(self.sizes) == len(self.features),
            "IMPRESSIONS",
        )
        self.features.setflags(write=False)
        for a in self.context.values():
            a.setflags(write=False)


def validate(train, y, query):
    need(not set(train.keys).intersection(query.keys), "OVERLAP")
    need(
        y.ndim == 1 and len(y) == len(train.features) and set(np.unique(y)) == {0, 1},
        "TRAIN_LABELS",
    )
    need(train.features.shape[1:] == query.features.shape[1:], "FIELDS")


def bounds(times):
    times = np.asarray(times)
    need(len(times) >= 10 and (times[:-1] <= times[1:]).all(), "ORDER")
    a, b = np.searchsorted(times, times[[len(times) * 6 // 10, len(times) * 8 // 10]])
    need(0 < a < b < len(times), "TIME_GROUPS")
    return int(a), int(b)


def ctr_data(rows, times=None):
    n = len(rows)
    a, b = bounds(range(n) if times is None else times)
    need(times is None or len(times) == n, "CLOCK_LENGTH")
    voc = [{} for _ in rows[0][1:]]
    X = np.zeros((n, len(voc)), np.int64)
    offset = 0
    for j, d in enumerate(voc):
        for i, row in enumerate(rows):
            need(len(row) == len(voc) + 1, "COLUMNS")
            v = row[j + 1]
            if i < a:
                d.setdefault(v, len(d) + 1)
            X[i, j] = offset + d.get(v, 0)
        offset += len(d) + 1

    def part(i, j):
        return Request(
            X[i:j].copy(),
            tuple(range(i, j)),
            (1,) * (j - i),
            {"width": np.array(offset)},
        ), np.array([int(r[0]) for r in rows[i:j]])

    return part(0, a), part(a, b), part(b, n)


class Crossing(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(2))

    def forward(self, x):
        z = x
        for layer in self.layers:
            z = z + x * layer(z)
        return z


class Ads(nn.Module):
    def __init__(self, name, width, fields, k=8):
        super().__init__()
        self.name = name
        self.linear = nn.Embedding(width, 1)
        self.bias = nn.Parameter(T.zeros(()))
        nn.init.zeros_(self.linear.weight)
        if name == "LR":
            return
        self.emb = nn.Embedding(width, k * fields if name == "FFM" else k)
        nn.init.normal_(self.emb.weight, std=0.03)
        if name == "FFM":
            self.register_buffer("pairs", T.tril_indices(fields, fields, -1))
        if name in ("Wide&Deep", "DeepFM", "DCN-V2"):
            self.deep = nn.Sequential(
                nn.Linear(fields * k, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 1),
            )
        if name == "DCN-V2":
            self.cross = Crossing(fields * k)
        if name == "AutoInt":
            self.att = nn.ModuleList(
                nn.MultiheadAttention(k, 2, batch_first=True) for i in range(2)
            )
        if name in ("DCN-V2", "AutoInt"):
            self.head = nn.Linear(fields * k, 1)

    def forward(self, x, values=None):
        linear = self.linear(x)
        if values is not None:
            linear = linear * values.unsqueeze(-1)
        z = linear.sum(1).ravel() + self.bias
        if self.name == "LR":
            return z
        emb = self.emb(x)
        if values is not None:
            emb = emb * values.unsqueeze(-1)
        if self.name == "FFM":
            i, j = self.pairs
            e = emb.reshape(len(x), x.shape[1], x.shape[1], -1)
            return z + (e[:, i, j] * e[:, j, i]).sum((1, 2))
        if self.name in ("FM", "DeepFM"):
            z = z + 0.5 * (emb.sum(1).square() - emb.square().sum(1)).sum(1)
        if hasattr(self, "deep"):
            z = z + self.deep(emb.flatten(1)).ravel()
        if self.name == "DCN-V2":
            z = z + self.head(self.cross(emb.flatten(1))).ravel()
        if self.name == "AutoInt":
            for att in self.att:
                emb = F.relu(emb + att(emb, emb, emb, need_weights=False)[0])
            z = z + self.head(emb.flatten(1)).ravel()
        return z


class Interrupted(InterruptedError):
    pass


def checkpoint(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            buf = io.BytesIO()
            T.save(data, buf)
            f.write(hashlib.sha256(buf.getbuffer()).digest())
            f.write(buf.getbuffer())
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def fit(name, model, train, y, seed, epochs, batch, loss, location, stop):
    need(epochs > 0 and batch > 0, "BUDGET")
    # CPU-only optimizer. Snapshot includes the next batch, not the last completed one.
    h = hashlib.sha256(
        repr(
            (
                name,
                seed,
                epochs,
                batch,
                train.keys,
                train.sizes,
                T.__version__,
                np.__version__,
            )
        ).encode()
    )
    h.update(Path(__file__).read_bytes())
    for arr in (train.features, y, *train.context.values()):
        h.update(repr((arr.shape, arr.dtype.str)).encode())
        h.update(arr.tobytes())
    pin = h.hexdigest()
    opt = T.optim.Adam(model.parameters(), lr=0.003)
    start = 0
    n = len(train.keys)
    steps = math.ceil(n / batch)
    if location and Path(location).exists():
        data = Path(location).read_bytes()
        need(data[:32] == hashlib.sha256(data[32:]).digest(), "CHECKPOINT_HASH")
        saved = T.load(io.BytesIO(data[32:]), weights_only=True, map_location="cpu")
        need(saved["pin"] == pin, "CHECKPOINT_INPUT")
        model.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        T.set_rng_state(saved["rng"])
        start = saved["next"]
        need(0 <= start <= epochs * steps, "STEP")
    model.train()
    for epoch in range(start // steps, epochs):
        order = np.random.default_rng([seed, epoch]).permutation(n)
        for j in range(steps):
            i = epoch * steps + j
            if i < start:
                continue
            if stop():
                raise Interrupted()
            ids = order[j * batch : (j + 1) * batch]
            opt.zero_grad()
            value = loss(ids)
            need(T.isfinite(value).item(), "OBJECTIVE")
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            if location:
                checkpoint(
                    location,
                    dict(
                        pin=pin,
                        net=model.state_dict(),
                        opt=opt.state_dict(),
                        next=i + 1,
                        rng=T.get_rng_state(),
                    ),
                )
    model.eval()


def boost(train, y, q, rank, seed, rounds):
    from mag_numeric import load_booster

    lib = load_booster()
    ds = lib.Dataset(
        train.features,
        label=y,
        group=list(train.sizes) if rank else None,
        categorical_feature=[] if rank else list(range(train.features.shape[1])),
    )
    params = dict(
        objective="lambdarank" if rank else "binary",
        verbosity=-1,
        seed=seed,
        deterministic=True,
        force_col_wise=True,
        num_threads=1,
        min_data_in_leaf=2,
        num_leaves=15,
    )
    return lib.train(params, ds, num_boost_round=rounds).predict(
        q.features, num_threads=1
    )


def predict(name, train, y, q, seed, epochs, batch, location=None, stop=lambda: False):
    validate(train, y, q)
    need(name in CTR + NEWS and epochs > 0 and batch > 0, "MODEL")
    if stop():
        raise Interrupted()
    if name == "PriorCTR":
        return np.full(len(q.features), y.mean())
    if name == "LightGBM":
        return boost(train, y, q, False, seed, epochs)
    if name == "LambdaMART":
        return boost(train, y, q, True, seed, epochs)
    with T.random.fork_rng(devices=[]):
        T.default_generator.manual_seed(seed)
        if name in NEWS:
            return news_score(name, train, y, q, seed, epochs, batch, location, stop)
        size = int(train.context["width"])
        need(
            size == int(q.context["width"])
            and all(
                0 <= z.features.min() <= z.features.max() < size for z in (train, q)
            ),
            "VOCAB",
        )
        model = Ads(name, size, train.features.shape[1])

        def loss(i):
            return F.binary_cross_entropy_with_logits(
                model(T.tensor(train.features[i])), T.tensor(y[i], dtype=T.float32)
            )

        fit(name, model, train, y, seed, epochs, batch, loss, location, stop)
        with T.no_grad():
            return np.concatenate(
                [
                    model(T.tensor(q.features[i : i + batch])).sigmoid().numpy()
                    for i in range(0, len(q.features), batch)
                ]
            )


def mind_data(path, limit=None):
    """Split whole impressions by timestamp. Never select records by label."""
    import datetime, csv, itertools, re

    with (path / "behaviors.tsv").open(encoding="utf8") as f:
        events = []
        for key, u, t, h, s in itertools.islice(
            csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE), limit
        ):
            when = datetime.datetime.strptime(t, "%m/%d/%Y %I:%M:%S %p")
            items = [v.rsplit("-", 1) for v in s.split()]
            need(
                len(items) > 0 and len(set(k for k, y in items)) == len(items),
                "CANDIDATES",
            )
            events.append((when, key, u, h.split()[-32:], items))
    events.sort()
    a, b = bounds([r[0] for r in events])
    need(len({r[1] for r in events}) == len(events), "DUPLICATE_IMPRESSION")
    used = {k for _, _, _, h, s in events for k in h + [i for i, v in s]}
    news = {}
    with (path / "news.tsv").open(encoding="utf8") as f:
        for line in f:
            i, category, sub, title, abstract = line.rstrip("\n").split("\t")[:5]
            if i in used:
                news[i] = [category, sub] + [
                    re.findall(r"\w+", text.lower())[:length]
                    for text, length in [(title, 16), (abstract, 24)]
                ]
    need(used == set(news), "MISSING_NEWS")
    trained = sorted({k for _, _, _, h, s in events[:a] for k in h + [i for i, v in s]})
    users = {u: i + 1 for i, u in enumerate(sorted(set(r[2] for r in events[:a])))}
    docs = collections.Counter(w for k in trained for w in set(news[k][2]))
    words = {
        w: i + 2
        for i, w in enumerate(
            sorted({w for k in trained for w in news[k][2] + news[k][3]})
        )
    }
    cat = [
        {v: i + 1 for i, v in enumerate(sorted({news[k][j] for k in trained}))}
        for j in range(2)
    ]
    seen = collections.Counter()
    hits = collections.Counter()

    def part(start, end, fit):
        rows = events[start:end]
        ids = {
            k: j + 1
            for j, k in enumerate(
                sorted({k for _, _, _, h, s in rows for k in h + [i for i, v in s]})
            )
        }
        seq = np.zeros((len(rows), 32), np.int64)
        tit = np.zeros((len(ids) + 1, 16), np.int64)
        abstract = np.zeros((len(ids) + 1, 24), np.int64)
        topics = np.zeros((len(ids) + 1, 2), np.int64)
        for k, j in ids.items():
            for n, mat in enumerate((tit, abstract)):
                tokens = news[k][2 + n]
                mat[j, : len(tokens)] = [words.get(w, 1) for w in tokens]
            topics[j] = [c.get(news[k][n], 0) for n, c in enumerate(cat)]
        keys = []
        sizes = []
        y = []
        fields = []
        articles = []
        who = []
        pending = []
        last = None
        for j, (when, key, u, h, shown) in enumerate(rows):
            if last != when and fit:
                for k, v in pending:
                    seen[k] += 1
                    hits[k] += v
                pending.clear()
            last = when
            keys.append(key)
            sizes.append(len(shown))
            who.append(users.get(u, 0))
            seq[j, : len(h)] = [ids[k] for k in h]
            for k, v in shown:
                articles.append(ids[k])
                y.append(int(v))
                fields.append(
                    [
                        (hits[k] + 1) / (seen[k] + 2),
                        seen[k],
                        int(k in h),
                        sum(news[k][0] == news[z][0] for z in h),
                    ]
                )
                if fit:
                    pending.append((k, int(v)))
        for k, v in pending:
            seen[k] += 1
            hits[k] += v
        idf = np.zeros(len(words) + 2)
        for w, i in words.items():
            idf[i] = math.log((1 + len(trained)) / (1 + docs[w])) + 1
        context = dict(
            title=tit,
            abstract=abstract,
            topics=topics,
            seq=seq,
            user=np.array(who),
            articles=np.array(articles),
            idf=idf,
            shape=np.array(
                [len(words) + 2, len(users) + 1, len(cat[0]) + 1, len(cat[1]) + 1]
            ),
        )
        return Request(np.array(fields), tuple(keys), tuple(sizes), context), np.array(
            y
        )

    return part(0, a, True), part(a, b, False), part(b, len(events), False)


class NewsNet(nn.Module):
    def __init__(self, name, shape, k=16):
        super().__init__()
        self.name = name
        voc, users, cats, subs = map(int, shape)
        self.word = nn.Embedding(voc, k, padding_idx=0)
        self.category = nn.Embedding(cats, k, padding_idx=0)
        self.sub = nn.Embedding(subs, k, padding_idx=0)
        self.user = nn.Embedding(users, k, padding_idx=0)
        self.att = nn.MultiheadAttention(k, 2, batch_first=True)
        self.history = nn.MultiheadAttention(k, 2, batch_first=True)
        self.pool = nn.ModuleList(
            nn.Sequential(nn.Linear(k, k), nn.Tanh(), nn.Linear(k, 1)) for _ in range(4)
        )
        self.conv = nn.ModuleList(nn.Conv1d(k, k, 3, padding=1) for _ in range(2))
        self.gru = nn.GRU(k, k, batch_first=True)

    def forward(self, data, index):
        c = data.context
        seq = c["seq"][index]
        offsets = np.r_[0, np.cumsum(data.sizes)]
        positions = np.concatenate(
            [np.arange(offsets[i], offsets[i + 1]) for i in index]
        )
        articles = c["articles"][positions]
        unique, inv = np.unique(np.r_[seq.ravel(), articles], return_inverse=True)

        def pool(z, valid, i):
            s = self.pool[i](z).squeeze(-1).masked_fill(~valid, -1e8)
            return (z * (s.softmax(1) * valid).unsqueeze(-1)).sum(1)

        def attend(layer, z, valid):
            mask = ~valid
            mask[~valid.any(1), 0] = False
            return layer(z, z, z, key_padding_mask=mask, need_weights=False)[0]

        def text(key, i):
            ids = T.tensor(c[key][unique])
            valid = ids != 0
            z = self.word(ids)
            if self.name == "NRMS":
                z = attend(self.att, z, valid)
            else:
                z = F.relu(self.conv[i](z.transpose(1, 2)).transpose(1, 2))
            return pool(z, valid, i)

        item = text("title", 0)
        if self.name != "NRMS":
            topics = T.tensor(c["topics"][unique])
            cat = self.category(topics[:, 0])
            sub = self.sub(topics[:, 1])
            if self.name == "NAML":
                z = T.stack([item, text("abstract", 1), cat, sub], 1)
                item = pool(z, z.abs().sum(-1) > 0, 2)
            else:
                item = item + cat + sub
        history = item[T.tensor(inv[: seq.size].reshape(seq.shape))]
        valid = T.tensor(seq != 0)
        if self.name == "LSTUR":
            init = self.user(T.tensor(c["user"][index]))
            z = self.gru(history, init[None])[0]
            lengths = valid.sum(1)
            user = T.where(
                (lengths > 0)[:, None],
                z[T.arange(len(index)), (lengths - 1).clamp(min=0)],
                init,
            )
        else:
            if self.name == "NRMS":
                history = attend(self.history, history, valid)
            user = pool(history, valid, 3)
        lengths = T.tensor(np.array(data.sizes)[index])
        return (
            user.repeat_interleave(lengths, dim=0) * item[T.tensor(inv[seq.size :])]
        ).sum(1), positions


def news_score(name, train, y, q, seed, epochs, batch, location, stop):
    if name == "Random":
        return np.random.default_rng(seed).random(len(q.features))
    if name == "PastCTR":
        return q.features[:, 0].copy()
    if name == "TFIDF-Cos":
        import scipy.sparse as sp

        def normalize_rows(z):
            return (
                sp.diags(
                    1
                    / np.maximum(
                        1e-14, np.sqrt(np.asarray(z.multiply(z).sum(1)).ravel())
                    )
                )
                @ z
            )

        c = q.context
        rows, cols = np.nonzero(c["title"])
        ids = c["title"][rows, cols]
        z = normalize_rows(
            sp.csr_matrix(
                (c["idf"][ids], (rows, ids)), shape=(len(c["title"]), len(c["idf"]))
            )
        )
        rows, cols = np.nonzero(c["seq"])
        h = sp.csr_matrix(
            (np.ones(len(rows)), (rows, c["seq"][rows, cols])),
            shape=(len(q.keys), len(c["title"])),
        )
        u = normalize_rows(h @ z)
        return np.asarray(
            u[np.repeat(np.arange(len(q.keys)), q.sizes)]
            .multiply(z[c["articles"]])
            .sum(1)
        ).reshape(-1)
    model = NewsNet(name, train.context["shape"])

    def loss(i):
        s, pos = model(train, i)
        return F.binary_cross_entropy_with_logits(s, T.tensor(y[pos], dtype=T.float32))

    fit(name, model, train, y, seed, epochs, batch, loss, location, stop)
    with T.no_grad():
        return np.concatenate(
            [
                model(q, np.arange(i, min(i + batch, len(q.keys))))[0].numpy()
                for i in range(0, len(q.keys), batch)
            ]
        )


def evaluate(name, q, y, scores):
    need(
        len(y) == len(q.features) == len(scores) and np.isfinite(scores).all(), "OUTPUT"
    )
    if name in CTR:
        return clicks(y, scores)
    rows = []
    offset = 0
    for n in q.sizes:
        sl = slice(offset, offset + n)
        offset += n
        t = np.flatnonzero(y[sl])
        if not len(t):
            continue
        # Tie order by article ID, never by display position.
        ids = q.context["articles"][sl]
        order = np.lexsort((ids, -scores[sl]))
        rr = np.mean(1 / (1 + np.flatnonzero(y[sl][order])))
        a = ranking(ids, scores[sl], ids[t], 10)
        from scipy.stats import rankdata

        auc = clicks(y[sl], rankdata(scores[sl]) / n)["auc"]
        rows.append((a["ndcg"], rr, auc))
    need(rows, "NO_CLICKS")
    return dict(
        ndcg=float(np.mean([r[0] for r in rows])),
        mrr=float(np.mean([r[1] for r in rows])),
        auc=float(np.mean([r[2] for r in rows if r[2] is not None]))
        if any(r[2] is not None for r in rows)
        else None,
        impressions=len(q.keys),
        with_hits=len(rows),
        with_two_classes=sum(r[2] is not None for r in rows),
    )
