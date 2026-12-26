"""Small TIGER mechanism control (arXiv:2305.05065). Hashed metadata, not the paper's encoder."""

import torch as T
from torch import nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path
from collections import Counter
from heldout import Request, fit
from boot import sha, need


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 12))
        self.dec = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, width))
        self.books = nn.Parameter(T.randn(3, 8, 12) * 0.08)

    def forward(self, x):
        z = self.enc(x)
        residual = z
        codes = []
        penalty = 0.0
        for book in self.books:
            ids = ((residual[:, None] - book) ** 2).sum(-1).argmin(-1)
            q = book[ids]
            codes.append(ids)
            penalty = (
                penalty
                + F.mse_loss(q, residual.detach())
                + 0.25 * F.mse_loss(residual, q.detach())
            )
            residual = residual - q.detach()
        return T.stack(codes, 1), F.mse_loss(
            self.dec(z - residual.detach()), x
        ) + penalty


def distinguish(codes):
    seen = Counter()
    result = []
    for row in codes:
        k = tuple(row)
        result.append([a + 8 * j for j, a in enumerate(k)] + [24 + seen[k]])
        seen[k] += 1
    return T.tensor(result)


class Generate(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.pad = size
        self.word = nn.Embedding(size + 2, 24, padding_idx=size)
        self.pos = nn.Embedding(96, 24)
        self.net = nn.Transformer(24, 4, 1, 1, 48, dropout=0, batch_first=True)
        self.head = nn.Linear(24, size)

    def forward(self, x, prefix):
        y = T.cat([x.new_full((len(x), 1), self.pad + 1), prefix], 1)

        def emb(t):
            return self.word(t) + self.pos(T.arange(t.shape[1]))

        mask = T.ones(len(y[0]), len(y[0]), dtype=T.bool).triu(1)
        return self.head(
            self.net(
                emb(x),
                emb(y),
                src_key_padding_mask=x == self.pad,
                memory_key_padding_mask=x == self.pad,
                tgt_mask=mask,
            )
        )

    @T.no_grad()
    def generate(self, x):
        # Greedy decoding; no candidate lookup, target token or prefix constraints.
        p = x[:, :0]
        for j in range(4):
            scores = self(x, p)[:, -1]
            start = j * 8
            end = start + 8 if j < 3 else self.pad
            p = T.cat([p, start + scores[:, start:end].argmax(1, keepdim=True)], 1)
        return p


def control(data, path, stop, seed=13):
    T.manual_seed(seed)
    text = T.tensor(data["text"], dtype=T.float32)
    need(T.isfinite(text).all() and (text.sum(1) > 0).all(), "MISSING_METADATA")
    sig = sha(Path(__file__))

    def optimize(tag, model, x, y, loss):
        n = len(x)
        req = Request(x.numpy().copy(), tuple(range(n)), (1,) * n, {})
        fit(
            tag + sig,
            model,
            req,
            y.numpy(),
            seed,
            4 if tag == "rq" else 32,
            32,
            loss,
            Path(str(path) + tag) if path else None,
            stop,
        )

    x = F.normalize(text)
    rq = Residual(x.shape[1])
    # Initialize each codebook on residuals, not an unrelated scale.
    with T.no_grad():
        residual = rq.enc(x)
        for book in rq.books:
            book.copy_(residual[T.randperm(len(x))[: len(book)]])
            for _ in range(10):
                cluster = T.cdist(residual, book).argmin(1)
                for k in range(len(book)):
                    if (cluster == k).any():
                        book[k].copy_(residual[cluster == k].mean(0))
            residual = residual - book[T.cdist(residual, book).argmin(1)]
    optimize("rq", rq, x, x, lambda idx: rq(x[idx])[1])
    raw = rq(x)[0].tolist()
    codes = distinguish(raw)
    size = 1 + int(codes.max())
    gen = Generate(size)
    pairs = []
    for seq, times in zip(data["seq"], data["clock"]):
        for item, ts in zip(seq, times):
            history = seq[(seq >= 0) & (times < ts)]
            if item >= 0 and len(history):
                pairs.append((codes[history].flatten(), codes[item]))
    need(len(pairs) > 32, "PAIRS")
    src = nn.utils.rnn.pad_sequence(
        [u for u, v in pairs], batch_first=True, padding_value=size
    )
    y = T.stack([v for u, v in pairs])
    optimize(
        "seq",
        gen,
        src,
        y,
        lambda i: F.cross_entropy(gen(src[i], y[i, :-1]).flatten(0, 1), y[i].flatten()),
    )
    generated = gen.generate(src)
    catalog = set(map(tuple, codes.tolist()))
    need(len(catalog) == len(x), "COLLISION")
    invalid = sum(tuple(row) not in catalog for row in generated.tolist())
    return generated.numpy(), dict(
        catalog=len(x),
        collisions=len(x) - len(set(map(tuple, raw))),
        generated=len(pairs),
        distinct=len(set(map(tuple, generated.tolist()))),
        invalid=invalid,
    )
