"""Model components for independent tests. Diagnostic dimensions, no production defaults."""

import torch as T
from torch import nn
from torch.nn import functional as F
from boot import need


class Causal(nn.Module):
    def __init__(self, name, items, length, rank=16):
        super().__init__()
        self.item = nn.Embedding(items + 1, rank, padding_idx=0)
        if name == "SASRec":
            self.pos = nn.Embedding(length, rank)
            self.blocks = nn.ModuleList(
                nn.TransformerEncoderLayer(
                    rank, 2, 2 * rank, 0.2, batch_first=True, norm_first=True
                )
                for _ in range(2)
            )
            self.norm = nn.LayerNorm(rank)
        else:
            need(name == "GRU4Rec", "NAME")
            self.gru = nn.GRU(rank, rank, batch_first=True)
            self.out = nn.Linear(rank, items)

    def forward(self, ids):
        pad = ids == 0
        need(
            not pad[:, 0].any() and not (pad[:, :-1] & ~pad[:, 1:]).any(),
            "RIGHT_PADDING",
        )
        x = self.item(ids)
        if hasattr(self, "gru"):
            return self.out(self.gru(x)[0])
        n = ids.shape[1]
        x = x + self.pos(T.arange(n, device=x.device))
        mask = T.ones((n, n), dtype=T.bool, device=x.device).triu(1)
        for block in self.blocks:
            x = block(x, src_mask=mask, src_key_padding_mask=pad)
        return self.norm(x) @ self.item.weight[1:].T

    def loss(self, ids):
        logits = self(ids[:, :-1])
        truth = ids[:, 1:] - 1
        good = truth >= 0
        need(good.any(), "NO_TRANSITIONS")
        scores = logits[good]
        labels = truth[good].unsqueeze(1)
        pos = scores.gather(1, labels)
        if hasattr(self, "gru"):
            neg = scores[:, labels.flatten()]
            return (T.sigmoid(neg - pos) + T.sigmoid(neg.square())).mean()
        neg = T.randint(scores.shape[1] - 1, labels.shape, device=labels.device)
        neg = neg + (neg >= labels).long()
        return (F.softplus(-pos) + F.softplus(scores.gather(1, neg))).mean()


class Multinomial(nn.Module):
    def __init__(self, m, vae):
        super().__init__()
        self.vae = vae
        self.enc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(m, 32),
            nn.Tanh(),
            nn.Linear(32, 16 if vae else 8),
        )
        self.dec = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, m))

    def forward(self, x):
        z = self.enc(F.normalize(x))
        kl = x.new_zeros(len(x))
        if self.vae:
            mu, logvar = z.chunk(2, dim=1)
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1)
            z = mu + T.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        return self.dec(z), kl

    def loss(self, x, step, warmup, cap):
        need(0 <= step and warmup > 0 and 0 <= cap <= 1, "SCHEDULE")
        logits, kl = self(x)
        return (
            -(F.log_softmax(logits, 1) * x).sum(1) + min(cap, step / warmup) * kl
        ).mean()


class NeuMF(nn.Module):
    def __init__(self, n, m):
        super().__init__()
        self.gmf = nn.ModuleList([nn.Embedding(n, 8), nn.Embedding(m, 8)])
        self.deep = nn.ModuleList([nn.Embedding(n, 16), nn.Embedding(m, 16)])
        self.mlp = nn.Sequential(
            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU()
        )
        self.head = nn.Linear(16, 1)

    def forward(self, u, i):
        gm = self.gmf[0](u) * self.gmf[1](i)
        deep = self.mlp(T.cat([self.deep[0](u), self.deep[1](i)], dim=-1))
        return self.head(T.cat([gm, deep], dim=-1)).squeeze(-1)
