"""Small trainable sequence components. Zero is reserved for left padding."""

import torch as T
from torch import nn
from torch.nn import functional as F
from boot import need


class Next(nn.Module):
    def __init__(self, name, n, m, width=5, dim=16):
        super().__init__()
        self.name = name
        self.m = m
        self.e = nn.Embedding(m + 2, dim, padding_idx=0)
        if name in ("Caser", "FPMC"):
            self.user = nn.Embedding(n, dim)
        if name == "FPMC":
            self.pref = nn.Parameter(T.randn(m, dim) * 0.1)
            self.trans = nn.Parameter(T.randn(m, dim) * 0.1)
        elif name == "Caser":
            self.h = nn.ModuleList(
                nn.Conv2d(1, 4, (j, dim)) for j in range(1, width + 1)
            )
            self.v = nn.Conv2d(1, 2, (width, 1))
            self.mix = nn.Linear(4 * width + 2 * dim, dim)
            self.head = nn.Linear(2 * dim, m)
        elif name == "RepeatNet":
            self.gru = nn.GRU(dim, dim, batch_first=True)
            self.att = nn.ModuleList(
                nn.Sequential(nn.Linear(dim * 2, dim), nn.Tanh(), nn.Linear(dim, 1))
                for _ in range(3)
            )
            self.gate = nn.Linear(dim, 1)
            self.explore = nn.Linear(dim * 2, m)
        elif name == "BERT4Rec":
            self.pos = nn.Embedding(width + 1, dim)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(dim, 2, 4 * dim, 0.1, batch_first=True),
                2,
                enable_nested_tensor=False,
            )
        else:
            raise ValueError(name)

    def forward(self, u, x):
        need((x[:, -1] > 0).all(), "NO_HISTORY")
        if self.name == "FPMC":
            return self.user(u) @ self.pref.T + self.e(x[:, -1]) @ self.trans.T
        if self.name == "Caser":
            v = self.e(x)[:, None]
            feats = [F.relu(h(v)).flatten(2).amax(2) for h in self.h] + [
                self.v(v).flatten(1)
            ]
            return self.head(
                T.cat([self.user(u), F.relu(self.mix(T.cat(feats, 1)))], 1)
            )
        if self.name == "BERT4Rec":
            token = T.full_like(x[:, :1], self.m + 1)
            return self.masked(T.cat([x, token], 1))[:, -1]
        z = self.e(x)
        state = T.zeros_like(z[:, :1]).transpose(0, 1)
        states = []
        for i in range(x.shape[1]):
            _, h = self.gru(z[:, i : i + 1], state)
            state = T.where(x[None, :, i, None] != 0, h, state)
            states.append(state[0])
        h = T.stack(states, 1)
        att_input = T.cat([h, state[0][:, None].expand_as(h)], 2)
        a, b, c = [
            layer(att_input).squeeze(-1).masked_fill(x == 0, -T.inf).softmax(1)
            for layer in self.att
        ]
        p = self.gate((a[:, :, None] * h).sum(1)).sigmoid()
        repeat = h.new_zeros((len(x), self.m + 1)).scatter_add(1, x, b)[:, 1:]
        scores = self.explore(T.cat([state[0], (c[:, :, None] * h).sum(1)], 1))
        seen = repeat > 0
        need(not seen.all(1).any(), "CATALOG_EXHAUSTED")
        novel = scores.masked_fill(seen, -T.inf).softmax(1)
        return p * repeat + (1 - p) * novel, p

    def masked(self, x):
        f = self.e(x) + self.pos(T.arange(x.shape[1]))
        return self.encoder(f, src_key_padding_mask=x == 0) @ self.e.weight[1:-1].T

    def objective(self, u, x, y):
        if self.name == "BERT4Rec":
            items = T.cat([x, y[:, None] + 1], 1)
            hide = (T.rand(items.shape) < 0.2) & (items != 0)
            hide[T.arange(len(x)), T.randint(2, (len(x),)) + items.shape[1] - 2] = True
            logits = self.masked(items.masked_fill(hide, self.m + 1))
            return F.cross_entropy(logits[hide], items[hide] - 1)
        z = self(u, x)
        if self.name == "RepeatNet":
            return F.nll_loss(z[0].clamp_min(1.0e-20).log(), y)
        neg = T.randint(self.m - 1, (len(x),))
        neg += (neg >= y).long()
        a = T.arange(len(x))
        if self.name == "FPMC":
            return F.softplus(z[a, neg] - z[a, y]).mean()
        return (F.softplus(-z[a, y]) + F.softplus(z[a, neg])).mean()
