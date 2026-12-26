"""Experimental full-matrix training kernels for small-data numerical controls.
No test loader or approval flag. Input tensors are constructed from training records only.
"""

import numpy as np
from pathlib import Path
import torch as T
from torch import nn
from torch.nn import functional as F
from boot import need, sha
from heldout import Request, fit


def norm(x):
    return x / (x.sum(1, keepdim=True) * x.sum(0, keepdim=True)).clamp_min(1).sqrt()


def symmetric(x):
    n, m = x.shape
    a = x.new_zeros(n + m, n + m)
    a[:n, n:] = x
    a[n:, :n] = x.T
    return norm(a)


def softloss(scores, x):
    return -(scores.log_softmax(1) * x).sum(1).mean()


def pair(scores, x):
    u, i = T.where(x > 0)
    need(len(i) > 0 and (x[u] == 0).any(1).all(), "NEGATIVE_POOL")
    j = T.multinomial((x[u] == 0).float(), 1).flatten()
    return F.softplus(scores[u, j] - scores[u, i]).mean()


def kg(x, k):
    w = F.normalize(x) @ F.normalize(x).T
    v, i = w.topk(min(k, len(x)))
    return norm(T.zeros_like(w).scatter(1, i, v.clamp_min(0)))


class Model(nn.Module):
    def __init__(self, name, train, rank):
        super().__init__()
        self.name = name
        self.d = {
            k: T.tensor(x, dtype=T.float64 if k == "clock" else T.float32)
            for k, x in train.items()
        }
        x = self.d["x"]
        n, m = x.shape
        self.r = rank

        def param(n):
            return nn.Parameter(T.randn(n, rank) * 0.1)

        self.u = param(n)
        self.i = param(m)
        self.bias = nn.Parameter(T.zeros(m))
        if name == "TextEncoder-Cos":
            self.encoder = nn.Sequential(
                nn.Linear(self.d["text"].size(1), 2 * rank),
                nn.ReLU(),
                nn.Linear(2 * rank, rank),
            )
        elif name == "DREAM":
            self.rnn = nn.GRU(rank, rank, batch_first=True)
        elif name == "STAN":
            self.hour = nn.Embedding(169, rank)
            self.qkv = nn.Linear(rank, 3 * rank)
            self.geo = nn.Linear(2, 1)
            self.temporal = nn.Linear(2, 1)
            self.a = nn.Linear(rank, rank)
            pos = T.deg2rad(self.d["coords"])
            lat, lon = pos.T
            self.km = (
                T.cdist(
                    T.stack(
                        (lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), 1
                    ),
                    T.stack(
                        (lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), 1
                    ),
                )
                * 3185.5
            )
            self.km = 12742 * T.asin((self.km / 6371).clamp(0, 1))
        elif name in ("SocialMF", "TrustSVD"):
            self.userbias = nn.Parameter(T.zeros(n))
            self.h = param(m)
            self.w = param(n)
        elif name == "VBPR":
            f = self.d["images"].size(1)
            self.visual = nn.Linear(f, rank, bias=False)
            self.visbias = nn.Linear(f, 1, bias=False)
            self.theta = param(n)
        elif name in ("MMGCN", "FREEDOM"):
            self.proj = nn.ModuleList(
                nn.Linear(self.d[k].size(1), rank) for k in ("images", "language")
            )
            self.users = nn.ParameterList(param(n) for _ in self.proj)
            self.layers = nn.ModuleList(
                nn.ModuleList(nn.Linear(rank * 2, rank) for j in range(2))
                for _ in self.proj
            )
            if name == "FREEDOM":
                self.frozen = 0.1 * kg(self.d["images"], 10) + 0.9 * kg(
                    self.d["language"], 10
                )
        elif name == "MBGCN":
            self.weight = nn.Parameter(T.zeros(len(self.d["events"]) + 1))
            self.maps = nn.ModuleList(
                nn.Linear(rank, rank) for _ in range(len(self.weight))
            )
        elif name in ("EMCDR", "CoNet"):
            self.us = param(n)
            self.isrc = param(self.d["source"].size(1))
            self.mapping = nn.Sequential(
                nn.Linear(rank, 2 * rank), nn.Tanh(), nn.Linear(2 * rank, rank)
            )
            self.layers = nn.ModuleList(nn.Linear(2 * rank, rank) for _ in range(2))
            self.cross = nn.Linear(rank, rank, bias=False)
            self.readout = nn.ModuleList(nn.Linear(rank, 1) for _ in range(2))
        elif name == "GroupIM":
            self.encode = nn.Sequential(
                nn.Linear(m, rank), nn.Tanh(), nn.Linear(rank, rank), nn.Tanh()
            )
            self.att = nn.Linear(rank, 1)
            self.mi = nn.Bilinear(rank, rank, 1)
        elif name == "GC-MC":
            self.src = param(5 * n)
            self.dst = param(5 * m)
            self.project = nn.Linear(rank, rank)
            self.dec = nn.Parameter(T.randn(5, rank, rank) * 0.1)
        else:
            raise ValueError(name)

    def forward(self):
        d = self.d
        x = d["x"]
        u = self.u
        i = self.i
        n, m = x.shape
        r = self.r
        name = self.name
        if name == "TextEncoder-Cos":
            item = (
                F.normalize(self.encoder(d["text"])) * (d["text"].sum(1) > 0)[:, None]
            )
            y = F.normalize(x @ item) @ item.T
            return y, softloss(y * 10, x)
        if name == "DREAM":
            orders = d["orders"]
            mask = orders.sum(2) > 0
            # Only non-empty baskets enter the recurrent state. Targets are shifted.
            need((mask.sum(1) > 1).any(), "NO_BASKET_PAIR")
            sequences = [row[a] for row, a in zip(orders, mask) if a.any()]
            seq = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
            h = (
                (seq[:, :, :, None] * i)
                .masked_fill(seq[:, :, :, None] == 0, -T.inf)
                .amax(2)
            )
            h = T.where(T.isfinite(h), h, 0.0)
            out = self.rnn(h)[0] @ i.T
            valid = seq[:, 1:].sum(2) > 0
            loss = pair(out[:, :-1][valid], seq[:, 1:][valid])
            return out[T.arange(len(out)), (seq.sum(2) > 0).sum(1) - 1], loss
        if name == "STAN":
            seq = d["seq"].long()
            valid = seq >= 0
            s = seq.clamp_min(0)
            t = d["clock"].double() / 3600
            need((valid.sum(1) > 1).any(), "NO_HISTORY")
            z = i[s] + self.hour((t.long() % 168) + 1) + u[:, None]
            q, k, v = self.qkv(z).chunk(3, -1)

            def intervals(a):
                f = (a / (1 + a)).float()
                return T.stack([1 - f, f], -1)

            g = self.geo(intervals(self.km[s[:, :, None], s[:, None, :]])).squeeze(-1)
            dt = self.temporal(
                intervals((t[:, :, None] - t[:, None, :]).abs())
            ).squeeze(-1)
            causal = T.ones(seq.shape[1], seq.shape[1], dtype=T.bool).tril()
            weights = (
                (q @ k.transpose(1, 2) / r**0.5 + g + dt)
                .masked_fill(~(causal & valid[:, None, :]), -1e8)
                .softmax(-1)
            )
            states = (weights @ v) * valid[:, :, None]
            relevance = self.a(states) @ i.T + self.geo(intervals(self.km[s])).squeeze(
                -1
            )
            scores = (relevance * valid[:, :, None]).cumsum(1)
            transitions = valid[:, 1:] & valid[:, :-1] & (t[:, 1:] > t[:, :-1])
            return scores[:, -1], F.cross_entropy(
                scores[:, :-1][transitions], s[:, 1:][transitions]
            )
        if name in ("TrustSVD", "SocialMF"):
            g = d["trust"]
            obs = x > 0
            a = obs.float()
            if name == "SocialMF":
                connected = g.sum(1) > 0
                avg = F.normalize(g, p=1) @ u
                y = 1 + 4 * T.sigmoid(u @ i.T)
                return y, F.mse_loss(y[obs], x[obs]) + 0.1 * (
                    avg[connected] - u[connected]
                ).square().sum(1).mean()
            factor = lambda a: a.sum(1, keepdim=True).clamp_min(1).rsqrt()
            z = u + factor(a) * (a @ self.h) + factor(g) * (g @ self.w)
            y = x[obs].mean() + self.userbias[:, None] + self.bias + z @ i.T
            reg = sum(
                (factor(b) * v.square()).sum()
                for b, v in ((a, u), (a.T, i), (a.T, self.h), (g.T, self.w))
            )
            return y, F.mse_loss(y[obs], x[obs]) + 0.1 * (
                (u @ self.w.T - g)[g > 0]
            ).square().mean() + 0.001 * reg
        if name == "VBPR":
            f = d["images"]
            y = u @ i.T + self.bias + self.theta @ self.visual(f).T + self.visbias(f).T
        if name in ("MMGCN", "FREEDOM"):
            features = [p(d[k]) for p, k in zip(self.proj, ("images", "language"))]
            if name == "MMGCN":
                a = symmetric(x)
                y = 0
                for U, I, layers in zip(self.users, features, self.layers):
                    h = T.cat([U, I])
                    for layer in layers:
                        h = F.leaky_relu(
                            layer(T.cat([h, F.normalize(a @ h)], 1)) + T.cat([u, i])
                        )
                    y = y + h[:n] @ h[n:].T / len(features)
            else:
                full = symmetric(x)
                if self.training:
                    src, dst = x.nonzero(as_tuple=True)
                    take = T.multinomial(
                        full[src, n + dst],
                        max(1, int(0.8 * len(src))),
                        replacement=False,
                    )
                    edges = T.zeros_like(x)
                    edges[src[take], dst[take]] = 1
                    full = symmetric(edges)
                z = T.cat((u, i))
                out = (z + full @ z + full @ (full @ z)) / 3
                y = out[:n] @ (out[n:] + self.frozen @ i).T
                return y, pair(y, x) + 0.01 * sum(
                    pair(u @ feat.T, x) for feat in features
                )
        if name == "MBGCN":
            relations = [x, *d["events"]]
            weights = self.weight.softmax(0)
            users = u + sum(w * norm(b) @ i for w, b in zip(weights, relations))
            c = users @ i.T
            for w, b, layer in zip(weights, relations, self.maps):
                adj = norm(b.T @ b)
                c = c + w * norm(x) @ (layer(adj @ i) @ i.T)
            y = c
        if name in ("EMCDR", "CoNet"):
            b = d["source"]
            idx = (b.sum(1) > 0) & (x.sum(1) > 0)
            need(idx.any(), "NO_OVERLAP")
            if name == "EMCDR":
                mapped = self.mapping(self.us)
                y = mapped @ i.T
                return y, F.mse_loss(mapped[idx], u[idx].detach())

            def forward(z, items, other, side):
                f = T.cat(
                    [
                        z[:, None].expand(-1, len(items), -1),
                        items[None].expand(len(z), -1, -1),
                    ],
                    2,
                )
                return self.readout[side](
                    T.relu(self.layers[side](f) + self.cross(other)[:, None])
                ).squeeze(-1)

            y = forward(u, i, self.us, 0)
            a = forward(self.us, self.isrc, u, 1)
            return y, F.binary_cross_entropy_with_logits(
                y, x
            ) + F.binary_cross_entropy_with_logits(a, b)
        if name == "GroupIM":
            people = d["individual"]
            members = d["members"].bool()
            need(members.any(1).all(), "EMPTY_GROUP")
            h = self.encode(F.normalize(people))
            g = self.att(h).T.expand(n, -1).masked_fill(~members, -T.inf).softmax(1) @ h
            a, b = members.nonzero(as_tuple=True)
            negative = T.multinomial((~members[a]).float(), 1).flatten()
            pos = self.mi(g[a], h[b])
            neg = self.mi(g[a], h[negative])
            y = g @ i.T
            weights = T.zeros_like(d["members"])
            weights[a, b] = pos.detach().flatten().sigmoid()
            return y, softloss(y, x) + softloss(h @ i.T, people) + 0.1 * softloss(
                y, F.normalize(weights, p=1) @ people
            ) + F.softplus(-pos).mean() + F.softplus(neg).mean()
        if name == "GC-MC":
            labels = T.arange(1, 6)
            rel = (x == labels[:, None, None]).float()
            a = (x > 0).float()
            rel = rel / (a.sum(1)[:, None] * a.sum(0)[None]).clamp_min(1).sqrt()

            def encode(a, v):
                return T.relu(
                    self.project(T.relu((a @ v.view(5, -1, r).cumsum(0)).sum(0)))
                )

            z = encode(rel, self.dst)
            h = encode(rel.transpose(1, 2), self.src)
            logits = T.einsum("ui,kij,vj->uvk", z, self.dec, h)
            return logits.softmax(-1) @ labels.float(), F.cross_entropy(
                logits[x > 0], x[x > 0].long() - 1
            )
        return y, pair(y, x)


def run(name, d, *, rank, seed, epochs, path, stop):
    need(rank > 1 and epochs > 0, "GRID")
    T.manual_seed(seed)
    net = Model(name, d, rank)
    req = Request(np.zeros((1, 1)), (0,), (1,), d)
    pin = name + str(rank) + sha(Path(__file__))
    if name == "EMCDR":

        def loss(_):
            return pair(net.u @ net.i.T, net.d["x"]) + pair(
                net.us @ net.isrc.T, net.d["source"]
            )

        fit(
            pin + "_factors",
            net,
            req,
            np.zeros(1),
            seed,
            epochs,
            1,
            loss,
            Path(str(path) + ".factors") if path else None,
            stop,
        )
        for p in (net.u, net.i, net.us, net.isrc):
            p.requires_grad_(False)
    fit(pin, net, req, np.zeros(1), seed, epochs, 1, lambda idx: net()[1], path, stop)
    with T.no_grad():
        return net()[0].numpy()


class PolicyGame:
    def __init__(self, x, rank):
        self.x = x
        n, m = x.shape
        self.players = [
            nn.ParameterList(
                [
                    nn.Parameter(T.randn(n, rank) * 0.1),
                    nn.Parameter(T.randn(m, rank) * 0.1),
                    nn.Parameter(T.zeros(m)),
                ]
            )
            for _ in range(2)
        ]
        self.opts = [T.optim.Adam(g.parameters(), lr=0.005) for g in self.players]

    def score(self, k):
        u, i, b = self.players[k]
        return u @ i.T + b

    def step(self):
        u, i = T.where(self.x > 0)
        generator, discriminator = self.opts
        p = self.score(0).detach().masked_fill(self.x > 0, -T.inf).softmax(1)
        j = T.multinomial(p[u], 1).flatten()
        z = self.score(1)
        loss = (F.softplus(-z[u, i]) + F.softplus(z[u, j])).mean()
        discriminator.zero_grad()
        loss.backward()
        discriminator.step()
        logp = self.score(0).log_softmax(1)
        proposal = 0.8 * logp.detach().exp() + 0.2 * F.normalize(self.x, p=1)
        a = T.multinomial(proposal, 8, replacement=True)
        reward = 2 * self.score(1).detach().sigmoid() - 1
        ratio = logp.detach().exp() / proposal.clamp_min(1e-12)
        objective = -(logp * ratio * reward).gather(1, a).mean()
        generator.zero_grad()
        objective.backward()
        generator.step()
        need(T.isfinite(objective + loss), "IRGAN")


def xquad(scores, topics, history, k, tradeoff):
    need(
        0 <= tradeoff <= 1 and k > 0 and history.any() and np.isfinite(scores).all(),
        "RERANK",
    )
    need(
        topics.shape == (len(scores), 2)
        and (topics >= 0).all()
        and np.allclose(topics.sum(1), 1),
        "ASPECTS",
    )
    prior = topics[history].mean(0)
    remain = np.ones(2)
    ids = np.flatnonzero(~history)
    result = []
    z = (scores - scores.min()) / max(1e-12, float(np.ptp(scores)))
    while len(ids) and len(result) < k:
        gain = topics[ids] @ (prior * remain)
        j = np.argmax((1 - tradeoff) * z[ids] + tradeoff * gain)
        item = ids[j]
        result.append(item)
        remain *= 1 - topics[item]
        ids = np.delete(ids, j)
    return result
