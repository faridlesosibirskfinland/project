"""Candidate mechanisms for independent review. No access to test labels."""

import numpy as np
import torch as T
from torch.nn import functional as F
from boot import need
from heldout import Request
from explicit_core import predict


def distance(a, b):
    # Avoid cancellation from ||x||² + ||y||² - 2<x,y> for nearby POIs.
    return T.cdist(
        a.double(), b.double(), compute_mode="donot_use_mm_for_euclid_dist"
    ).to(a.dtype)


def map_loss(net, source, target, has_source, has_target):
    matched = has_source & has_target
    need(bool(matched.any()), "NO_SHARED_TRAIN_USERS")
    return F.mse_loss(net(source[matched].detach()), target[matched].detach())


def codebook(codes, stable_ids):
    # Keep a deterministic collision suffix. Never resolve a tie using test frequency.
    need(len(codes) == len(stable_ids) == len(set(stable_ids)), "CODE_IDS")
    counts = {}
    out = {}
    for i, code in sorted(zip(stable_ids, codes)):
        key = tuple(map(int, code))
        out[i] = key + (counts.get(key, 0),)
        counts[key] = out[i][-1] + 1
    return out


def ngcf(links, initial, layers):
    n = len(links)
    need(initial.shape[0] == sum(links.shape) and len(layers) > 0, "GRAPH_SIZE")
    w = (
        links
        * links.sum(1, keepdim=True).clamp(min=1).rsqrt()
        * links.sum(0).clamp(min=1).rsqrt()
    )
    h = initial
    history = [initial]
    for linear, bi in layers:
        msg = T.cat((w @ h[n:], w.T @ h[:n]))
        h = F.leaky_relu(linear(h + msg) + bi(h * msg), negative_slope=0.2)
        history.append(F.normalize(h))
    return T.cat(history, dim=1)


def diffusion(x0, eps, beta):
    need(
        beta.ndim == 1
        and bool(((beta > 0) & (beta < 1)).all())
        and eps.shape == x0.shape,
        "SCHEDULE",
    )
    bar = (1 - beta).cumprod(0)
    prev = T.cat((bar.new_ones(1), bar[:-1]))
    view = (-1,) + (1,) * x0.ndim
    noisy = bar.sqrt().view(view) * x0 + (1 - bar).sqrt().view(view) * eps
    variance = beta * (1 - prev) / (1 - bar)

    def reverse(x_hat):
        need(x_hat.shape == noisy.shape, "REVERSE")
        return (prev.sqrt() * beta / (1 - bar)).view(view) * x_hat + (
            (1 - beta).sqrt() * (1 - prev) / (1 - bar)
        ).view(view) * noisy

    return noisy, reverse, variance


def pair_request(R, visible, users, items):
    ix = np.argwhere(visible)
    need(len(ix) > 0 and len(users) == len(items) > 0, "EMPTY")
    q = np.column_stack([users, items])
    need(
        np.issubdtype(q.dtype, np.integer)
        and (q >= 0).all()
        and (q < visible.shape).all(),
        "PAIR_ID",
    )
    need(not visible[users, items].any(), "KNOWN_PAIR")
    y = R[visible].astype(float)[:, None]
    need(np.isfinite(y).all(), "TRAIN_RATING")

    def part(ids):
        return Request(
            ids + 1,
            tuple(map(tuple, ids.tolist())),
            (1,) * len(ids),
            dict(shape=np.array(R.shape) + 1, context=np.empty((len(ids), 0))),
        )

    return part(ix), y, part(q)


def rating_rank(method, R, visible, users, items, **options):
    need(
        method in ("BiasedMF", "SVD++")
        and visible.dtype == bool
        and R.shape == visible.shape,
        "RATING_REQUEST",
    )
    result = predict(
        method, *pair_request(R, visible, users, items), **options
    ).reshape(-1)
    need(np.isfinite(result).all(), "RATING_SCORE")
    return result
