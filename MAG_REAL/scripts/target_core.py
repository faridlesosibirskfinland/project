"""Static control components, dialogue boundaries, and exposure-weighted rating loss."""

import re
import numpy as np
from boot import need


def dialogue(row):
    if row["respondentQuestions"] == []:
        return None
    need(isinstance(row["respondentQuestions"], dict), "ANNOTATION")
    seen = set()
    for msg in row["messages"]:
        mentions = set(re.findall(r"@(\d+)\b", msg["text"]))
        if msg["senderWorkerId"] == row["respondentWorkerId"]:
            offered = {
                m
                for m in mentions - seen
                if row["respondentQuestions"].get(m, {}).get("suggested") == 1
            }
            if offered and seen:
                return tuple(sorted(seen)), tuple(sorted(offered)), msg["messageId"]
        seen.update(mentions)
    return None


def mention_scores(context, answers, queries, name, k=20):
    need(context.shape == answers.shape and len(context) > 0 and k > 0, "DIALOGUE")
    if name == "MostPopular":
        return np.tile(answers.sum(0), (len(queries), 1))
    need(name == "MentionKNN", "METHOD")

    def unit(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1)

    w = unit(queries) @ unit(context).T
    np.put_along_axis(w, np.argsort(-w, axis=1, kind="stable")[:, k:], 0, axis=1)
    return w @ answers


def weighted_mf(shape, u, i, values, prob, seed, steps=6, reg=0.01):
    need(u.shape == i.shape == values.shape == prob.shape and len(u) > 0, "RATINGS")
    need(np.isfinite(values).all() and ((prob > 0) & (prob <= 1)).all(), "PROPENSITY")
    rng = np.random.default_rng(seed)
    users = rng.normal(0, 0.1, (shape[0], 8))
    items = rng.normal(0, 0.1, (shape[1], 8))

    def solve(idx, other, n):
        out = np.zeros((n, 8))
        for j in np.unique(idx):
            where = idx == j
            f = other[where]
            lhs = f.T / prob[where]
            out[j] = np.linalg.solve(
                lhs @ f + reg * len(idx) * np.eye(8), lhs @ values[where]
            )
        return out

    trace = []
    for _ in range(steps):
        users = solve(u, items[i], len(users))
        items = solve(i, users[u], len(items))
        e = (users[u] * items[i]).sum(1) - values
        trace.append((e**2 / prob).mean() + reg * ((users**2).sum() + (items**2).sum()))
    return users, items, np.asarray(trace)
