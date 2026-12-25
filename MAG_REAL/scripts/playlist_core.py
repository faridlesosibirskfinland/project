"""Playlist signals from training playlists only. Never trim candidates using held tracks."""

import numpy as np
from scipy import sparse
from boot import need


def rows(playlists, vocab):
    r = []
    c = []
    for j, line in enumerate(playlists):
        for i in sorted(set(line)):
            if i in vocab:
                r.append(j)
                c.append(vocab[i])
    return sparse.csr_matrix(
        (np.ones(len(r)), (r, c)), shape=(len(playlists), len(vocab))
    )


def unit(x):
    return (
        sparse.diags(1 / np.maximum(np.sqrt(x.multiply(x).sum(1).A1), 1)) @ x
    ).tocsr()


def fit(train):
    vocab = {item: i for i, item in enumerate(sorted(set().union(*train)))}
    need(vocab, "EMPTY")
    x = rows(train, vocab)
    return vocab, x


def score(name, x, q, k=20):
    need(k > 0 and x.shape[1] == q.shape[1], "LIST")
    if name == "MostPopular":
        return np.tile(x.sum(0).A1, (q.shape[0], 1))
    if name == "TrackCooccur":
        return ((q @ x.T) @ x - q.multiply(x.sum(0).A1)).toarray()
    if name == "PlaylistKNN":
        z = (unit(q) @ unit(x).T).toarray()
        np.put_along_axis(z, np.argsort(-z, axis=1, kind="stable")[:, k:], 0, axis=1)
        return z @ x
    need(name == "ItemKNN", "METHOD")
    v = unit(x.T.tocsr())
    result = np.zeros(q.shape)
    for i in np.unique(q.indices):
        s = (v[i] @ v.T).toarray().ravel()
        s[i] = 0
        ids = np.argsort(-s, kind="stable")[:k]
        result[:, ids] += q[:, i].toarray() * s[ids]
    return result
