"""Small CPU probes for real logged data. Loss only on displayed stories; real impression group sizes."""

import numpy as np


def ffm(d):
    import torch as T
    from torch import nn
    from torch.nn import functional as F
    from neural import train

    T.manual_seed(48)
    labels = T.as_tensor(d["clicks"], dtype=T.float32)
    a, b = labels.shape
    x = T.as_tensor(d["fields"], dtype=T.long).reshape(a * b, -1)
    count = x.shape[1]
    width = int(x.max()) + 1
    x = x + width * T.arange(count)
    k = 8
    bias = nn.Embedding(count * width, 1)
    emb = nn.Embedding(count * width, count * k)
    i, j = T.tril_indices(count, count, offset=-1)

    def step(tr):
        z = emb(x).view(-1, count, count, k)
        pair = (z[:, i, j] * z[:, j, i]).sum((1, 2))
        pred = (bias(x).squeeze(-1).sum(1) + pair).view(a, b)
        return pred.sigmoid(), F.binary_cross_entropy_with_logits(pred, labels)

    return train([bias, emb], step)


def news(m, d, x):
    show = d["shown"].astype(bool)
    if m == "LambdaMART":
        from mag_numeric import load_booster

        gb = load_booster()
        ds = gb.Dataset(
            d["fields"][show],
            label=d["clicks"][show].astype(int),
            group=show.sum(1).tolist(),
        )
        cfg = dict(
            objective="lambdarank",
            verbosity=-1,
            num_threads=1,
            min_data_in_leaf=2,
            num_leaves=5,
            seed=8,
        )
        out = np.zeros_like(x)
        out[show] = gb.train(cfg, ds, num_boost_round=4).predict(
            d["fields"][show], num_threads=1
        )
        return out
    from neural import T, nn, F, train, init, f, ids

    T.manual_seed(48)
    k = 8
    title = ids(d["title"])
    extra = ids(d["abstract"])
    topic = ids(d["topic"])
    token = nn.Embedding(int(T.cat([title, extra], 1).max()) + 1, k, padding_idx=0)
    topicvec = nn.Embedding(int(topic.max()) + 1, k)
    att = nn.MultiheadAttention(k, 2, batch_first=True)
    hist = nn.MultiheadAttention(k, 2, batch_first=True)
    pool = nn.Linear(k, 1)
    conv = nn.Conv1d(k, k, 3, padding=1)
    gru = nn.GRU(k, k, batch_first=True)
    seq = ids(d["seq"])
    valid = seq >= 0
    u = init(len(seq))

    def avg(z, view=None):
        weights = pool(z)
        if view is not None:
            weights = weights.masked_fill(~view[:, :, None], -1e7)
        return (weights.softmax(1) * z).sum(1)

    def cnn(z):
        return avg(F.relu(conv(token(z).transpose(1, 2))).transpose(1, 2), z != 0)

    def step(tr):
        if m == "NRMS":
            q = token(title)
            items = avg(att(q, q, q)[0], title != 0)
        elif m == "NAML":
            items = avg(T.stack([cnn(title), cnn(extra), topicvec(topic)], 1))
        else:
            items = cnn(title) + topicvec(topic)
        clicks = items[seq.clamp(min=0)] * valid[:, :, None]
        if m == "NRMS":
            profile = avg(
                hist(clicks, clicks, clicks, key_padding_mask=~valid)[0], valid
            )
        elif m == "NAML":
            profile = avg(clicks, valid)
        else:
            profile = gru(clicks, u[None])[1][0]
        s = profile @ items.T
        return s, F.binary_cross_entropy_with_logits(s[show], f(d["clicks"])[show])

    return train([token, topicvec, att, hist, pool, conv, gru, u], step)
