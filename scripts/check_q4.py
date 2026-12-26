"""Reproduce the 98 open Q3 entries on real fragments. No test-set metrics."""

import sys, os, json, inspect, hashlib, copy
from pathlib import Path
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [
    str(Path(x).resolve())
    for x in ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")
]
import torch as T, numpy as np, neural, sequence, special, adapters, measure, probe
from boot import need, sha
from queue_real import arrhash

T.set_num_threads(1)
src = json.load(open("checked/inputs.json"))
pins = json.load(open("audit/npz_arrays.json"))
root = Path("data/mag_verified_cache")
keys = json.load(open("MAG_REAL/science/q4_scope.json"))
assert len(keys) == len(set(map(tuple, keys))) == 98


def get(p, m):
    files = adapters.required(p, m)
    folder = Path("data/verified52") / p
    adapters.inspect_inputs(folder, files)
    raw = [root / f for f in src["profiles"].get(p, [])]
    base = None
    if p in pins:
        with np.load(f"data/samples/{p}.npz", allow_pickle=False) as pack:
            base = dict(pack)
        need(arrhash(base) == pins[p], "ARRAY_HASH")
    if p in ("KS", "RD"):
        need(sha(raw[0]) == src["files"][raw[0].name]["sha"], "SOURCE_HASH")
    return adapters.convert(p, folder, raw, base, m)


def check(t, p, m):
    data = get(p, m)
    d, x, pool, active, y, style = measure.split(p, t, data)
    captures = []
    train = neural.train

    def traced(parts, fn):
        out = train(parts, fn)
        captures.append(
            (
                parts,
                {
                    k: v.cell_contents
                    for k, v in zip(fn.__code__.co_freevars, fn.__closure__ or ())
                    if k in ("A", "B", "code", "batches", "graphs", "freeze")
                },
            )
        )
        return out

    with (
        patch.object(neural, "train", traced),
        patch.object(sequence, "train", traced),
        patch.object(special, "train", traced),
    ):
        s = probe.scoring(m, d, x, t)
    probe.verify(s, x, pool, active, t, m, d)
    b = probe.scoring(m, copy.deepcopy(d), x.copy(), t)
    np.testing.assert_array_equal(s, b)
    r = dict(
        input=measure.array_id(data),
        split=style,
        output=measure.digest(s),
        status="REPLAY",
        active=int(active.sum()),
    )
    if captures:
        parts, z = captures[-1]
        r["groups_with_gradient"] = [
            j
            for j, v in enumerate(parts)
            if any(
                q.grad is not None and q.grad.abs().sum() > 0
                for q in (v.parameters() if isinstance(v, T.nn.Module) else [v])
            )
        ]
    a, b = x.shape
    f = lambda v: T.as_tensor(v, dtype=T.float32)

    def equal(v, code):
        if isinstance(v, T.Tensor):
            v = v.detach().numpy()
        np.testing.assert_allclose(s, v, atol=2e-5, rtol=2e-5)
        r["check"] = code

    if m in ("Two-Tower", "TextEncoder-Cos"):
        if m == "Two-Tower":
            q = parts[0](z["A"])
            k = parts[1](z["B"])
            if t == "R06":
                assert not x[:, ~d["train_items"]].any()
        else:
            k = T.nn.functional.normalize(parts[0](f(d["text"])))
            q = f(x) @ k
        equal(
            T.nn.functional.cosine_similarity(q[:, None], k[None], dim=2), "ROW_COSINE"
        )
    elif m in ("NGCF", "SGL", "MBGCN", "MMGCN", "FREEDOM"):

        def graph(g):
            adj = f(np.block([[np.zeros((a, a)), g], [g.T, np.zeros((b, b))]]))
            inv = adj.sum(1).clamp(min=1).rsqrt()
            return inv[:, None] * adj * inv

        mat = graph(x)
        u, v = parts[:2]
        if m in ("MMGCN", "FREEDOM"):
            g = mat[:a, a:]
            image, txt = [
                T.nn.functional.normalize(f(d[k])) for k in ("images", "language")
            ]
            if m == "MMGCN":
                pred = 0
                for W, feat in zip(parts[2:4], (image, txt)):
                    item = T.nn.functional.leaky_relu(W(feat) + v + g.T @ u)
                    user = T.nn.functional.leaky_relu(u + g @ item)
                    pred = pred + user @ item.T
                equal(pred, "SUM_MODALITIES")
            else:
                frozen = z["freeze"]
                assert not frozen.requires_grad and not frozen.diag().any()
                T.testing.assert_close(frozen.sum(1), T.ones(b))
                equal((u + g @ v) @ (v + g.T @ u + frozen @ v).T, "FROZEN_GRAPH")
        else:
            h = T.cat([u, v])
            total = h
            for _ in range(2):
                msg = mat @ h
                if m == "NGCF":
                    msg = T.nn.functional.normalize(
                        T.nn.functional.leaky_relu(
                            parts[2](msg + h) + parts[3](msg * h)
                        )
                    )
                h = msg
                total = total + h
            total = total / 3
            if m == "MBGCN":
                for w, event in zip(parts[2].softmax(0), d["events"]):
                    g = graph(event)[:a, a:]
                    h = g @ v
                    total = total + w * T.cat([h, g.T @ h])
            equal(total[:a] @ total[a:].T, "BLOCK_PROPAGATION")
    elif m == "AllEvents-BPR":
        import core

        joined = np.logical_or(x, d["events"].any(0)).astype(float)
        equal(core.bpr(joined, np.random.default_rng(42)), "EVENT_UNION_ONLY")
    elif m in ("RecVAE", "DiffRec"):
        enc, dec = parts
        if m == "RecVAE":
            mu, _ = enc(T.nn.functional.normalize(f(x))).chunk(2, -1)
            equal(dec(mu), "POSTERIOR_MEAN_ONLY")
        else:
            y = f(x)
            for i, tau in enumerate((0.1, 0.05, 0.01)):
                y = dec(
                    enc(
                        T.column_stack(
                            [y if i == 0 else 0.5 * (y + f(x)), T.full((a,), tau)]
                        )
                    )
                )
            equal(y, "HEURISTIC_ONLY")
            r["status"] = "HEURISTIC_ONLY"
    elif m == "IRGAN":
        assert r["groups_with_gradient"] == [0, 1, 2, 3]
        equal(T.einsum("uk,ik->ui", *parts[2:]), "DISCRIMINATOR_ONLY")
    elif m in ("EMCDR", "CoNet"):
        u, v, h, g, M, N = parts
        if m == "EMCDR":
            r["outside_overlap"] = int(
                ((d["source"].sum(1) == 0) | (x.sum(1) == 0)).sum()
            )
            equal((h @ M.weight.T + M.bias) @ v.T, "TRANSFER_MAP")
        else:
            equal(T.relu(h @ M.weight.T + M.bias + u) @ v.T, "SOURCE_TO_TARGET")
    elif t == "R14":
        u, v, rel, tail, linear = parts
        head, ri, ti = d["kg"].T.astype(int)
        R = rel[np.unique(ri, return_inverse=True)[1].reshape(-1)]
        Z = tail[np.unique(ti, return_inverse=True)[1].reshape(-1)]
        if m == "CKE":
            equal(u @ v.T, "LATENT_SCORE_ONLY")
        if m == "KGCN":
            for j in np.unique(head)[:20]:
                q = head == j
                z0 = (u @ R[q].T).clamp(-8, 8).softmax(1) @ Z[q]
                pred = (u * linear(v[j] + z0).tanh()).sum(1)
                np.testing.assert_allclose(s[:, j], pred.detach().numpy(), atol=2e-5)
            r["check"] = "RELATION_ATTENTION"
        if m == "KGAT":
            g = (
                f(x)
                / f(x).sum(0).clamp(min=1).sqrt()
                / f(x).sum(1, keepdim=True).clamp(min=1).sqrt()
            )
            h = T.zeros_like(v)
            for j in np.unique(head):
                q = head == j
                h[j] = (((v[j] + R[q]).tanh() * Z[q]).sum(1).softmax(0)) @ Z[q]
            item = T.nn.functional.leaky_relu(linear(v + h + g.T @ u))
            equal((u + g @ v) @ item.T, "ONE_HOP_ATTENTION")
        if m == "RippleNet":
            pred = T.zeros(a, b)
            for j in range(a):
                q = x[j, head] > 0
                if q.any():
                    weights = T.einsum("ik,ek,ek->ie", v, v[head[q]], R[q]).softmax(1)
                    pred[j] = T.einsum("ie,ek,ik->i", weights, Z[q], v)
            equal(pred, "ONE_HOP_MEMORY")
    elif m == "STAN":
        from scipy.spatial.distance import cdist

        ids, valid, times = z["batches"][0]
        e, w, weights = parts
        c1, c2, c3 = weights[0].sigmoid()
        for i in T.where(valid.any(1))[0]:
            j = ids[i, valid[i]]
            g = d["coords"][j.numpy()]
            clock = times[int(i), valid[i].numpy()]
            dt = f(np.log1p(abs(clock[:, None] - clock) / 3600))
            att = (e[j] @ e[j].T - c1 * f(np.log1p(cdist(g, g))) - c2 * dt).softmax(1)
            pred = (
                att @ e[j] @ w.T
                - c3 * f(np.log1p(cdist(g, d["coords"])))
                - c2 * dt[-1, :, None]
            ).sum(0)
            r["max_geo_error"] = max(
                r.get("max_geo_error", 0.0),
                float(np.abs(pred.detach().numpy() - s[int(i)]).max()),
            )
        r["status"] = "DISTANCE_REVIEW"
    elif m == "DemoFM":
        W, L = parts
        assert not x[~d["train_rows"]].any()
        for i in np.flatnonzero(~d["train_rows"]):
            h = f(d["U"][i])
            n = len(h)
            cross = T.triu(W[:n] @ W[:n].T, 1)
            scores = (
                L.bias
                + L.weight[0, :n] @ h
                + L.weight[0, n:]
                + h @ cross @ h
                + W[n:] @ (h @ W[:n])
            )
            np.testing.assert_allclose(s[i], scores.detach().numpy(), atol=1e-5)
        r["check"] = "FM_EXPLICIT_CROSS"
    elif m == "MostPopular":
        equal(
            np.tile([sum(row[i] for row in x) for i in range(b)], (a, 1)),
            "COLUMN_COUNTS",
        )
    elif m == "WeightedUtility":
        from scipy.spatial.distance import cdist

        sim = np.nan_to_num(1 - cdist(x.T, x.T, "cosine"))
        np.fill_diagonal(sim, 0)
        equal(
            0.6 * (x @ sim) / x.sum(1, keepdims=True).clip(min=1)
            - 0.2 * np.log1p(cdist(d["origin"], d["coords"]))
            - 0.2 * d["cost"],
            "SCIPY_COSINE_DISTANCE",
        )
    elif m == "CaseKNN":
        from scipy.spatial.distance import cdist

        v = np.column_stack([d["origin"], d["budget"]])
        dist = cdist(v, v)
        np.fill_diagonal(dist, np.inf)
        equal(
            np.stack(
                [
                    sum(
                        d["R"][j] / (0.1 + row[j])
                        for j in sorted(range(a), key=lambda j: row[j])[:12]
                    )
                    for row in dist
                ]
            ),
            "SORTED_NEIGHBORS",
        )
    elif m == "CMF":
        both = np.column_stack([x, d["source"]])
        w, v = np.linalg.eigh(both @ both.T)
        assert w[-6] - w[-7] > 1e-8
        equal(v[:, -6:] @ (v[:, -6:].T @ x), "JOINT_SVD_VARIANT_ONLY")
    elif m == "TIGER" or m == "P5":
        r["unique_codes"] = len(T.unique(z["code"], dim=0))
        r["catalog"] = b
        r["status"] = "PROTOTYPE_ONLY"
    elif m in ("KBRD", "KGSF"):
        r["status"] = "RANKING_ONLY"
    elif m in ("BiasedMF", "SVD++", "SocialMF", "TrustSVD"):
        alt = dict(d, R=np.where(x > 0, d["R"], 987.5))
        equal(probe.scoring(m, alt, x, t), "HIDDEN_SCORE_INVARIANCE")
        if t == "R23":
            r["omitted_low_ratings"] = int(((d["mask"] > 0) & (x == 0)).sum())
    elif m == "VBPR":
        u, v, V, L, pref = parts
        vis = T.nn.functional.normalize(f(d["images"]))
        equal(
            u @ v.T + (pref @ V.weight) @ vis.T + (pref @ V.bias)[:, None],
            "VISUAL_PROJECTION",
        )
    elif m == "UniformPolicy":
        equal(np.full(x.shape, 1 / b), "UNIFORM_CATALOG")
    elif m == "MyopicPolicy":
        equal(np.eye(b)[np.argmax(d["immediate"], 1)], "GREEDY_REWARD")
    elif m == "GroupIM":
        enc, att, head = parts
        h = enc(f(d["individual"])).tanh()
        equal(
            T.stack(
                [
                    head(T.softmax(att(h[w > 0]).flatten(), 0) @ h[w > 0])
                    for w in d["members"]
                ]
            ),
            "MEMBERS_ONLY",
        )
    elif m == "DREAM":
        v, rnn = parts
        out = []
        for orders in d["orders"]:
            z = [v[o > 0].amax(0) for o in orders if o.any()]
            out.append(rnn(T.stack(z))[1][0] @ v.T if z else T.zeros(b))
        equal(T.stack(out), "NONEMPTY_BASKETS")
    elif m in ("NARM", "SR-GNN"):
        e, w = parts[:2]
        ids, valid, times = z["batches"][0]
        if m == "NARM":
            gru, att, mix = parts[2:5]
            for j in T.where(valid.any(1))[0]:
                h = gru(e[ids[j, valid[j]]])[0]
                last = h[-1]
                weights = (
                    att(T.cat([h, last.expand_as(h)], 1).tanh()).flatten().softmax(0)
                )
                pred = mix(T.cat([last, weights @ h])) @ w.T
                np.testing.assert_allclose(pred.detach().numpy(), s[int(j)], atol=1e-5)
            r["check"] = "UNPADDED_ATTENTION"
        else:
            assert (z["graphs"][0] >= 0).all()
            for i in range(a):
                j = ids[i, valid[i]].numpy()
                clock = times[i, valid[i].numpy()]
                groups = [
                    np.bincount(j[clock == v], minlength=b) for v in np.unique(clock)
                ]
                mat = np.zeros((b, b))
                for g1, g2 in zip(groups, groups[1:]):
                    mat += np.outer(g1 / g1.sum(), g2 / g2.sum())
                np.testing.assert_allclose(mat, z["graphs"][0][i].numpy(), atol=1e-6)
            r["check"] = "DIRECTED_GROUPS"
            r["edges"] = int(z["graphs"][0].count_nonzero())
    return r


if __name__ == "__main__":
    assert __debug__
    result = []
    for t, p, m in keys:
        row = dict(task=t, profile=p, method=m)
        try:
            row.update(check(t, p, m))
        except Exception as e:
            row.update(
                status="INPUT_MISSING" if isinstance(e, FileNotFoundError) else "ERROR",
                error=type(e).__name__,
            )
            print("FAIL", t, p, m, str(e)[:110])
        result.append(row)
        print(t, p, m, row.get("check", row["status"]))
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
    if any(r["status"] == "ERROR" for r in result):
        sys.exit(1)
    if any(r["status"] == "INPUT_MISSING" for r in result):
        sys.exit(2)
