import os, sys, json, tempfile
from pathlib import Path

for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
sys.path[:0] = [
    str(Path(x).resolve())
    for x in ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")
]
from research_core import *
from check_q4 import get, measure, sequence, neural, probe
from unittest.mock import patch
from scipy.spatial.distance import cdist

T.set_num_threads(1)
assert __debug__
out = []


def save(check, **kw):
    out.append(dict(task=t, profile=p, method=m, check=check, **kw))
    print(t, p, m, check, kw)


for t, p, m in json.load(open("MAG_REAL/science/q4_scope.json")):
    if m not in ("STAN", "EMCDR", "NGCF", "DiffRec", "BiasedMF", "SVD++", "TIGER"):
        continue
    data = get(p, m)
    d, x, pool, active, _, _ = measure.split(p, t, data)
    T.manual_seed(42)
    if m == "STAN":
        calls = []

        def geo(a, b):
            v = distance(a, b)
            ref = np.stack(
                [
                    cdist(row.numpy(), b.numpy() if b.ndim == 2 else b[j].numpy())
                    for j, row in enumerate(a)
                ]
            )
            np.testing.assert_allclose(v.numpy(), ref, rtol=1e-6, atol=1e-7)
            calls.append(v.numel())
            return v

        orig = T.cdist

        def direct(a, b):
            return orig(
                a.double(), b.double(), compute_mode="donot_use_mm_for_euclid_dist"
            ).to(a.dtype)

        def score(fun):
            with patch.object(
                sequence,
                "T",
                type(
                    "TorchProxy",
                    (),
                    {
                        "cdist": staticmethod(fun),
                        "__getattr__": lambda self, k: getattr(T, k),
                    },
                )(),
            ):
                return probe.scoring(m, d, x, t)

        fixed = score(geo)
        assert len(calls) > 0 and np.isfinite(fixed).all()
        delta = float(abs(fixed - probe.scoring(m, d, x, t)).max())
        save("DIRECT_CDIST", distances=sum(calls), score_change=delta)
    elif m == "EMCDR":
        src = T.tensor(d["source"], dtype=T.float32)
        dst = T.tensor(x, dtype=T.float32)
        i, j = src.any(1), dst.any(1)
        m1 = T.nn.Linear(src.size(1), dst.size(1))
        a = map_loss(m1, src, dst, i, j)
        src[~(i & j)] = float("nan")
        dst[~(i & j)] = float("nan")
        b = map_loss(m1, src, dst, i, j)
        assert T.equal(a, b) and T.isfinite(a)
        T.testing.assert_close(
            b,
            T.stack(
                [(m1(v) - w).square().mean() for v, w in zip(src[i & j], dst[i & j])]
            ).mean(),
        )
        save("SHARED_TRAIN_ONLY", shared=int((i & j).sum()))
    elif m in ("BiasedMF", "SVD++"):
        visible = d["mask"] > 0
        u, i = np.where(pool)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step"
            run = lambda r, **kw: rating_rank(
                m, r, visible, u, i, batch=512, epochs=1, **kw
            )
            y = run(d["R"])
            counter = iter([False, True])
            try:
                run(d["R"], location=path, stop=lambda: next(counter))
            except InterruptedError:
                pass
            else:
                raise AssertionError
            alt = np.where(visible, d["R"], np.nan)
            np.testing.assert_array_equal(y, run(alt, location=path))
            np.testing.assert_array_equal(y, run(alt))
        save("VISIBLE_RATINGS_RESUME", predictions=len(y), ratings=int(visible.sum()))
    elif m == "NGCF":
        g = T.tensor(x, dtype=T.float64)
        h = T.randn(sum(g.shape), 4, dtype=T.float64)
        layers = [
            (
                T.nn.Linear(4, 4, bias=False).double(),
                T.nn.Linear(4, 4, bias=False).double(),
            )
            for _ in range(2)
        ]
        actual = ngcf(g, h, layers)
        adj = T.zeros((len(h), len(h)), dtype=h.dtype)
        adj[: len(g), len(g) :] = g
        adj[len(g) :, : len(g)] = g.T
        deg = adj.sum(1).clamp(min=1)
        ref = [h]
        for lin, bi in layers:
            msgs = adj / (deg[None, :] * deg[:, None]).sqrt() @ h
            h = F.leaky_relu(lin(h) + lin(msgs) + bi(msgs * h), 0.2)
            ref.append(F.normalize(h))
        T.testing.assert_close(actual, T.cat(ref, dim=1), rtol=1e-10, atol=1e-10)
        save("LAYER_CONCAT", width=actual.shape[1])
    elif m == "DiffRec":
        h = T.tensor(x, dtype=T.float64)
        eps = T.randn_like(h)
        beta = T.linspace(0.001, 0.02, 8, dtype=h.dtype)
        z, back, var = diffusion(h, eps, beta)
        bar = (1 - beta).cumprod(0)[:, None, None]
        T.testing.assert_close(
            (z - bar.sqrt() * h) / (1 - bar).sqrt(), eps.expand_as(z)
        )
        mu = back(h.expand_as(z))
        ref = (z - beta[:, None, None] * eps / (1 - bar).sqrt()) / (
            1 - beta[:, None, None]
        ).sqrt()
        T.testing.assert_close(mu, ref)
        assert var[0] == 0 and (var[1:] > 0).all()
        save("GAUSSIAN_POSTERIOR_ONLY", steps=len(beta))
    else:
        seen = []
        train = neural.train

        def track(parts, fn):
            v = train(parts, fn)
            seen.append(v)
            return v

        with patch.object(sequence, "train", track):
            probe.scoring(m, d, x, t)
        codes = seen[0]
        ids = list(range(len(codes)))
        a = codebook(codes, ids)
        assert len(set(a.values())) == len(ids) and a == codebook(
            codes[::-1], ids[::-1]
        )
        save(
            "COLLISION_SUFFIX_ONLY", unique=len(a), before=len(np.unique(codes, axis=0))
        )
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
