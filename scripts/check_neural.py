"""Training fragment only. Future tokens and hidden scores excluded from training."""

import sys, os, json
from pathlib import Path

for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
import numpy as np
from neural_core import T, F, NeuMF, Causal, Multinomial

T.set_num_threads(1)
out = []
for c in json.load(open("checked/scope.json"))["cells"]:
    t, p, name = c["task"], c["dataset"], c["method"]
    if name not in ("SASRec", "GRU4Rec", "MultiVAE", "MultiDAE", "NeuMF"):
        continue
    with np.load(f"data/samples/{p}.npz", allow_pickle=False) as pack:
        d = dict(pack)
    T.default_generator.manual_seed(41)
    n, m = d["mask"].shape
    if name in ("SASRec", "GRU4Rec"):
        seq = []
        for j, (s, clock) in enumerate(zip(d["seq"], d["clock"])):
            if j % 4 == 0:
                continue
            groups = [
                np.unique(s[(clock == v) & (s >= 0)]) for v in np.unique(clock[s >= 0])
            ]
            # Stop at an ambiguous timestamp. Never create an order inside one time group.
            v = []
            for g in groups:
                if len(g) != 1:
                    break
                v.append(1 + g[0])
            if len(v) > 1:
                seq.append(T.tensor(v, dtype=T.long))
        assert seq
        ids = T.nn.utils.rnn.pad_sequence(seq, batch_first=True)
        model = Causal(name, m, ids.shape[1])
        loss = model.loss(ids)
        check = "FUTURE_TOKEN_AND_BATCH_RESET"
    else:
        a = (d["mask"] > 0) & (d["R"] >= (4 if p in ("ML1", "ML20", "AB") else 1))
        x = T.tensor(a, dtype=T.float32)
        if name == "NeuMF":
            model = NeuMF(n, m)
            u, i = T.where(x > 0)
            rng = np.random.default_rng(42)
            neg = T.tensor([rng.choice(np.flatnonzero(~a[j])) for j in u.tolist()])
            logits = T.cat([model(u, i), model(u, neg)])
            loss = F.binary_cross_entropy_with_logits(
                logits, T.cat([T.ones(len(u)), T.zeros(len(u))])
            )
            assert not (x[u, neg] > 0).any()
            check = "SEPARATE_GMF_MLP"
        else:
            model = Multinomial(m, name == "MultiVAE")
            loss = model.loss(x, 2, 20, 0.2)
            check = "MULTINOMIAL_KL"
    opt = T.optim.Adam(model.parameters(), lr=0.001)
    assert T.isfinite(loss)
    loss.backward()
    for w in model.parameters():
        assert w.grad is not None and T.isfinite(w.grad).all()
    if name == "NeuMF":
        for branch in [model.gmf, model.deep]:
            assert all(e.weight.grad.abs().sum() > 0 for e in branch)
    opt.step()
    model.eval()
    with T.no_grad():
        if isinstance(model, Causal):
            pred = model(ids)
            altered = ids.clone()
            altered[:, 1:] = 1 + (altered[:, 1:] % m)
            T.testing.assert_close(
                pred[:, 0], model(altered)[:, 0], atol=1.0e-5, rtol=1.0e-5
            )
            T.testing.assert_close(
                pred, model(ids.flip(0)).flip(0), atol=1.0e-5, rtol=1.0e-5
            )
            for k in range(1, ids.shape[1]):
                T.testing.assert_close(
                    pred[:, k - 1], model(ids[:, :k])[:, -1], atol=1.0e-5, rtol=1.0e-5
                )
        elif isinstance(model, Multinomial):
            pred, kl = model(x)
            assert T.equal(pred, model(x)[0])
            encoded = model.enc(F.normalize(x))
            if model.vae:
                mu, lv = encoded.chunk(2, dim=1)
                T.testing.assert_close(pred, model.dec(mu))
                normal = T.distributions.Normal
                expected = T.distributions.kl_divergence(
                    normal(mu, T.exp(0.5 * lv)), normal(0.0, 1.0)
                ).sum(1)
                T.testing.assert_close(kl, expected)
            expected = -(x * pred.softmax(1).log()).sum(1).mean()
            T.testing.assert_close(model.loss(x, 0, 20, 0.2), expected)
            T.testing.assert_close(
                model.loss(x, 20, 20, 0.2), expected + 0.2 * kl.mean()
            )
        else:
            pred = model(u, i)
        assert T.isfinite(pred).all()
    out.append(dict(task=t, profile=p, method=name, check=check, records=len(pred)))
    print(t, p, name, len(out))
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
