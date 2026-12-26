import os, sys, json
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
import numpy as np
from sequence_checks import Next, T
from ranking_core import fit

T.set_num_threads(1)
out = []
for p in ("ML1", "AB", "AS", "AT"):
    with np.load(f"data/samples/{p}.npz") as d:
        s = d["seq"]
        clock = d["clock"]
        n, m = d["mask"].shape

    def make(seq):
        examples = []
        known = np.zeros((n, m))
        for u, (row, c) in enumerate(zip(seq, clock)):
            groups = [
                np.unique(row[(c == v) & (row >= 0)]) for v in np.unique(c[row >= 0])
            ]
            hist = []
            for g in groups[:-1]:
                known[u, g] = 1
                if len(g) != 1:
                    hist = []
                    continue
                if hist:
                    examples.append((u, ([0] * 5 + hist)[-5:], int(g[0])))
                hist.append(int(g[0]) + 1)
        return examples, known

    ex, known = make(s)
    altered = np.where(
        (s >= 0) & (clock == clock.max(1, keepdims=True)), (s + 1) % m, s
    )
    other, known2 = make(altered)
    assert ex == other and np.array_equal(known, known2) and ex
    u, x, y = [T.tensor(z) for z in zip(*ex)]
    for name in ("BPR-MF", "FPMC", "Caser", "BERT4Rec", "RepeatNet"):
        T.default_generator.manual_seed(55)
        if name == "BPR-MF":
            a, b = fit(name, known), fit(name, known2)
            assert all(np.array_equal(a(j), b(j)) for j in range(n))
        else:
            model = Next(name, n, m)
            opt = T.optim.Adam(model.parameters(), lr=0.002)
            for _ in range(2):
                opt.zero_grad()
                loss = model.objective(u, x, y)
                assert T.isfinite(loss)
                loss.backward()
                assert all(
                    w.grad is not None and T.isfinite(w.grad).all()
                    for w in model.parameters()
                )
                opt.step()
            model.eval()
            with T.no_grad():
                scores = model(u, x)
                if name == "FPMC":
                    j = T.arange(len(u))
                    ref = (model.user(u) * model.pref[y]).sum(1) + (
                        model.e(x[:, -1]) * model.trans[y]
                    ).sum(1)
                    T.testing.assert_close(scores[j, y], ref)
                if name == "BERT4Rec":
                    changed = T.cat([x, (y[:, None] + 1)], 1)
                    changed[:, -1] = m + 1
                    T.testing.assert_close(scores, model.masked(changed)[:, -1])
                if name == "RepeatNet":
                    scores, gate = scores
                    seen = T.zeros(len(x), m + 1).scatter_(1, x, 1.0)[:, 1:]
                    T.testing.assert_close(scores.sum(1), T.ones(len(x)))
                    T.testing.assert_close((scores * seen).sum(1), gate[:, 0])
                if name == "Caser":
                    assert len(model.h) == 5 and model.v.kernel_size == (5, 1)
                    assert (
                        model.h[0].weight.grad.abs().sum() > 0
                        and model.v.weight.grad.abs().sum() > 0
                    )
                assert T.isfinite(scores).all()
        out.append(
            dict(
                profile=p,
                task="R07",
                method=name,
                check="PREFIX_TRAIN_ONLY",
                prefixes=len(ex),
            )
        )
        print(p, name, len(ex))
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
