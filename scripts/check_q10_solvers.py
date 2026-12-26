from q10_inputs import out, need, np
from check_q10_replay import replay
from q10_solvers import solve
from content_core import lightfm
from q10_models import xquad
from factor_checks import bpmf
import json

d = np.load(out / "ML1.npz")
x = d["mask"]
r = d["R"]
rows = []
for name, values, burn in (("IRGAN", x, 0), ("BPMF", r, 5)):
    fn = lambda path, stop: solve(name, values, 22, 12, 4, path, stop, burn=burn)
    rows.append(replay(name, "ML1", fn))
    if name == "BPMF":
        ref = bpmf(r, x.astype(bool), 22, 12, 5, 4).mean(0)
        need(np.allclose(fn(None, lambda: False), ref, atol=1e-10, rtol=0), "BPMF_MEAN")
a = lightfm(x, d["U"], d["V"])
need(np.array_equal(a, lightfm(x, d["U"], d["V"])), "LIGHTFM")
rows.append(dict(method="LightFM", profile="ML1", scope="LIBRARY_SCORE_AND_REPEAT"))
pop = x.sum(0)
tail = pop <= np.median(pop)
topics = np.column_stack([~tail, tail]).astype(float)
for u, h in enumerate(x.astype(bool)):
    got = xquad(a[u], topics, h, 10, 0.4)
    ids = np.flatnonzero(~h)
    target = []
    z = (a[u] - a[u].min()) / np.ptp(a[u])
    for _ in range(10):

        def score(i):
            bonus = np.mean(tail[h] == tail[i]) * int(
                not any(tail[j] == tail[i] for j in target)
            )
            return 0.6 * z[i] + 0.4 * bonus

        target.append(max((i for i in ids if i not in target), key=score))
    need(got == target, "BINARY_XQUAD")
rows.append(
    dict(method="LongTail-xQuAD", profile="ML1", scope="INDEPENDENT_BINARY_COVERAGE")
)
print("PASS LightFM library scorer and xQuAD all", len(x), "users")
(out / "solvers.json").write_text(json.dumps(rows, indent=2))
