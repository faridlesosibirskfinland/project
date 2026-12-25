"""Offline diagnostic only. Requires a previous MAG_REAL export and verified local engineering inputs."""

import os, sys, math, json, zipfile, collections, hashlib, copy
from pathlib import Path
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")
]
import numpy as np
import queue_real as qr, measure, probe, adapters, prepare52
from boot import read, need, sha


class Offline:
    def connect(self, url, *args):
        (name,) = [
            k
            for p in prepare52.SOURCES.values()
            for k, v in p.items()
            if v["url"] == url
        ]
        f = (Path(sys.argv[2]) / name).open("rb")
        f.status = 200
        return f


with zipfile.ZipFile(sys.argv[1]) as z:
    need(
        sum(i.file_size for i in z.infolist()) < 40000000 and not z.testzip(), "report"
    )
    cells = json.loads(z.read("cells.json"))
reg = read(root / "checked/inputs.json")
refs = read(root / "audit/npz_arrays.json")
plan = read(root / "checked/scope.json")["cells"]
win = {(c["profile"], c["task"], c["method"]): c for c in cells if c["track"] == "V2"}
need(len(win) == len(plan) == 538, "scope")


def reference(scores, p, t, src):
    d, x, pool, active, y, _ = measure.split(p, t, src)
    if y is None:
        return {}
    if t.startswith("X"):
        e = [float(a - b) for a, b in zip(scores[y > 0], y[y > 0])]
        return (
            dict(
                rmse=math.sqrt(math.fsum(v * v for v in e) / len(e)),
                mae=math.fsum(map(abs, e)) / len(e),
            )
            if e
            else {}
        )
    rows = []
    for u in np.flatnonzero(active):
        hits = set(np.flatnonzero((y[u] > 0) & pool[u]))
        if not hits:
            continue
        order = sorted(
            np.flatnonzero(pool[u]), key=lambda j: (-float(scores[u, j]), j)
        )[:10]
        dcg = math.fsum(1 / math.log2(i + 2) for i, j in enumerate(order) if j in hits)
        ideal = math.fsum(1 / math.log2(i + 2) for i in range(min(len(hits), 10)))
        n = len(hits.intersection(order))
        rows.append((dcg / ideal, n / len(hits), int(n > 0)))
    return {
        k: math.fsum(col) / len(rows)
        for k, col in zip(("ndcg10", "recall10", "hr10"), zip(*rows))
    }


verify = probe.verify


def capture(s, *args):
    global scores
    scores = np.array(s, copy=True)
    return verify(s, *args)


focus = "--cross" in sys.argv
differences = (
    {
        r["num"]
        for r in read(root / "MAG_REAL/science/diagnostics.json")
        if r["same_input"] and not r["same_windows_output"]
    }
    if focus
    else set()
)
result = []
home = Path(sys.argv[3])
for p in sorted(set(k[0] for k in win)):
    raw = [root / "data/mag_verified_cache" / n for n in reg["profiles"].get(p, [])]
    base = None
    if p in refs:
        with np.load(root / "data/samples" / (p + ".npz"), allow_pickle=False) as pack:
            base = dict(pack)
        need(qr.arrhash(base) == refs[p], p)
    if p in adapters.NAMES:
        prepare52.prepare(
            home, p, Offline(), raw[0] if raw else None, lambda: None, print
        )
    folder = home / "data/verified52" / p
    cache = {}
    for (prof, t, m), w in win.items():
        if prof != p or (focus and w["num"] not in differences):
            continue
        files = tuple(adapters.required(p, m))
        if files not in cache:
            cache[files] = adapters.convert(p, folder, raw, base, m)
        src = cache[files]
        r = dict(profile=p, task=t, method=m, num=w["num"])
        try:
            with patch.object(probe, "verify", capture):
                v = measure.measure(p, t, m, copy.deepcopy(src))
            ref = reference(scores, p, t, src)
            delta = max([abs(v[k] - a) for k, a in ref.items()] + [0])
            b = measure.measure(p, t, m, copy.deepcopy(src))
            pin = qr.digest(
                [p, measure.array_id(src), adapters.inspect_inputs(folder, files)]
            )
            r.update(
                same_input=pin == w["input"],
                same_windows_output=v["output"] == w["output"],
                repeat=v["scores"] == b["scores"],
                updates=v["updates"],
                metrics=list(ref),
                delta=delta,
                split=v["split"],
            )
            if focus:
                r["metric_difference"] = {k: abs(v[k] - w[k]) for k in ref if k in w}
            if t in ("R20", "X05") and "clicks" in src:
                changed = copy.deepcopy(src)
                valid = changed.get("shown", np.ones_like(src["clicks"])).astype(bool)
                changed["clicks"][valid] = 1 - src["clicks"][valid]
                r["label_sensitive"] = (
                    v["scores"] != measure.measure(p, t, m, changed)["scores"]
                )
        except Exception as e:
            r["error"] = type(e).__name__ + " " + str(e)[:110]
            print("ERROR", p, t, m, r["error"])
        result.append(r)
    print(p, len(result), flush=True)
    with open(home / ("cross.json" if focus else "diagnostics.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False)
print("METHODS", len(set(x["method"] for x in result)))
for k in ("error", "repeat", "same_input", "same_windows_output", "label_sensitive"):
    print(k, collections.Counter(x.get(k) for x in result))
print(
    "METRICS",
    sum(bool(x.get("metrics")) for x in result),
    max(x.get("delta", 0) for x in result),
)
need(
    len(result) == (len(differences) if focus else 538)
    and not any("error" in x for x in result),
    "incomplete",
)
