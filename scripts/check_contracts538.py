"""Audit engineering tensors, including every row (not only the displayed prefix)."""

import os, sys, json, hashlib, copy
from pathlib import Path
from unittest.mock import patch

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")
]
import numpy as np
from boot import read, need
import measure, probe, adapters, queue_real as qr
from ranking_core import top
from study_metrics import ranking

reg = read(root / "checked/inputs.json")["profiles"]
refs = read(root / "audit/npz_arrays.json")
plan = read(root / "checked/scope.json")["cells"]
out = []
original = probe.verify


def capture(scores, x, pool, active, t, m, d):
    global s
    s = np.array(scores, copy=True)
    return original(scores, x, pool, active, t, m, d)


def inspect(p, t, m, src):
    d, x, pool, active, y, style = measure.split(p, t, src)
    initial = measure.array_id(src)
    with patch.object(probe, "verify", capture):
        v = measure.measure(p, t, m, src)
    need(initial == measure.array_id(src), "INPUT_MUTATED")
    need(np.isfinite(s).all(), "NONFINITE")
    row = dict(
        input=initial, output=measure.digest(s), split=style, updates=v["updates"]
    )
    if t.startswith("R"):
        count = hit = empty = tied = 0
        for u in np.flatnonzero(active):
            ids = np.flatnonzero(pool[u])
            if not len(ids):
                empty += 1
                continue
            k = 20 if t == "R09" else 10
            a = top(s[u], np.flatnonzero(~pool[u]), k)
            b = sorted(ids, key=lambda i: (-float(s[u, i]), int(i)))[:k]
            need(a.tolist() == b, "TOP_ORDER")
            if (
                len(ids) > k
                and (s[u, ids] == s[u, b[-1]]).sum() > (s[u, a] == s[u, b[-1]]).sum()
            ):
                tied += 1
            if y is not None:
                truth = set(ids[y[u, ids] > 0])
                if truth:
                    hit += 1
                    z = ranking(ids[::-1], s[u, ids[::-1]], truth, k)
                    need(
                        abs(z["recall"] - len(truth.intersection(b)) / len(truth))
                        < 1e-12,
                        "RECALL",
                    )
            count += 1
        need(count > 0, "EMPTY_POOL")
        row.update(
            requests=count,
            reachable=hit if y is not None else None,
            empty=empty,
            boundary_ties=tied,
        )
    elif t in ("X07", "X08"):
        need(np.all((s >= 0) & (s <= 1)) and np.max(abs(s.sum(1) - 1)) < 1e-5, "POLICY")
        row.update(requests=len(s))
    else:
        if t == "X05":
            need(((s >= 0) & (s <= 1)).all(), "CTR")
        if y is not None:
            need(s.shape == y.shape, "SHAPE")
        row.update(requests=int((y > 0).sum()) if y is not None else None)
    return row


for p in sorted({c["dataset"] for c in plan}):
    base = None
    if p in refs:
        with np.load(root / "data/samples" / (p + ".npz"), allow_pickle=False) as pack:
            base = dict(pack)
        need(qr.arrhash(base) == refs[p], p)
    folder = Path(sys.argv[1]) / "data/verified52" / p
    raw = [root / "data/mag_verified_cache" / n for n in reg.get(p, [])]
    cache = {}
    for c in plan:
        if c["dataset"] != p:
            continue
        t, m = c["task"], c["method"]
        row = dict(profile=p, task=t, method=m)
        files = tuple(adapters.required(p, m))
        try:
            if files not in cache:
                adapters.inspect_inputs(folder, files)
                cache[files] = adapters.convert(p, folder, raw, base, m)
            row.update(inspect(p, t, m, copy.deepcopy(cache[files])))
        except Exception as e:
            row.update(error=type(e).__name__ + " " + str(e)[:100])
            print(p, t, m, row["error"])
        out.append(row)
    print(p, len(out), flush=True)
Path(sys.argv[2]).write_text(
    json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
)
need(len(out) == 538 and not any("error" in r for r in out), "CONTRACT_FAILURE")
