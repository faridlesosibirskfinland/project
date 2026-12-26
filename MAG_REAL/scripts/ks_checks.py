"""Offline-only checks for two X08 policies. Never writes to either experiment queue."""

import json, uuid
import numpy as np
from boot import need, sha, now, read
import adapters, probe, measure


def compare(data):
    x = data["action"]
    q = data["immediate"]
    need(
        q.shape == x.shape
        and len(x) > 0
        and x.shape[1] >= 2
        and np.isfinite(q).all()
        and ((0 <= q) & (q <= 1)).all(),
        "REWARD_FORMAT",
    )
    rows = []
    for name in ("UniformPolicy", "MyopicPolicy"):

        def score(d):
            return probe.scoring(name, d, x, "X08")

        got = score(data)
        altered = dict(
            data,
            reward=np.full(len(x), np.nan),
            nextstate=np.full_like(data["nextstate"], np.nan),
        )
        need(np.array_equal(got, score(altered)), "FUTURE_DEPENDENCE")
        ref = (
            np.full(x.shape, 1 / x.shape[1])
            if name == "UniformPolicy"
            else np.eye(x.shape[1])[[max(range(len(z)), key=lambda i: z[i]) for z in q]]
        )
        need(
            got.shape == x.shape and np.allclose(got, ref, rtol=0, atol=1e-12),
            "POLICY_VALUE",
        )
        rows.append(
            dict(
                method=name,
                check="FORMULA_AND_HIDDEN_REWARD",
                output=measure.digest(got),
            )
        )
    return rows


def local(root):
    raw = root / "data/mag_verified_cache/KS.gz"
    directory = root / "data/verified52/KS"
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    file = logs / ("ks_" + uuid.uuid4().hex + ".json")
    r = dict(
        task="X08",
        profile="KS",
        start=now(),
        admission=False,
        status="BLOCKED",
        checks=[],
    )
    try:
        meta = read(root / "checked/inputs.json")["files"]["KS.gz"]
        need(raw.is_file() and not raw.is_symlink(), "MISSING_KS")
        need(raw.stat().st_size == meta["size"] and sha(raw) == meta["sha"], "KS_HASH")
        r["source"] = meta["sha"]
        adapters.inspect_inputs(directory, adapters.NAMES["KS"])
        d = adapters.kuai(directory, raw)
        r.update(
            input=measure.array_id(d),
            rows=len(d["action"]),
            checks=compare(d),
            status="COMPONENT_ONLY",
        )
    except Exception as e:
        r["reason"] = (
            str(e)
            if isinstance(e, RuntimeError)
            and str(e)
            in (
                "MISSING_KS",
                "KS_HASH",
                "FUTURE_DEPENDENCE",
                "POLICY_VALUE",
                "REWARD_FORMAT",
            )
            else type(e).__name__
        )
    r.update(end=now(), log=file.name)
    with file.open("x", encoding="utf8") as f:
        json.dump(r, f, indent=2)
    print("KS_CHECK", file.name, r["status"], r.get("reason", ""), flush=True)
    return r
