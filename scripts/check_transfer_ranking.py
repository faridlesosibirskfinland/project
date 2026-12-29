"""Small cross-domain ranking tests. No scientific settings or private inputs."""

from dataclasses import replace
from pathlib import Path
import tempfile, json
import numpy as np
from check_conet_core import config, CoNet
from r17_inputs import history
from r17_ranking import queries, target_matrix, control, conet_top
from boot import sha


def reject(fn):
    try:
        fn()
    except RuntimeError as err:
        print("PASS rejection", err)
        return
    raise AssertionError("MISSING_REJECTION")


def go():
    return False


with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    folder = root / "data/mag_verified_cache"
    folder.mkdir(parents=True)
    (root / "checked").mkdir()
    pins = {}
    for name, prefix, other in (("AB.csv", "a", "b"), ("AS.csv", "b", "a")):
        path = folder / name
        text = f"u,{prefix}0,5,1\nu,{prefix}0,4,2\nu,{other}2,1,1\n{prefix},{prefix}0,5,2\nn{prefix},{prefix}0,4,1\nn{other},{prefix}0,2,2\nu,h,5,5\n"
        text += "".join(f"user{i},{prefix}{i},5,1\n" for i in range(1, 21))
        path.write_text(text)
        pins[name] = dict(size=path.stat().st_size, sha=sha(path))
    (root / "checked/inputs.json").write_text(json.dumps(dict(files=pins)))
    for profile in ("CD", "DC"):
        with history(root, profile, 5, go) as (db, info):
            users, x = target_matrix(db, go, 2**20)
            names = dict(db.execute("select reviewer,uid from reviewers"))
            groups = {q.user: q for q in queries(db, go)}
            warm = groups[names["u"]]
            (cold,) = [q for q in groups.values() if q.population == "target_cold"]
            (negative,) = [q for q in groups.values() if q.population == "target_negative_only"]
            assert warm.population == "warm" and len(warm.seen) == 3
            assert x.nnz == 23 and x.shape == (23, 22)
            assert not db.execute("select 1 from catalogs where asin='h'").fetchall()
            m = CoNet(
                replace(config(), users=info["users"], items_a=info["items_a"], items_b=info["items_b"])
            )
            for q in [warm, cold]:
                ids = np.arange(info["items_b"])
                scores = m.predict("b", np.full_like(ids, q.user), ids)
                want = sorted(set(ids) - set(q.seen), key=lambda j: (-scores[j], j))[:10]
                for batch in (1, 3, 100):
                    assert conet_top(m, q, batch=batch, max_bytes=2**20, stop=go) == want
            pop = control(db, "MostPopular", params={}, seed=17, stop=go, max_bytes=2**20)
            bpr = control(
                db,
                "BPR-MF",
                params=dict(rank=3, steps=2, reg=0.1, lr=0.01),
                seed=17,
                stop=go,
                max_bytes=2**20,
            )
            for rank in [pop(warm), bpr(warm)]:
                assert len(set(rank)) == 10 and not set(rank).intersection(warm.seen)
            assert len(pop(cold)) == 10
            reject(lambda: bpr(cold))
            reject(lambda: pop(negative))
            reject(lambda: conet_top(m, warm, batch=3, max_bytes=1, stop=go))
            print(
                "PASS",
                profile,
                "target-only popularity/BPR, CoNet exact blocked top10, common ASIN, negatives, boundary",
            )
