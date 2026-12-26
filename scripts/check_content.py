import os, sys, json
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
if len(sys.argv) > 2:
    sys.path.insert(0, str(Path(sys.argv[2]).resolve()))
from content_core import km, geo, hybrid, cohort, lightfm, features, np
from lightfm import __version__

assert __version__ == "1.17"
out = []
for c in json.load(open("checked/scope.json"))["cells"]:
    p, t, name = c["dataset"], c["task"], c["method"]
    if (
        name
        not in (
            "TFIDF-Cos",
            "CF+CBF",
            "SwitchHybrid",
            "CohortPop",
            "LightFM",
            "GeoPop",
            "ContextPop",
        )
        or t == "R20"
    ):
        continue
    with np.load(f"data/samples/{p}.npz") as f:
        d = dict(f)
    if t == "R12":
        seq = d["seq"]
        clock = d["clock"]
        coords = d["coords"]
        z, active = geo(name, seq, clock, coords)
        cut = clock.max(1, keepdims=True)
        changed = (clock == cut) & (seq >= 0)
        q, b = geo(
            name,
            np.where(changed, (seq + 13) % len(coords), seq),
            np.where(changed, clock + 123456, clock),
            coords,
        )
        assert np.array_equal(active, b) and np.array_equal(q, z)
        lat, lon = np.radians(coords).T
        unit = np.stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=1
        )
        ref = 6371 * np.arccos(np.clip(unit @ unit.T, -1, 1))
        assert np.max(abs(ref - km(coords, coords))) < 0.001
        check = "FUTURE_TIME_AND_LOCATION"
    else:
        mask = d["mask"] > 0
        if t == "R05":
            mask[:10] = False
        elif t == "R06":
            mask[:, :20] = False
        else:
            mask &= d["last"] < d["last"].max(1, keepdims=True)
        x = (mask & (d["R"] >= 4)).astype(float)
        assert x.any()
        if name == "LightFM":
            U = d.get("U") if t == "R05" else None
            V = d.get("V") if t != "R05" else None
            assert not features(U, x.any(1))[~x.any(1), : len(x)].nnz
            assert not features(V, x.any(0))[~x.any(0), : x.shape[1]].nnz
            z = lightfm(x, U, V)
            assert np.array_equal(z, lightfm(x, U, V))
            check = "LIGHTFM_1.17_BPR"
        elif name == "CohortPop":
            z = cohort(x, d["U"])
            assert np.array_equal(z, cohort(x, d["U"][:, ::-1]))
            assert not x[:10].any()
            check = "COHORT_COLUMN_ORDER"
        else:
            f = d["text"] if name == "TFIDF-Cos" else d["V"]
            z = hybrid(name, x, f, mask.any(0))
            np.testing.assert_allclose(
                z, hybrid(name, x, f[:, ::-1], mask.any(0)), atol=1.0e-10
            )
            check = "FEATURE_COLUMN_ORDER"
    assert np.isfinite(z).all() and len(z) > 0
    out.append(
        dict(
            profile=p,
            method=name,
            task=t,
            check=check,
            rows=len(z),
            nonconstant=int((np.ptp(z, axis=1) > 0).sum()),
        )
    )
    print(t, p, name, len(z), out[-1]["nonconstant"])
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
