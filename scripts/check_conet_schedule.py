from dataclasses import replace
from pathlib import Path
import tempfile
import json
import numpy as np
from check_conet_core import config
from boot import sha
from r17_inputs import history
from conet_schedule import observed, fit, populations


def go():
    return False


with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    (root / "checked").mkdir()
    directory = root / "data/mag_verified_cache"
    directory.mkdir(parents=True)
    pins = {}
    for name, data in (
        ("AB.csv", "a,X,5,1\na,Y,3,2\nb,Y,2,2\nc,X,4,3\nd,P,4,2\n"),
        ("AS.csv", "a,K,5,1\nb,K,2,2\nc,X,5,3\ne,Q,3,2\na,L,4,9\n"),
    ):
        path = directory / name
        path.write_text(data)
        pins[name] = dict(size=path.stat().st_size, sha=sha(path))
    (root / "checked/inputs.json").write_text(json.dumps(dict(files=pins)))
    for profile in ("CD", "DC"):
        with history(root, profile, 5, go) as (db, info):
            parts = observed(db, 4, 2**20, go)
            groups = populations(db)
            assert [len(x) for x in groups.values()] == [3, 1, 1]
            assert len(parts["joint"].users_a) == 2
            assert sum(b.mask_a.sum() + b.mask_b.sum() for b in parts.values()) == 9
            assert np.array_equal(parts["joint"].users_a, parts["joint"].users_b)
            cfg = replace(config(), users=5, items_a=info["items_a"], items_b=info["items_b"])
            opts = dict(
                epochs=3,
                batch_size=1,
                order=["a", "b", "joint"],
                shuffle=True,
                checkpoint_interval=2,
                source_binding=info,
                max_bytes=2**24,
            )
            ref, _ = fit(cfg, parts, work=root / profile, stop=go, **opts)
            count = iter(range(9999))
            saved = root / (profile + "resume")
            try:
                fit(cfg, parts, work=saved, stop=lambda count=count: next(count) > 9, **opts)
            except InterruptedError:
                pass
            else:
                raise AssertionError("pause ignored")
            model, receipt = fit(cfg, parts, work=saved, stop=go, **opts)
            assert receipt["completed"] and model.steps == ref.steps
            for key in ref.params:
                np.testing.assert_array_equal(model.params[key], ref.params[key])
            assert len(list(saved.glob("*.npz"))) == 1
            try:
                fit(cfg, parts, work=saved, stop=go, **dict(opts, epochs=4))
            except RuntimeError as err:
                assert "CHANGED_TRAINING" in str(err)
            else:
                raise AssertionError("changed schedule accepted")
            print("PASS", profile, "joint and residual, 3 epochs, interrupted Adam replay", model.steps)
