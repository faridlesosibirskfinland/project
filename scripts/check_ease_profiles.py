"""Plan large R01 solves from prior aggregate counts and check disk paths on invented matrices."""

from contextlib import closing
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

import numpy as np
from scipy import sparse
from study_inventory import ROOT, SCIENCE, read
from executor_core import fit
import ease_disk
from ranking_core import top

pins = read(ROOT / "project/RANKING_SOURCE_PINS.json")["R01"]
windows = read(SCIENCE / "windows.json")
for profile, log in [("ML20", "ml"), ("GO", "dual"), ("AB", "ab")]:
    (path,) = (ROOT / "logs").glob("close29_" + log + "_population_*.log")
    (record,) = (
        json.loads(row)
        for row in path.read_text().splitlines()
        if row.startswith('{"profile": "' + profile + '"')
    )
    counts = pins[profile]["counts"]
    assert sum(counts) == record["rows"] and record["source"] == windows[profile]["sha256"]
    for i, phase in enumerate(("validation", "test"), 1):
        info = record[phase]
        # All prior rows upper-bound the number of positive binary edges.
        spec = ease_disk.requirements(info["train_users"], info["catalog"], sum(counts[:i]), 8 * 2**30)
        assert spec["dense_bytes"] > 8 * 2**30 >= spec["workspace"] and not info["record_differences"]
        assert spec["axis"] == ("users" if profile == "GO" else "items")
        print(profile, phase, "past rows bound", sum(counts[:i]), "catalog", info["catalog"], spec)


def refused(fn, code):
    try:
        fn()
    except RuntimeError as err:
        assert code in str(err)
    else:
        raise AssertionError(code)


with tempfile.TemporaryDirectory() as work, patch.object(tempfile, "tempdir", work):
    rng = np.random.default_rng(42)
    for n, m, axis in [(113, 89, "items"), (73, 127, "users")]:
        x = sparse.csr_matrix((rng.random((n, m)) < 0.24).astype(float))
        budget = 64 * (x.nnz + n + m + 2) + 128 * min(n, m) * 9
        spec = ease_disk.requirements(n, m, x.nnz, budget)
        assert spec["axis"] == axis and spec["width"] == 9 and budget < 40 * m * m

        def model(reg=100.0, stop=lambda: False):
            return fit("EASE", x, reg=reg, stop=stop, max_bytes=budget)

        with patch.object(ease_disk.shutil, "disk_usage") as disk:
            disk.return_value.free = spec["free_required"] - 1
            with patch.object(ease_disk.tempfile, "TemporaryFile", side_effect=AssertionError):
                refused(model, "EASE_DISK")
            disk.side_effect = [SimpleNamespace(free=spec["free_required"])] * 4 + [
                SimpleNamespace(free=ease_disk.RESERVE)
            ]
            refused(model, "EASE_DISK")
        assert not list(Path(work).iterdir())
        tick = iter(range(10000))
        try:
            model(stop=lambda: next(tick) > 30)
        except InterruptedError:
            assert not list(Path(work).iterdir())
        else:
            raise AssertionError("pause ignored")
        for reg in (100.0, 500.0):
            ref = fit("EASE", x, reg=reg, max_bytes=8 * 2**30)
            with closing(model(reg)) as disk:
                actual = np.stack([disk(i) for i in range(n)])
                expected = np.stack([ref(i) for i in range(n)])
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=2e-13)
                for i in range(n):
                    seen = x[i].indices
                    np.testing.assert_array_equal(top(actual[i], seen, 10), top(expected[i], seen, 10))
            assert not list(Path(work).iterdir())
            print(
                "PASS",
                axis,
                reg,
                n,
                "complete score vectors and masked Top-10 lists",
                abs(actual - expected).max(),
            )
print("PASS disk reserve before and during fit, interruption cleanup and full retry on synthetic inputs only")
