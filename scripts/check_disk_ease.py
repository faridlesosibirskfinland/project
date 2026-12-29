"""Deterministic independent per-target ridge oracle and interruption tests."""

from contextlib import closing
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MAG_REAL/scripts"))
from ranking_core import fit
import ease_disk

rng = np.random.default_rng(42)
x = (rng.random((31, 89)) < 0.09).astype(float)
x[:, 3] = x[:, 5]
x[:, 12] = 0
inputs = sparse.csr_matrix(x)
budget = 64 * (inputs.nnz + sum(x.shape) + 2) + 128 * x.shape[1] * 13
assert ease_disk.layout(89, inputs.nnz, 31, budget)["width"] == 13
assert budget < 40 * 89**2
for reg in (0.25, 100.0, 500.0):
    expected = np.zeros_like(x)
    for j in range(x.shape[1]):
        other = np.delete(x, j, 1)
        expected[:, j] = other @ np.linalg.solve(
            other.T @ other + reg * np.eye(other.shape[1]), other.T @ x[:, j]
        )
    with closing(fit("EASE", inputs, reg=reg, max_bytes=budget)) as score:
        observed = np.array([score(u) for u in range(len(x))])
        np.testing.assert_allclose(observed, expected, atol=2e-13, rtol=1e-10)
        print("PASS disk EASE ridge", reg, "max absolute error", abs(observed - expected).max())
        score.weights.truncate(0)
        try:
            score(0)
        except RuntimeError as e:
            assert "TRUNCATED" in str(e)
        else:
            raise AssertionError("short weights accepted")
    assert score.weights.closed
with tempfile.TemporaryDirectory() as tmp, patch.object(tempfile, "tempdir", tmp):
    for limit in (9, 200):
        counter = iter(range(9999))
        try:
            fit(
                "EASE",
                inputs,
                max_bytes=budget,
                stop=lambda counter=counter, limit=limit: next(counter) >= limit,
            )
        except InterruptedError:
            assert not list(Path(tmp).iterdir())
        else:
            raise AssertionError("missed cancellation")
    with patch.object(ease_disk.shutil, "disk_usage") as usage:
        usage.return_value.free = 0
        try:
            fit("EASE", inputs, max_bytes=budget)
        except RuntimeError as e:
            assert "EASE_DISK" in str(e)
        else:
            raise AssertionError("disk limit ignored")
print("PASS cancellation, resource limits and cleanup")
print("Illustration only, NOT observed catalog", ease_disk.layout(27278, 20000263, 138493, 8 * 2**30))
