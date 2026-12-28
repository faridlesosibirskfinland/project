"""Read-only malformed-CSR boundary probe; no model construction/training."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "MAG_REAL/scripts"),
    "/workspace/scratch/506e1841ab37/ease_probe_scipy115"]
import numpy as np
from scipy import sparse
import r01_irgan

print("PURPOSE: independent negative-column CSR validation probe; no training")
params = dict(dtype="float64", g_rank=2, d_rank=2, d_batch_pairs=2,
              g_samples_per_positive=1, g_pretrain_candidates=1, max_bytes=2**20)
matrix = sparse.csr_matrix((np.array([1.]), np.array([-1]), np.array([0, 1])), shape=(1, 3))
try:
    matrix.check_format(full_check=True)
except ValueError as error:
    print("SCIPY_REJECTS:", str(error))
else:
    raise AssertionError("INVALID_FIXTURE")
try:
    output, _ = r01_irgan._matrix(matrix, params, lambda: False)
except (RuntimeError, ValueError) as error:
    print("PASS: adapter refuses malformed CSR:", type(error).__name__, str(error))
else:
    print("FINDING: adapter accepts invalid negative column", output.indices.tolist())
    print("IMPACT: downstream Torch interprets -1 as the final item; malformed input can silently change meaning")
    raise SystemExit(2)
print("STATUS: PASS_INPUT_BOUNDARY")
