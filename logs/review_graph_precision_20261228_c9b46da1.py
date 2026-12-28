"""One independent input-contract counterexample, not a repeated graph suite."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MAG_REAL/scripts"))
import numpy as np
from scipy import sparse
import r01_graph_adapters as adapter

print("PURPOSE: independent review of graph binary validation before dtype conversion")
if np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps:
    print("STATUS: NOT_APPLICABLE longdouble has no additional mantissa")
else:
    almost = np.longdouble(1) + 2 * np.finfo(np.longdouble).eps
    x = sparse.csr_matrix(np.array([[almost, 1, 0], [1, 0, 1]], dtype=np.longdouble))
    assert almost != 1 and np.float64(almost) == 1
    try:
        score = adapter.fit("P3α", x, seed=1, stop=lambda: False,
                            alpha=1, block_items=1, max_bytes=2**20)
    except RuntimeError as exc:
        print("INPUT_REJECTED:", str(exc))
    else:
        print("FINDING: nonbinary longdouble input was rounded to binary before validation")
        print("SCORES_FINITE:", bool(np.isfinite(score(0)).all()))
    print("BOUNDARY: upstream R01 inputs are float64 binary; this affects the adapter's wider advertised CSR contract")
