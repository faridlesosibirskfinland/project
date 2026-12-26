from pathlib import Path
import sys, tempfile, os

root = Path.cwd()
sys.path[:0] = [
    str(root / p) for p in ("MAG_REAL/scripts", "MAG_Handoff/app", "scripts")
]
from executor_core import predict_catalog
from boot import need
import torch

torch.set_num_threads(1)
events = [(1, u, (u + i) % 24, True) for u in range(24) for i in (0, 1, 3)]
with tempfile.TemporaryDirectory() as td:
    os.chdir(td)
    for m in ("NeuMF", "NGCF", "DiffRec", "RecVAE"):
        p = Path(td) / (m + ".db")
        args = [p, events, 2, m, dict(seed=21, epochs=1, batch=64, params={}), 10]
        rank = predict_catalog(*args, lambda: False)
        need(rank == predict_catalog(*args, lambda: True), "CACHE")
        need(
            len(rank) == 24
            and all(
                len(set(ids)) == 10 and not ({u, (u + 1) % 24, (u + 3) % 24} & set(ids))
                for u, ids in rank
            ),
            "HISTORY",
        )
        print("PASS R01 FIXTURE ONLY", m, len(rank))
