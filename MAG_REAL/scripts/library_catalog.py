"""Connect optional R01 models to the existing stop-aware ranking and result store."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
from boot import need


@contextmanager
def scorer(
    path, signature, method, matrix, stop, *, seed, epochs, batch, params, gpu=False
):
    from library_engine import Worker, Interaction, torch, GENERAL
    import numpy as np

    need(method in GENERAL and type(epochs) == int and epochs > 0, "GRID")
    # No fabricated scores for items for which this adapter cannot learn an ID.
    need((matrix.getnnz(axis=0) > 0).all(), "COLD_CATALOG_REQUIRES_RULE")
    with tempfile.TemporaryDirectory(dir=Path(path).parent) as tmp:
        root = Path(tmp)
        (root / "train").mkdir()
        with (root / "train/train.inter").open(
            "w", encoding="ascii", newline="\n"
        ) as f:
            f.write("user_id:token\titem_id:token\n")
            for u in range(matrix.shape[0]):
                if stop():
                    raise InterruptedError
                for i in matrix.indices[matrix.indptr[u] : matrix.indptr[u + 1]]:
                    f.write(f"u{u}\ti{i}\n")
        worker = Worker(root, method, seed, batch, params, gpu)
        try:
            ds = worker.data
            users = ds.token2id("user_id", [f"u{i}" for i in range(matrix.shape[0])])
            columns = (
                np.asarray(
                    ds.token2id("item_id", [f"i{i}" for i in range(matrix.shape[1])])
                )
                - 1
            )
            need(sorted(columns) == list(range(matrix.shape[1])), "CANONICAL_IDS")
            worker.fit_until(epochs, Path(path).with_name(signature + ".pt"), stop)

            def score(row):
                q = Interaction({"user_id": torch.tensor([int(users[row])])})
                return worker.scores(q)[0, columns]

            yield score
        finally:
            worker.close()
