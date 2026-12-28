"""Connect optional R01 models to the existing stop-aware ranking and result store."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
from boot import need
from r01_library_contract import validate_parameters


@contextmanager
def scorer(
    path, signature, method, matrix, stop, *, seed, epochs, batch, params, gpu=False
):
    validate_parameters(method, params)
    from library_engine import Worker, Interaction, torch, GENERAL
    import numpy as np
    import random

    need(method in GENERAL and type(epochs) == int and epochs > 0, "GRID")
    need(matrix.format == "csr" and matrix.has_canonical_format and len(matrix.shape) == 2
         and min(matrix.shape) > 0 and np.isfinite(matrix.data).all()
         and (matrix.data == 1).all() and (matrix.getnnz(axis=1) > 0).all(),
         "R01_BINARY_POSITIVE_USER_MATRIX")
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
        # Metadata declares already-known IDs. It does not create positive or
        # negative interaction records, including for zero-positive columns.
        for suffix, field, prefix, count in (("user", "user_id", "u", matrix.shape[0]),
                                               ("item", "item_id", "i", matrix.shape[1])):
            with (root / "train" / ("train." + suffix)).open("x", encoding="ascii", newline="\n") as file:
                file.write(field + ":token\n")
                for index in range(count):
                    if stop():
                        raise InterruptedError()
                    file.write(prefix + str(index) + "\n")
        worker = Worker(root, method, seed, batch, params, gpu,
                        r01_catalog=matrix.shape, epochs=epochs)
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
            need(sorted(users) == list(range(1, matrix.shape[0] + 1)), "CANONICAL_USERS")
            need(len(ds.inter_feat) == matrix.nnz, "R01_TRAIN_INTERACTIONS_CHANGED")
            worker.fit_until(epochs, Path(path).with_name(signature + ".pt"), stop)

            initial_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                           torch.cuda.get_rng_state_all() if gpu else [])
            next_row = 0

            def reset_scoring_rng():
                random.setstate(initial_rng[0])
                np.random.set_state(initial_rng[1])
                torch.set_rng_state(initial_rng[2])
                if gpu:
                    torch.cuda.set_rng_state_all(initial_rng[3])

            def one(row):
                if stop():
                    raise InterruptedError()
                q = Interaction({"user_id": torch.tensor([int(users[row])])})
                return worker.scores(q)[0, columns]

            def score(row):
                nonlocal next_row
                need(type(row) is int and 0 <= row < matrix.shape[0], "R01_LIBRARY_USER")
                if method != "DiffRec":
                    return one(row)
                # Preserve native stochastic inference in the original canonical
                # order when completed prediction rows are skipped after restart.
                if row < next_row:
                    reset_scoring_rng()
                    next_row = 0
                while next_row <= row:
                    value = one(next_row)
                    next_row += 1
                return value

            score.effective_configuration = worker.effective_configuration
            score.effective_training = worker.effective_training
            score.request_binding = worker.r01_request

            yield score
        finally:
            worker.close()
