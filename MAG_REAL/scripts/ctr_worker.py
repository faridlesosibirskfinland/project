"""Pipe-only X05 training and inference. No paths accepted for model/data I/O."""

import io
import encodings.cp437  # noqa: F401 - zipfile needs this codec when restoring NumPy weights after lockdown
import json
from pathlib import Path
import sys
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from worker_guard import restrict
from boot import need


def send(**row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


def main():
    request = json.loads(sys.stdin.buffer.readline())
    method, params = request["method"], request["params"]
    seed = request["seed"]
    categories, numbers = request["sizes"], request["numbers"]
    fields = len(categories) + numbers
    if method != "PriorCTR":
        import numpy as np

        sizes = np.array(categories + [1] * numbers, dtype=np.int64)
        offsets = sizes.cumsum() - sizes
        if method == "LightGBM":
            sys.path.insert(0, str(HERE.parents[1] / "checked/scripts"))
            from mag_numeric import load_booster

            library = load_booster()
            # Anonymous scratch handle created in a fresh worker directory
            # before denying filesystem access. No other dataset fd is passed.
            count = request["count"]
            need(shutil.disk_usage(".").free > count * fields * 8, "CTR_LIGHTGBM_DISK")
            temporary = tempfile.TemporaryFile(dir=".")
            X = np.memmap(temporary, dtype=np.float64, mode="w+", shape=(count, fields))

            class Matrix(library.Sequence):
                batch_size = 4096

                def __len__(self):
                    return count

                def __getitem__(self, selection):
                    return np.array(X[selection], copy=True)

        else:
            import torch as T
            from heldout import Ads
            from ctr_step import use_sparse_updates, step

            T.set_num_threads(1)
            T.set_num_interop_threads(1)
            T.manual_seed(seed)
            with io.BytesIO() as buf:
                np.savez(buf, warmup=np.zeros(1))
                buf.seek(0)
                with np.load(buf, allow_pickle=False) as data:
                    data["warmup"]
            model = use_sparse_updates(Ads(method, int(sizes.sum()), fields, params["rank"]))
    mode = restrict(request["deny"])
    send(mode=mode)
    seen = positives = 0
    finished = False
    count = request["count"]
    if method == "LightGBM":
        Y = np.empty(count, dtype=np.int32)
    for line in sys.stdin.buffer:
        row = json.loads(line)
        action = row["action"]
        need((action == "predict") == finished, "CTR_PHASE")
        if action in ("restore", "save"):
            need(
                method not in ("LightGBM", "PriorCTR") and (seen == 0 if action == "restore" else seen > 0),
                "CTR_CHECKPOINT_PHASE",
            )
        if action == "save":
            buf = io.BytesIO()
            np.savez(buf, **{k: v.numpy() for k, v in model.state_dict().items()})
            send(length=buf.tell())
            sys.stdout.buffer.write(buf.getbuffer())
            sys.stdout.buffer.flush()
            continue
        if action == "restore":
            with np.load(io.BytesIO(sys.stdin.buffer.read(row["length"])), allow_pickle=False) as data:
                model.load_state_dict({k: T.from_numpy(data[k]) for k in data.files}, strict=True)
            seen = row["seen"]
            need(type(seen) is int and 0 < seen <= count, "CTR_RESTORE_COUNT")
            send(seen=seen)
            continue
        if action == "finish":
            need(seen == count and seen > 0, "TRAIN_COUNT")
            if method == "LightGBM":
                data = library.Dataset(Matrix(), label=Y, categorical_feature=list(range(len(categories))))
                model = library.train(
                    dict(
                        objective="binary",
                        verbosity=-1,
                        deterministic=True,
                        force_col_wise=True,
                        seed=seed,
                        num_threads=1,
                        learning_rate=params["lr"],
                        num_leaves=params["leaves"],
                        min_data_in_leaf=params["min_leaf"],
                    ),
                    data,
                    num_boost_round=params["rounds"],
                )
                del X, Y
                temporary.close()
            elif method != "PriorCTR":
                model.eval()
            finished = True
            send(trained=seen)
            continue
        n = len(row["x"])
        need(n > 0 and (finished or seen + n <= count), "CTR_BATCH_COUNT")
        if method != "PriorCTR":
            raw = np.asarray(row["x"], dtype=np.float64)
            need(raw.shape == (n, fields) and np.isfinite(raw).all(), "CTR_FEATURE_SHAPE")
            if method != "LightGBM":
                ids = np.zeros_like(raw, dtype=np.int64)
                ids[:, : len(categories)] = raw[:, : len(categories)]
                need(
                    np.array_equal(ids[:, : len(categories)], raw[:, : len(categories)]), "CTR_FRACTIONAL_ID"
                )
                need((ids >= 0).all() and (ids < sizes).all(), "CTR_CATEGORY_RANGE")
                raw[:, : len(categories)] = 1
                args = T.from_numpy(ids + offsets), T.tensor(raw, dtype=T.float32)
        if action == "train":
            y = row["y"]
            need(len(y) == n and set(y) <= {0, 1}, "CTR_LABELS")
            if method == "PriorCTR":
                positives += sum(y)
            elif method == "LightGBM":
                X[seen : seen + n], Y[seen : seen + n] = raw, y
            else:
                model.zero_grad(set_to_none=True)
                loss = T.nn.functional.binary_cross_entropy_with_logits(
                    model(*args), T.tensor(y, dtype=T.float32)
                )
                need(T.isfinite(loss).item(), "CTR_NONFINITE_LOSS")
                loss.backward()
                step(model, params["lr"], params["clip_norm"])
            seen += n
            send(seen=seen)
        elif action == "predict":
            if method == "PriorCTR":
                scores = [positives / seen] * n
            elif method == "LightGBM":
                scores = model.predict(raw, num_threads=1).tolist()
            else:
                with T.no_grad():
                    scores = model(*args).sigmoid().tolist()
            send(scores=scores)
        else:
            raise ValueError("CTR_ACTION")


if __name__ == "__main__":
    main()
