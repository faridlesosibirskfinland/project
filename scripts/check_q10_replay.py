"""Engineering only. Compare clean training to a fresh model restoring the last completed mini-batch."""

from q10_inputs import out, need, np, root
import torch as T, tempfile, sys, json, hashlib
from pathlib import Path
from explicit_core import split, predict
from heldout import news_score, mind_data, Interrupted

T.set_num_threads(1)


def replay(name, p, call):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.pt"

        def run(path, stop):
            T.manual_seed(73)
            return call(path, stop)

        y = run(None, lambda: False)
        n = 0

        def stop():
            nonlocal n
            n += 1
            return n > 3

        try:
            run(path, stop)
        except InterruptedError:
            pass
        else:
            raise RuntimeError("NO_STOP")
        need(any(path.parent.glob("state.pt*")), "NO_BIN")
        z = run(path, lambda: False)
        need(
            np.isfinite(y).all() and np.ptp(y) > 0 and np.array_equal(y, z),
            "REPLAY_DRIFT",
        )
        print("EXACT", name, p, y.shape, flush=True)
        return dict(
            method=name,
            profile=p,
            scope="BATCH_REPLAY",
            shape=list(y.shape),
            sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        )


def main():
    rows = []
    for p, t, models in [
        ("DP", "X03", ["NeuCMFi"]),
        ("YM", "X04", ["IndNeuMF", "MONeuMF"]),
    ]:
        with np.load(out / (p + ".npz")) as d:
            data = split(t, d["pairs"], d["side"])
            a, y = data[0]
            b, target = data[1]
            need(not set(map(tuple, a.features)) & set(map(tuple, b.features)), "LEAK")
            altered = d["pairs"].copy()
            altered[list(b.keys), 2] += 1
            side = d["side"].copy()
            if p == "YM":
                side[list(b.keys)] += 1
            alt = split(t, altered, side)
            need(
                np.array_equal(alt[0][1], y)
                and np.array_equal(alt[1][0].features, b.features),
                "HIDDEN",
            )
            for name in models:
                rows.append(
                    replay(
                        name,
                        p,
                        lambda path, stop: predict(
                            name,
                            a,
                            y,
                            b,
                            seed=73,
                            epochs=2,
                            batch=128,
                            location=path,
                            stop=stop,
                        ),
                    )
                )
    (a, y), (b, _), _ = mind_data(out, limit=400)
    need(not set(a.keys) & set(b.keys), "NEWS_LEAK")
    for name in ["NRMS", "NAML", "LSTUR"]:
        rows.append(
            replay(
                name,
                "MI",
                lambda path, stop: news_score(name, a, y, b, 73, 2, 16, path, stop),
            )
        )
    (out / "replay.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
