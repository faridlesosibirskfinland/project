"""Contract checks with sampled real training fragments. Never publish scores as experiment results."""

import sys, os, collections, csv, hashlib, tempfile, json, itertools
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / d) for d in ("MAG_REAL/scripts", "checked/scripts")]
from heldout import *

T.set_num_threads(1)
src = Path(sys.argv[1])


def parts(p, reverse):
    if p == "MI":
        path = src / "data/verified52/MI"
        if not reverse:
            return mind_data(path, 128)
        from datetime import datetime

        rows = [
            s.rstrip("\n").split("\t")
            for s in itertools.islice(
                (path / "behaviors.tsv").open(encoding="utf8"), 128
            )
        ]
        rows.sort(key=lambda r: (datetime.strptime(r[2], "%m/%d/%Y %I:%M:%S %p"), r[0]))
        a, b = bounds([datetime.strptime(r[2], "%m/%d/%Y %I:%M:%S %p") for r in rows])
        for r in rows[a:]:
            r[4] = " ".join(w[:-1] + str(1 - int(w[-1])) for w in r[4].split())
        import shutil

        with tempfile.TemporaryDirectory() as d:
            target = Path(d)
            shutil.copyfile(path / "news.tsv", target / "news.tsv")
            (target / "behaviors.tsv").write_text(
                "".join("\t".join(r) + "\n" for r in rows), encoding="utf8"
            )
            return mind_data(target, 128)
    data = []
    clock = []
    with (src / (p + ".part")).open(newline="") as f:
        if p == "AV":
            reader = csv.reader(f)
            next(reader)
            seen = collections.Counter()
            for row in reader:
                if seen[row[2]] < 256:
                    seen[row[2]] += 1
                    data.append(row[1:])
                    clock.append(int(row[2]))
                if len(data) == 1280:
                    break
        else:
            data = list(itertools.islice(csv.reader(f, delimiter="\t"), 1280))
    if reverse:
        a, b = bounds(clock or range(len(data)))
        for r in data[a:]:
            r[0] = str(1 - int(r[0]))
    return ctr_data(data, clock or None)


report = []
for p in ("CR", "AV", "MI"):
    base = parts(p, False)
    mut = parts(p, True)
    train, y = base[0]
    other, y2 = mut[0]
    assert np.array_equal(y, y2)
    print(p, [len(q.keys) for q, t in base])
    for (q, t), (q2, t2) in zip(base, mut):
        assert q.keys == q2.keys and np.array_equal(q.features, q2.features)
        assert all(np.array_equal(q.context[k], q2.context[k]) for k in q.context)
    assert not set(base[1][0].keys).intersection(base[2][0].keys)
    for name in NEWS if p == "MI" else CTR:
        for (q, t), (q2, t2) in zip(base[1:], mut[1:]):
            assert np.array_equal(t, 1 - t2)
            args = (17, 2, 16 if p == "MI" else 64)
            a = predict(name, train, y, q, *args)
            b = predict(name, other, y2, q2, *args)
            assert np.array_equal(a, b) and np.isfinite(a).all(), name
            stats = evaluate(name, q, t, a)
            assert all(v is None or np.isfinite(v) for v in stats.values())
        if name not in (
            "LightGBM",
            "LambdaMART",
            "PriorCTR",
            "Random",
            "PastCTR",
            "TFIDF-Cos",
        ):
            with tempfile.TemporaryDirectory() as temp:
                f = Path(temp) / "mid.pt"
                count = itertools.count()
                try:
                    predict(name, train, y, q, *args, f, lambda: next(count) > 3)
                except Interrupted:
                    pass
                else:
                    raise AssertionError("cancel")
                assert f.exists()
                assert np.array_equal(a, predict(name, train, y, q, *args, f))
                try:
                    predict(name, train, 1 - y, q, *args, f)
                except RuntimeError as e:
                    assert "CHECKPOINT_INPUT" in str(e)
                else:
                    raise AssertionError("changed train")
                f.write_bytes(f.read_bytes()[:-2])
                try:
                    predict(name, train, y, q, *args, f)
                except RuntimeError as e:
                    assert "CHECKPOINT_HASH" in str(e)
                else:
                    raise AssertionError("corruption")
                print("CHECKPOINT", name, "PASS")
        print("BLIND", name, "PASS")
        report.append(
            dict(
                profile=p,
                method=name,
                groups=[len(q.keys) for q, t in base],
                hidden_labels="INVARIANT",
                checkpoint=name
                not in (
                    "LightGBM",
                    "LambdaMART",
                    "PriorCTR",
                    "Random",
                    "PastCTR",
                    "TFIDF-Cos",
                ),
            )
        )
assert len(report) == 25
Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")
