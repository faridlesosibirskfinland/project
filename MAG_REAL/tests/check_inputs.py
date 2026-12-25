"""Isolated parser contract tests ONLY. These records are artificial and never enter a run or an application directory."""

import sys, os, io, zipfile, tarfile, csv, json, tempfile
from pathlib import Path

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
ext = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ext / "scripts"))
from boot import home, read, sha

root = home()
sys.path.insert(0, str(root / "checked/scripts"))
from adapters import NAMES, convert, required, inspect_inputs
from measure import measure


def csvfile(p, rows, sep="\t"):
    with p.open("w", encoding="utf8", newline="") as h:
        csv.writer(h, delimiter=sep, lineterminator="\n").writerows(rows)


def make_test(p, folder):
    raw = []
    data = None

    def path(i):
        return folder / NAMES[p][i]

    if p == "MI":
        csvfile(
            path(0),
            [
                [
                    "N" + str(i),
                    "cat" + str(i % 3),
                    "article",
                    "Title " + str(i),
                    "abstract",
                    "link",
                    "[]",
                    "[]",
                ]
                for i in range(60)
            ],
        )
        csvfile(
            path(1),
            [
                [
                    i,
                    "U" + str(i),
                    "11/15/2019 1:15:59 PM",
                    "N2 N5 N7",
                    " ".join(
                        "N%d-%d" % ((j + i) % 32 + 10, int(j == 1)) for j in range(8)
                    ),
                ]
                for i in range(45)
            ],
        )
    if p in ("CR", "AV"):
        rows = [
            [str(i % 2)] + [str((i + j) % 45) for j in range(39 if p == "CR" else 22)]
            for i in range(1024)
        ]
        if p == "AV":
            rows = [["id", "click", "hour"] + list(range(21))] + [
                [i] + r for i, r in enumerate(rows)
            ]
        csvfile(path(0), rows, "," if p == "AV" else "\t")
    if p in ("CI", "Y3"):
        csvfile(
            path(0), [[u, (u + i) % 24, i % 5 + 1] for u in range(29) for i in range(8)]
        )
        csvfile(
            path(1),
            [
                [u, (u + 1) % 29, 1] if p == "CI" else [u, (u + 9) % 24, 3]
                for u in range(29)
            ],
        )
    if p == "MP":
        path(0).write_text(
            json.dumps(
                {
                    "playlists": [
                        {
                            "pid": i,
                            "tracks": [
                                {
                                    "pos": k,
                                    "track_uri": "spotify:track:" + str((i + k) % 44),
                                }
                                for k in range(12)
                            ],
                        }
                        for i in range(31)
                    ]
                }
            )
        )
    if p == "IC":
        csvfile(
            path(0),
            [["user_id", "order_id", "order_number", "eval_set"]]
            + [[i // 5, i, i % 5 + 1, "prior"] for i in range(100)],
            ",",
        )
        csvfile(
            path(1),
            [["order_id", "product_id"]]
            + [[i, (i + j) % 18] for i in range(100) for j in range(4)],
            ",",
        )
    if p == "RD":
        from contracts import fixture, for_task

        d = for_task("R19", fixture())
        n = d["mask"].shape[1]
        data = {k: d[k] for k in ("mask", "seq", "clock", "freq", "response")}
        raw = [folder / "mock.zip"]
        with zipfile.ZipFile(raw[0], "w") as z:
            z.writestr(
                "train_data.jsonl",
                json.dumps(
                    {"messages": [{"text": " ".join("@" + str(i) for i in range(n))}]}
                ),
            )
        csvfile(path(0), [[i, i % 4, i % 9] for i in range(n)])
        csvfile(path(1), [[i, (i + 1) % 9] for i in range(9)])
        csvfile(path(2), [[i, i % 9] for i in range(n)])
    if p == "KS":
        raw = [folder / "mock.gz"]
        log = "user_id,video_id,time_ms\n" + "".join(
            "%d,%d,%d\n" % (i, i % 8, 100 + i) for i in range(20)
        )
        with tarfile.open(raw[0], "w:gz") as f:
            entry = tarfile.TarInfo(
                "KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv"
            )
            entry.size = len(log)
            f.addfile(entry, io.BytesIO(log.encode()))
        csvfile(
            path(0),
            [
                [
                    "user_id",
                    "video_id",
                    "time_ms",
                    "state",
                    "nextstate",
                    "immediate",
                    "reward",
                ]
            ]
            + [
                [
                    i,
                    i % 8,
                    100 + i,
                    json.dumps([i, 1]),
                    json.dumps([i + 1, 2]),
                    json.dumps([int(i % 8 == j) for j in range(8)]),
                    i % 2,
                ]
                for i in range(20)
            ],
            ",",
        )
        path(1).write_text(
            json.dumps(
                dict(
                    source="KuaiSim",
                    version="UNIT_ONLY",
                    weights_sha256="0" * 64,
                    video_ids=list(range(8)),
                )
            )
        )
    (folder / "SHA256SUMS").write_text(
        "".join(sha(folder / f) + "  " + f + "\n" for f in NAMES[p])
    )
    return raw, data


def main():
    scope = read(root / "checked/scope.json")
    n = 0
    with tempfile.TemporaryDirectory() as d:
        for p in NAMES:
            folder = Path(d) / p
            folder.mkdir()
            raw, data = make_test(p, folder)
            for x in scope["cells"]:
                m = x["method"]
                if x["dataset"] != p or not required(p, m):
                    continue
                inspect_inputs(folder, required(p, m))
                a = convert(p, folder, raw, data, m)
                r = measure(p, x["task"], m, a)
                assert r["queries"] > 0
                print("UNIT_ONLY", p, x["task"], m)
                n += 1
            with (folder / NAMES[p][0]).open("ab") as fp:
                fp.write(b"X")
            try:
                inspect_inputs(folder, NAMES[p])
            except RuntimeError as err:
                assert "SHA256" in str(err)
            else:
                raise AssertionError("corruption not detected")
    assert n == 52, n
    print("PASS UNIT_ONLY 52, no real-data credit. Corruption rejected for 9 profiles.")


if __name__ == "__main__":
    main()
