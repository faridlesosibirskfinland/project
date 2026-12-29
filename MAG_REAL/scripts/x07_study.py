"""Open Bandit: campaign men, random logger, slot 1. No adaptive policy replay."""

from contextlib import closing
import csv
from datetime import datetime
import io
import math
from pathlib import Path
import sqlite3
from statistics import NormalDist
import tempfile
import time
import zipfile

import numpy as np
from boot import need, read
from ctr_full_block import _check, _file_sha, _atomic_json
from ctr_study import worker
from thesis import digest

FIELDS = {"UniformPolicy": None, "GreedyPolicy": None, "SoftmaxPolicy": "temperature", "LinUCB": "alpha"}
BASE = "open_bandit_dataset/random/men/"


def evaluate(output, held):
    pi = np.asarray(output["pi"], dtype=float)
    mu = np.asarray(output["mean"], dtype=float)
    count = np.asarray(held["counts"], dtype=float)
    hits = np.asarray(held["hits"], dtype=float)
    n = len(pi)
    need(
        n > 1
        and pi.shape == mu.shape == count.shape == hits.shape == (n,)
        and (count > 0).all()
        and (hits >= 0).all()
        and (hits <= count).all()
        and (pi >= 0).all()
        and (pi <= 1).all()
        and np.isfinite([count, hits, mu, pi]).all()
        and abs(pi.sum() - 1) < 1e-12
        and (mu >= 0).all()
        and (mu <= 1).all(),
        "POLICY_SUPPORT",
    )
    logged = held["propensity"]
    need(abs(logged - 1 / n) < 1e-12, "NONUNIFORM_LOG")
    weights = pi / logged
    rounds = float(count.sum())
    direct = pi @ mu
    # Influence values of the fixed DR estimator on each action x reward cell.
    positive = direct + weights * (1 - mu)
    negative = direct - weights * mu
    dr = (hits @ positive + (count - hits) @ negative) / rounds
    variance = (hits @ (positive - dr) ** 2 + (count - hits) @ (negative - dr) ** 2) / (rounds - 1)
    margin = NormalDist().inv_cdf(0.975) * math.sqrt(variance / rounds)
    return dict(
        ips=float(hits @ weights / rounds),
        snips=float(hits @ weights / (count @ weights)),
        ess=float((count @ weights) ** 2 / (count @ (weights**2))),
        dr=float(dr),
        rounds=int(rounds),
        dr_interval=[float(dr - margin), float(dr + margin)],
        unit="logged round",
        confidence=0.95,
    )


def aggregate(archive, db, stop):
    def reader(name):
        return csv.DictReader(io.TextIOWrapper(archive.open(BASE + name + ".csv"), encoding="utf-8-sig"))

    items = sorted(reader("item_context"), key=lambda x: int(x["item_id"]))
    n = len(items)
    need(n > 1 and [int(r["item_id"]) for r in items] == list(range(n)), "OB_ACTIONS")
    cols = [np.ones((n, 1)), np.array([[float(r["item_feature_0"])] for r in items])]
    for k in range(1, 4):
        _, codes = np.unique([r[f"item_feature_{k}"] for r in items], return_inverse=True)
        cols.append(np.eye(1 + max(codes))[codes])
    x = np.column_stack(cols)
    need(np.isfinite(x).all(), "OB_FEATURES")
    db.execute("CREATE TABLE rounds(t TEXT, a INTEGER, r INTEGER)")
    rows = 0
    propensity = None
    for row in reader("men"):
        _check(stop)
        if row["position"] != "1":
            continue
        a = int(row["item_id"])
        r = int(row["click"])
        p = float(row["propensity_score"])
        need(
            0 <= a < n and r in (0, 1) and abs(p - 1 / n) < 1e-12 and (propensity is None or propensity == p),
            "OB_PROPENSITY",
        )
        propensity = p
        t = datetime.fromisoformat(row["timestamp"])
        need(t.tzinfo is None, "OB_TIMEZONE")
        db.execute("INSERT INTO rounds VALUES(?,?,?)", (t.isoformat(), a, r))
        rows += 1
    need(rows >= 10, "OB_NO_ROWS")
    db.execute("CREATE INDEX stamp ON rounds(t)")
    a, b = [
        db.execute("SELECT t FROM rounds ORDER BY t LIMIT 1 OFFSET ?", (rows * p // 10,)).fetchone()[0]
        for p in (8, 9)
    ]
    parts = {}
    for name, predicate, args in (
        ("train", "t<?", (a,)),
        ("valid", "t>=? AND t<?", (a, b)),
        ("test", "t>=?", (b,)),
    ):
        data = db.execute(
            "SELECT a,count(*),sum(r) FROM rounds WHERE " + predicate + " GROUP BY a ORDER BY a", args
        ).fetchall()
        need([r[0] for r in data] == list(range(n)), "OB_SUPPORT")
        parts[name] = dict(counts=[r[1] for r in data], hits=[r[2] for r in data], propensity=propensity)
    return x.tolist(), parts, [a, b]


class BanditStudy:
    profile = "OB"
    key = ["X07", "OB"]

    def __init__(self, root, state, spec, signature):
        self.root = Path(root).resolve()
        self.state = Path(state).resolve() / "full_study" / "X07" / "OB"
        self.signature = signature
        self.grids = spec["grids"]
        self.pin = spec["sha256"]
        self.binding = digest([signature, spec])
        need(
            spec["campaign"] == "random/men" and spec["position"] == 1 and set(self.grids) == set(FIELDS),
            "OB_CONTRACT",
        )
        for m, g in self.grids.items():
            field = FIELDS[m]
            need(len(g) == (2 if field else 1) and len({digest(v) for v in g.values()}) == len(g), "OB_GRID")
            for params in g.values():
                need(
                    set(params) == ({field} if field else set())
                    and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in params.values()),
                    "OB_PARAMS",
                )

    def prepare(self, rid, stop):
        src = self.root / "data/mag_verified_cache/OB.zip"
        need(
            not src.is_symlink()
            and src.resolve().is_relative_to(self.root)
            and _file_sha(src, stop) == self.pin,
            "OB_INPUT",
        )
        folder = self.state / digest([self.binding, rid])
        folder.mkdir(parents=True, exist_ok=True)
        need(folder.resolve() == folder, "OB_PATH")
        with (
            tempfile.TemporaryDirectory(dir=folder) as tmp,
            zipfile.ZipFile(src) as z,
            closing(sqlite3.connect(Path(tmp) / "data")) as db,
        ):
            need(len(z.namelist()) == len(set(z.namelist())), "OB_DUPLICATE")
            x, parts, cuts = aggregate(z, db, stop)
        need(_file_sha(src, stop) == self.pin, "OB_CHANGED")
        files = {}
        for name, value in dict(parts, x=x).items():
            path = folder / name
            need(not path.is_symlink(), "OB_SYMLINK")
            if path.exists():
                need(read(path) == value, "OB_PART_CHANGED")
            else:
                _atomic_json(path, value)
            files[name] = _file_sha(path, stop)
        return dict(
            run=rid,
            binding=self.binding,
            files=files,
            cuts=cuts,
            source=self.pin,
            counts={k: sum(v["counts"]) for k, v in parts.items()},
        )

    def _read(self, rid, split, name, stop):
        path = self.state / digest([self.binding, rid]) / name
        need(
            rid == split["run"]
            and split["binding"] == self.binding
            and path.resolve() == path
            and _file_sha(path, stop) == split["files"][name],
            "OB_PART_CHANGED",
        )
        return read(path)

    def predict(self, rid, key, config, split, freeze, stop):
        need(key[:2] == self.key, "OB_KEY")
        train = self._read(rid, split, "train", stop)
        if freeze:
            val = self._read(rid, split, "valid", stop)
            for k in ("hits", "counts"):
                train[k] = [a + b for a, b in zip(train[k], val[k], strict=True)]
        folder = self.state / digest([self.binding, rid])
        request = dict(
            method=key[2],
            params=self.grids[key[2]][config],
            deny=[str(folder / "test"), str(self.root / "data/mag_verified_cache/OB.zip")],
        )
        with worker(request, Path(__file__).with_name("policy_worker.py")) as (call, _, mode):
            return dict(
                call(dict(train, x=self._read(rid, split, "x", stop))),
                mode=mode,
                params_sha=digest(request["params"]),
            )

    def score(self, rid, split, output, final, stop):
        return evaluate(output, self._read(rid, split, "test" if final else "valid", stop))

    def validate_trial_set(self, rid, key, grid, split, stop):
        need(list(grid.items()) == list(self.grids[key[2]].items()), "OB_CHANGED_CONFIG")
        trials = []
        for config, params in grid.items():
            start = time.monotonic()
            output = self.predict(rid, key, config, split, None, stop)
            metrics = self.score(rid, split, output, False, stop)
            trials.append(
                dict(
                    config=config,
                    params_sha=digest(params),
                    value=metrics["dr"],
                    prediction=output,
                    seconds=time.monotonic() - start,
                    status="OK",
                    metrics=metrics,
                )
            )
        return dict(
            key=key,
            code=self.signature,
            phase="validation",
            configs=list(grid),
            trials=trials,
            metric="DR",
            direction="max",
            split=digest(split),
            queries=split["files"]["valid"],
            pool=split["files"]["x"],
        )

    def analyze(self, values, stop):
        _check(stop)
        need(
            len(values) == 4
            and {v["key"][2] for v in values} == set(FIELDS)
            and all(v["key"][:2] == self.key for v in values)
            and len({(v["run"], v["split"], v["freeze"]) for v in values}) == 1,
            "OB_OUTPUTS",
        )
        return dict(
            key=self.key,
            estimand="fixed-policy click probability at slot 1 under the random men campaign",
            assumption="independent logged rounds, no interference from other slots; conditional normal interval, no trajectory claim",
            results={v["key"][2]: v["metrics"] for v in values},
            outcomes_sha=digest(values),
        )
