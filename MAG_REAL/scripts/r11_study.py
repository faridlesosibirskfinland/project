"""R11 basket completion. Trusted split and scoring, pipe-only fitting."""

from collections import defaultdict
from contextlib import closing, ExitStack
import csv
from datetime import datetime
import io
from itertools import batched, groupby
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import zipfile

from boot import need, read
from ctr_full_block import _file_sha, _check, _json, _atomic_json
from ctr_study import worker
from r01_sources import retail
from study_masks import basket
from thesis import digest

GRIDS = {
    "MostPopular": {"fixed": {}},
    "CoVisit": {"fixed": {}},
    "Apriori-Lift": {"fixed": {}},
    "ItemKNN": {"primary": {"k": 50}, "second": {"k": 100}},
}
SCRIPT = Path(__file__).with_name("basket_worker.py")


def local(path, profile):
    with zipfile.ZipFile(path) as archive:
        if profile == "OR":
            for t, u, item, order in retail(archive, invoices=True):
                yield t, u, order, item
        else:
            need(profile == "TF", "BASKET_SOURCE")
            with archive.open("ta_feng_all_months_merged.csv") as f:
                rows = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                header = next(rows)
                need(header[1] == "CUSTOMER_ID" and header[5] == "PRODUCT_ID", "TF_HEADER")
                for row in rows:
                    if float(row[6]) > 0:
                        day = datetime.strptime(row[0], "%m/%d/%Y").date().toordinal()
                        yield day, row[1], str(day), row[5]


def orders(db, profile, records, stop):
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-32768")
    db.execute(
        "CREATE TABLE orders(id INTEGER PRIMARY KEY, client TEXT, name TEXT, t INTEGER, role TEXT, fold INTEGER, UNIQUE(client,name))"
    )
    db.execute("CREATE TABLE items(oid INTEGER, item TEXT, PRIMARY KEY(oid,item)) WITHOUT ROWID")
    counts = defaultdict(int)
    if profile == "IC":
        for name, row in records:
            _check(stop)
            counts[name] += 1
            if name == "orders.csv":
                role = row["eval_set"]
                need(role in ("train", "prior", "test"), "IC_ROLE")
                db.execute(
                    "INSERT INTO orders VALUES(?,?,?,?,?,NULL)",
                    (int(row["order_id"]), row["user_id"], row["order_id"], int(row["order_number"]), role),
                )
            elif name in ("order_products__prior.csv", "order_products__train.csv"):
                oid = int(row["order_id"])
                role = "prior" if "prior" in name else "train"
                db.execute("INSERT INTO items VALUES(?,?)", (oid, row["product_id"]))
                if db.execute("SELECT role FROM orders WHERE id=?", (oid,)).fetchone() != (role,):
                    raise RuntimeError("IC_ORDER_ROLE")
        need(
            not db.execute(
                "SELECT client FROM orders GROUP BY client HAVING min(t)!=1 OR max(t)!=count(*) OR count(distinct t)!=count(*) OR sum(role!='prior')!=1 OR max(CASE WHEN role!='prior' THEN t END)!=max(t) LIMIT 1"
            ).fetchone(),
            "IC_SEQUENCE",
        )
        need(
            not db.execute(
                "SELECT id FROM orders WHERE role!='test' AND NOT EXISTS(SELECT 1 FROM items WHERE oid=id) LIMIT 1"
            ).fetchone(),
            "IC_EMPTY_ORDER",
        )
        # No cross-customer absolute clock. Use labelled final train orders,
        # with the immediately preceding labelled order held for selection.
        db.execute("""WITH ranked AS (SELECT id, row_number() OVER(PARTITION BY client ORDER BY t DESC) AS seq
            FROM orders WHERE role!='test') UPDATE orders SET fold=(
            SELECT CASE WHEN role='train' THEN 2 WHEN seq=2 THEN 1 ELSE 0 END FROM ranked WHERE ranked.id=orders.id)
            WHERE role!='test'""")
        db.execute("UPDATE orders SET fold=0 WHERE client IN (SELECT client FROM orders WHERE role='test')")
        # Unlabelled competition orders have no entries in items.
        db.execute("UPDATE orders SET fold=NULL WHERE role='test'")
        cuts = None
    else:
        for t, u, name, item in records:
            _check(stop)
            need(u and name and item, "BASKET_EMPTY_ID")
            db.execute("INSERT OR IGNORE INTO orders(client,name,t) VALUES(?,?,?)", (u, name, t))
            oid, stamp = db.execute("SELECT id,t FROM orders WHERE client=? AND name=?", (u, name)).fetchone()
            need(stamp == t, "BASKET_TIME_CHANGED")
            db.execute("INSERT OR IGNORE INTO items VALUES(?,?)", (oid, item))
            counts["lines"] += 1
        n = db.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        need(n >= 10, "BASKET_COUNT")
        cuts = [
            db.execute("SELECT t FROM orders ORDER BY t LIMIT 1 OFFSET ?", (n * q // 10,)).fetchone()[0]
            for q in (8, 9)
        ]
        db.execute("UPDATE orders SET fold=CASE WHEN t<? THEN 0 WHEN t<? THEN 1 ELSE 2 END", cuts)
    need(db.execute("SELECT count(distinct fold) FROM orders").fetchone() == (3,), "BASKET_FOLDS")
    return dict(
        counts=dict(counts),
        cuts=cuts,
        folds=dict((str(f), n) for f, n in db.execute("SELECT fold,count(*) FROM orders GROUP BY fold")),
    )


def partition(db, fold, folder, profile, stop):
    # Only IDs observed in complete training orders are available.
    folder.mkdir()
    catalog = [
        r[0]
        for r in db.execute(
            "SELECT DISTINCT item FROM items JOIN orders ON oid=id WHERE fold<? ORDER BY item", (fold,)
        )
    ]
    need(catalog and len(catalog) < 2**31, "BASKET_CATALOG")
    ids = {v: i for i, v in enumerate(catalog)}
    n = links = queries = excluded = outside = 0
    with ExitStack() as stack:
        train, visible, labels = [
            stack.enter_context((folder / f).open("xb")) for f in ("train", "visible", "labels")
        ]
        cursor = db.execute(
            "SELECT id,client,name,fold,item FROM orders JOIN items ON oid=id WHERE fold<=? ORDER BY id,item",
            (fold,),
        )
        for _, group in groupby(cursor, lambda r: r[0]):
            _check(stop)
            rows = list(group)
            _, client, name, part, _ = rows[0]
            items = [ids[r[4]] for r in rows if r[4] in ids]
            if part < fold:
                train.write(_json(items) + b"\n")
                n += 1
                links += len(items)
            else:
                outside += len(rows) - len(items)
                if len(items) < 2:
                    excluded += 1
                    continue
                q = digest([profile, client, name])
                show, hidden = basket(items, q)
                visible.write(_json([q, show]) + b"\n")
                labels.write(_json([q, digest([profile, client]), hidden]) + b"\n")
                queries += 1
    need(n and queries, "BASKET_NO_QUERIES")
    return dict(
        catalog=digest(catalog),
        items=len(ids),
        orders=n,
        links=links,
        queries=queries,
        excluded=excluded,
        outside=outside,
        files={k: _file_sha(folder / k, stop) for k in ("train", "visible", "labels")},
    )


class BasketStudy:
    def __init__(self, root, state, spec, signature):
        self.profile = spec["profile"]
        self.key = ["R11", self.profile]
        self.grids = spec["grids"]
        self.signature = signature
        need(
            self.profile in {"OR", "IC", "TF"}
            and self.grids == GRIDS
            and all(list(v) == list(GRIDS[m]) for m, v in self.grids.items()),
            "R11_DESIGN",
        )
        self.base = Path(root).resolve()
        self.root = Path(state).resolve() / "full_study" / "R11" / self.profile
        self.pin = spec["archive_sha256"]
        self.memory = spec["max_bytes"]
        need(type(self.memory) == int and 0 < self.memory <= 8 * 2**30, "R11_MEMORY")
        self.binding = digest([signature, spec])

    def prepare(self, rid, stop):
        path = self.base / "data/mag_verified_cache" / (self.profile + ".zip")
        need(
            not path.is_symlink()
            and path.resolve().is_relative_to(self.base)
            and _file_sha(path, stop) == self.pin,
            "R11_INPUT",
        )
        value = self._prepare(rid, local(path, self.profile), stop)
        need(_file_sha(path, stop) == self.pin, "R11_CHANGED")
        return value

    def prepare_full(self, rid, records, stop):
        need(self.profile == "IC", "R11_ARCHIVE")
        return self._prepare(rid, records, stop)

    def _prepare(self, rid, records, stop):
        self.root.mkdir(exist_ok=True, parents=True)
        need(self.root.resolve() == self.root, "R11_DIRECTORY")
        folder = self.root / digest([self.binding, rid])
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            stage = Path(tmp) / "parts"
            stage.mkdir()
            with closing(sqlite3.connect(Path(tmp) / "orders.db")) as db:
                metadata = orders(db, self.profile, records, stop)
                if self.profile == "IC":
                    expected = read(Path(__file__).with_name("full_sources.json"))["IC"]["counts"]
                    for name, metric in (
                        ("orders.csv", "orders"),
                        ("order_products__prior.csv", "prior_lines"),
                        ("order_products__train.csv", "train_lines"),
                    ):
                        need(metadata["counts"][name] == expected[metric], "IC_INCOMPLETE")
                parts = {str(f): partition(db, f, stage / str(f), self.profile, stop) for f in (1, 2)}
            result = dict(
                run=rid, key=self.key, binding=self.binding, archive=self.pin, parts=parts, metadata=metadata
            )
            if folder.exists():
                need(
                    folder.resolve() == folder and read(folder / "manifest.json") == result,
                    "R11_CHANGED_SPLIT",
                )
            else:
                _atomic_json(stage / "manifest.json", result)
                stage.rename(folder)
        return result

    def predict(self, rid, key, config, split, freeze, stop):
        job = self.root / digest([self.binding, rid])
        need(
            job.resolve() == job
            and key[:2] == self.key
            and split["run"] == rid
            and split["binding"] == self.binding
            and split["archive"] == self.pin
            and all(split[k] == v for k, v in read(job / "manifest.json").items()),
            "R11_SPLIT",
        )
        f = "2" if freeze else "1"
        folder = job / f
        part = split["parts"][f]
        need(folder.resolve() == folder, "R11_DIRECTORY")
        for file in ("train", "visible"):
            need(
                not (folder / file).is_symlink() and _file_sha(folder / file, stop) == part["files"][file],
                "R11_FEATURES",
            )
        method = key[2]
        params = self.grids[method][config]
        request = dict(
            items=part["items"],
            method=method,
            params=params,
            bytes=self.memory,
            deny=[str(job / "2" / "labels"), str(folder / "labels"), str(job / "manifest.json")],
        )
        binding = digest([self.binding, rid, key, config, params, split, freeze])
        path = job / (binding + ".jsonl")
        receipt = job / (binding + ".json")
        need(not path.is_symlink() and not receipt.is_symlink(), "R11_PATH")
        if receipt.exists():
            saved = read(receipt)
            need(saved["binding"] == binding and _file_sha(path, stop) == saved["sha"], "R11_CACHE")
            return path, saved
        with tempfile.TemporaryDirectory(dir=job) as tmp:
            temp = Path(tmp) / "predictions"
            with worker(request, SCRIPT) as (call, _, mode), temp.open("xb") as out:
                n = 0
                with (folder / "train").open("rb") as stream:
                    for batch in batched(map(json.loads, stream), 1024):
                        _check(stop)
                        n += len(batch)
                        need(call(dict(action="batch", train=batch)) == n, "R11_TRAIN")
                need(n == part["orders"] and call(dict(action="fit")) == part["links"], "R11_LINKS")
                with (folder / "visible").open("rb") as stream:
                    for batch in batched(map(json.loads, stream), 128):
                        _check(stop)
                        predictions = call(dict(action="predict", queries=[r[1] for r in batch]))
                        for (q, visible), rank in zip(batch, predictions, strict=True):
                            need(
                                len(rank) == len(set(rank)) == min(10, part["items"] - len(visible))
                                and all(
                                    type(i) == int and 0 <= i < part["items"] and i not in visible
                                    for i in rank
                                ),
                                "R11_OUTPUT",
                            )
                            out.write(_json([q, rank]) + b"\n")
            os.replace(temp, path)
        saved = dict(binding=binding, sha=_file_sha(path, stop), mode=mode, seed=17, fold=f)
        _atomic_json(receipt, saved)
        return path, saved

    def score(self, path, saved, split, stop):
        part = split["parts"][saved["fold"]]
        labels = path.parent / saved["fold"] / "labels"
        need(
            _file_sha(path, stop) == saved["sha"]
            and not labels.is_symlink()
            and _file_sha(labels, stop) == part["files"]["labels"],
            "R11_SCORES",
        )
        units = defaultdict(list)
        count = 0
        with labels.open("rb") as target, path.open("rb") as output:
            for a, b in zip(target, output, strict=True):
                _check(stop)
                q, user, items = json.loads(a)
                predicted, rank = json.loads(b)
                need(q == predicted and items, "R11_TARGET")
                hits = [1 / math.log2(i + 2) for i, x in enumerate(rank) if x in items]
                ideal = sum(1 / math.log2(i + 2) for i in range(min(len(items), 10)))
                units[user].append((len(hits) / len(items), math.fsum(hits) / ideal))
                count += 1
        need(count == part["queries"] and units, "R11_COUNT")
        means = {u: [math.fsum(x[j] for x in rows) / len(rows) for j in (0, 1)] for u, rows in units.items()}
        return dict(
            queries=count,
            customers=len(means),
            recall=math.fsum(x[0] for x in means.values()) / len(means),
            ndcg=math.fsum(x[1] for x in means.values()) / len(means),
            units=means,
        )

    def validate_trial_set(self, rid, key, grid, split, stop):
        need(list(grid.items()) == list(self.grids[key[2]].items()), "R11_GRID")
        trials = []
        for config, params in grid.items():
            start = time.monotonic()
            path, saved = self.predict(rid, key, config, split, None, stop)
            metrics = self.score(path, saved, split, stop)
            metrics.pop("units")
            trials.append(
                dict(
                    config=config,
                    params_sha=digest(params),
                    value=metrics["recall"],
                    metrics=metrics,
                    prediction=saved,
                    status="OK",
                    seconds=time.monotonic() - start,
                )
            )
        part = split["parts"]["1"]
        return dict(
            key=key,
            code=self.signature,
            phase="validation",
            configs=list(grid),
            trials=trials,
            metric="Recall@10",
            direction="max",
            split=digest(split),
            queries=part["files"]["visible"],
            pool=part["catalog"],
        )

    def analyze(self, values, stop):
        from study_metrics import paired

        need(
            len(values) == 4
            and {v["key"][2] for v in values} == set(self.grids)
            and all(v["key"][:2] == self.key for v in values)
            and len({(v["freeze"], v["run"], v["split"]) for v in values}) == 1,
            "R11_RESULTS",
        )
        data = {v["key"][2]: v["metrics"] for v in values}
        effects = {}
        for m, row in data.items():
            if m != "MostPopular":
                effects[m] = paired(
                    {u: x[0] for u, x in row["units"].items()},
                    {u: x[0] for u, x in data["MostPopular"]["units"].items()},
                    17,
                    100000,
                    0.05,
                    stop=stop,
                )
        return dict(
            key=self.key,
            exploratory=True,
            unit="customer",
            vs_popular=effects,
            outcomes_sha=digest(values),
            summary={m: {k: v for k, v in row.items() if k != "units"} for m, row in data.items()},
        )
