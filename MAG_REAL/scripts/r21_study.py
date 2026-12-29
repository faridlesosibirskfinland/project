"""R21 reuses the past, eligible requests and selected ItemKNN of R01."""

import csv
from itertools import batched, combinations
import io
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import zipfile

from boot import need, read
from ctr_full_block import _check, _file_sha, _atomic_json, _json
from ctr_study import worker
from rerank_worker import jaccard
from r01_sql_metrics import evaluate
from study_metrics import paired
from thesis import digest


def metadata(path, profile):
    with zipfile.ZipFile(path) as archive:
        if profile == "ML1":
            rows = (line.decode("latin1").rstrip().split("::") for line in archive.open("ml-1m/movies.dat"))
        else:
            rows = csv.reader(io.TextIOWrapper(archive.open("ml-20m/movies.csv"), encoding="utf-8-sig"))
            need(next(rows) == ["movieId", "title", "genres"], "R21_HEADER")
        fields = {}
        for item, _, values in rows:
            need(item not in fields, "R21_DUPLICATE_MOVIE")
            fields[item] = sorted(set(values.split("|")) - {"", "(no genres listed)"})
        return fields


def coverage(rank, genres, tail):
    d = [1 - v for a, b in combinations(rank, 2) if (v := jaccard(genres[a], genres[b])) is not None]
    return math.fsum(d), len(d), len(set(rank) & tail)


class RerankStudy:
    def __init__(self, root, state, spec, signature):
        self.profile = spec["profile"]
        self.key = ["R21", self.profile]
        self.grids = spec["grids"]
        self.pin = spec["archive_sha256"]
        self.signature = signature
        self.base = Path(root).resolve()
        self.root = Path(state).resolve() / "full_study" / "R21" / self.profile
        self.archive = self.base / "data/mag_verified_cache" / (self.profile + ".zip")
        need(
            self.profile in {"ML1", "ML20"} and set(self.grids) == {"OriginalOrder", "MMR", "LongTail-xQuAD"},
            "R21_GRID",
        )
        for method, grid in self.grids.items():
            if method == "OriginalOrder":
                need(list(grid.values()) == [{}], "R21_ORIGINAL")
            else:
                need(
                    len(grid) == 2
                    and len({digest(p) for p in grid.values()}) == 2
                    and all(
                        set(p) == {"weight"} and type(p["weight"]) in (int, float) and 0 <= p["weight"] <= 1
                        for p in grid.values()
                    ),
                    "R21_WEIGHT",
                )
        self.reference = None

    def prepare(self, rid, stop):
        ref = self.reference
        need(
            ref.profile == self.profile and ref.task == "R01" and ref.signature == self.signature,
            "R21_REFERENCE",
        )
        need(
            not self.archive.is_symlink()
            and self.archive.resolve().is_relative_to(self.base)
            and _file_sha(self.archive, stop) == self.pin,
            "R21_ARCHIVE",
        )
        self.root.mkdir(parents=True, exist_ok=True)
        need(self.root.resolve() == self.root, "R21_PATH")
        return dict(
            run=rid,
            key=self.key,
            reference=ref.prepare(rid, stop),
            genres=digest(metadata(self.archive, self.profile)),
            archive=self.pin,
            code=self.signature,
        )

    def predict(self, rid, key, config, split, frozen, stop):
        need(
            split["key"] == key[:2] == self.key and split["run"] == rid and split["archive"] == self.pin,
            "R21_BINDING",
        )
        ref = self.reference
        ref._guard()
        delegate = ref._materialize(stop)
        store, _ = delegate._session(rid)
        need(store.get("split") == split["reference"], "R21_HISTORY")
        trials = store.get("validation:ItemKNN")
        need(trials and all(t["status"] == "OK" for t in trials["trials"]), "R21_KNN_SELECTION")
        selected = max(trials["trials"], key=lambda t: t["value"])["config"]
        k = ref.grids["ItemKNN"][selected]["k"]
        if frozen:
            knn = next(c for c in frozen["choices"] if c["key"] == ["R01", self.profile, "ItemKNN"])
            need(knn["config"] == selected and knn["validation"] == digest(trials), "R21_KNN_FREEZE")
        features = metadata(self.archive, self.profile)
        need(digest(features) == split["genres"], "R21_GENRES_CHANGED")
        past, cut = (
            (delegate.past, delegate.cut) if frozen else (delegate.validation.train, delegate.validation.cut)
        )
        budget = delegate.resources["max_bytes"]
        users, items, x, history = past.catalog(cut, stop, budget)
        genres = [features.get(str(i), []) for i in items]
        binding = digest([split, key, config, self.grids[key[2]][config], digest(frozen), digest(trials), k])
        path = self.root / (binding + ".jsonl")
        receipt = self.root / (binding + ".json")
        need(not path.is_symlink() and not receipt.is_symlink(), "R21_FILE")
        if not receipt.exists():
            request = dict(
                deny=[str(self.archive), str(ref._source_root / ref._spec["truth"]["path"])],
                method=key[2],
                params=self.grids[key[2]][config],
                bytes=budget,
            )
            common = hashlib.sha256()
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                temp = Path(tmp) / "scores"
                with (
                    worker(request, Path(__file__).with_name("rerank_worker.py")) as (call, _, mode),
                    temp.open("xb") as f,
                ):
                    for part in batched(range(len(users)), 128):
                        _check(stop)
                        batch = [x.indices[x.indptr[i] : x.indptr[i + 1]].tolist() for i in part]
                        need(call(dict(action="batch", train=batch)) == part[-1] + 1, "R21_FIT")
                    tail = call(dict(action="fit", k=k, items=len(items), genres=genres))
                    for part in batched(range(len(users)), 64):
                        _check(stop)
                        queries = [
                            [i, history.indices[history.indptr[i] : history.indptr[i + 1]].tolist()]
                            for i in part
                        ]
                        result = call(dict(action="predict", queries=queries))
                        for (i, seen), (pool, rank, extra, total) in zip(queries, result, strict=True):
                            need(
                                len(pool) == len(set(pool)) == min(100, len(items) - len(seen))
                                and len(rank) == len(set(rank)) == min(10, len(pool))
                                and set(rank) <= set(pool)
                                and not set(pool) & set(seen)
                                and all(0 <= j < len(items) for j in pool),
                                "R21_POOL",
                            )
                            common.update(_json([i, pool]) + b"\n")
                            f.write(_json([i, pool, rank, extra, total]) + b"\n")
                os.replace(temp, path)
            saved = dict(
                sha=_file_sha(path, stop),
                binding=binding,
                mode=mode,
                top100=common.hexdigest(),
                selected=selected,
                tail=tail,
                k=k,
            )
            _atomic_json(receipt, saved)
        saved = read(receipt)
        need(saved["binding"] == binding and _file_sha(path, stop) == saved["sha"], "R21_PREDICTIONS")
        return path, saved, users, items, genres, past

    def score(self, outputs, final, stop):
        path, saved, users, items, features, past = outputs
        need(_file_sha(path, stop) == saved["sha"], "R21_SCORE_SHA")
        ref = self.reference
        target = ref._event_rows("truth", stop) if final else ref._delegate.validation.validation
        budget = ref._settings["resources"]["max_bytes"]

        def predictions(column):
            with path.open("rb") as f:
                for i, line in enumerate(f):
                    row = json.loads(line)
                    need(row[0] == i, "R21_ORDER")
                    yield users[i], [items[j] for j in row[column]]

        units = []
        metrics = evaluate(predictions(2), past, target, 10, stop, collect=units, max_bytes=budget)
        ceiling = evaluate(predictions(1), past, target, 100, stop, max_bytes=budget)
        eligible = {u: score for u, score, _ in units}
        genre = [set(g) for g in features]
        tail = set(saved["tail"])
        pairs = slots = tail_count = latency = additional = 0
        distance = 0.0
        unique = set()
        with path.open("rb") as f:
            for i, _, rank, extra, total in map(json.loads, f):
                _check(stop)
                if users[i] in eligible:
                    d, n, c = coverage(rank, genre, tail)
                    pairs += n
                    distance += d
                    tail_count += c
                    slots += len(rank)
                    unique.update(set(rank) & tail)
                    latency += total
                    additional += extra
        need(slots and metrics["eligible"] == ceiling["eligible"], "R21_ELIGIBLE")
        return dict(
            metrics,
            recall_ceiling=ceiling["recall"],
            known_pairs=pairs,
            diversity=distance / pairs if pairs else None,
            tail_share=tail_count / slots,
            tail_coverage=len(unique) / len(tail) if tail else None,
            slots=slots,
            mean_pipeline_ns=latency / len(units),
            mean_rerank_ns=additional / len(units),
            timing_scope="observed inference calls only, excludes preparation and IPC",
            units={digest([self.key, u]): v for u, v in eligible.items()},
        )

    def validate_trial_set(self, rid, key, grid, split, stop):
        need(list(grid.items()) == list(self.grids[key[2]].items()), "R21_GRID")
        trials = []
        pools = set()
        for config, params in grid.items():
            start = time.monotonic()
            outputs = self.predict(rid, key, config, split, None, stop)
            metrics = self.score(outputs, False, stop)
            metrics.pop("units")
            pools.add(outputs[1]["top100"])
            trials.append(
                dict(
                    config=config,
                    params_sha=digest(params),
                    seconds=time.monotonic() - start,
                    status="OK",
                    metrics=metrics,
                    value=metrics["ndcg"],
                )
            )
        need(len(pools) == 1, "R21_COMMON")
        return dict(
            key=key,
            code=self.signature,
            phase="validation",
            configs=list(grid),
            trials=trials,
            metric="nDCG@10",
            direction="max",
            split=digest(split),
            queries=split["reference"]["queries"],
            pool=pools.pop(),
        )

    def analyze(self, values, stop):
        need(
            len(values) == 3
            and {v["key"][2] for v in values} == set(self.grids)
            and all(v["key"][:2] == self.key for v in values)
            and len({(v["freeze"], v["run"], v["split"], v["prediction"]["top100"]) for v in values}) == 1,
            "R21_INCOMPARABLE",
        )
        results = {v["key"][2]: v["metrics"] for v in values}
        effects = {
            m: paired(r["units"], results["OriginalOrder"]["units"], 17, 100000, 0.05, stop=stop)
            for m, r in results.items()
            if m != "OriginalOrder"
        }
        return dict(
            key=self.key,
            exploratory=True,
            paired=effects,
            outcomes_sha=digest(values),
            summary={m: {k: v for k, v in row.items() if k != "units"} for m, row in results.items()},
        )
