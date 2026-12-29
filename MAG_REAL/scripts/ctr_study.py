"""X05 coordinator. Trusted ingestion, pipe-only fitting, separately bound scoring."""

from contextlib import closing, contextmanager
import hashlib
from itertools import batched
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import shutil
from windows_isolation import isolated
import sys
import tempfile
import time
import uuid

from boot import need, read
from ctr_full_block import (
    CTRFullBlock,
    SourceSpec,
    FeatureSpec,
    SplitSpec,
    _check,
    _file_sha,
    _atomic_json,
    _json,
)
from thesis import digest

PARAMETERS = {
    m: {"lr", "epochs", "batch", "rank", "clip_norm"}
    for m in ("LR", "FM", "FFM", "Wide&Deep", "DeepFM", "DCN-V2", "AutoInt")
}
PARAMETERS.update(PriorCTR=set(), LightGBM={"lr", "rounds", "leaves", "min_leaf"})
WORKER = Path(__file__).with_name("ctr_worker.py").resolve()


def validate(method, params):
    need(type(params) is dict and method in PARAMETERS and set(params) == PARAMETERS[method], "CTR_PARAMS")
    for field, value in params.items():
        need(
            (
                type(value) in (float, int) and math.isfinite(value)
                if field in ("lr", "clip_norm")
                else type(value) is int
            )
            and value > 0,
            "CTR_PARAM_RANGE",
        )
    if method == "AutoInt":
        need(params["rank"] % 2 == 0, "CTR_ATTENTION_HEADS")
    if method == "LightGBM":
        need(params["leaves"] >= 2, "CTR_LEAVES")


@contextmanager
def worker(request, script=WORKER):
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    with (
        tempfile.TemporaryDirectory() as work,
        isolated(script, work, environment, request) as process,
    ):

        def call(data, payload=b""):
            process.stdin.write(_json(data) + b"\n")
            if payload:
                process.stdin.write(payload)
            process.stdin.flush()
            line = process.stdout.readline()
            need(line, "CTR_WORKER_EXIT")
            return json.loads(line)

        try:
            mode = call(request)["mode"]
            need(
                mode.startswith("landlock-")
                if sys.platform == "linux"
                else mode == "appcontainer-no-capabilities",
                "CTR_WORKER_MODE",
            )
            yield call, process.stdout, mode
            process.stdin.close()
            need(process.wait() == 0, "CTR_WORKER_FAILED")
        finally:
            if process.poll() is None:
                process.kill()


def rows(folder, items, *, labels):
    """Test feature iteration never opens a label stream."""
    for item in items:
        count = 0
        with (folder / item["features"]).open("rb") as f:
            if labels:
                with (folder / item["labels"]).open("rb") as y:
                    for raw, target in zip(f, y, strict=True):
                        x, z = json.loads(raw), json.loads(target)
                        need(x["index"] == z["index"] and z["label"] in (0, 1), "CTR_JOIN")
                        count += 1
                        yield x, z["label"]
            else:
                for raw in f:
                    count += 1
                    yield json.loads(raw), None
        need(count == item["rows"], "CTR_ROW_COUNT")


def score(folder, items, prediction, sha, stop):
    """Exact tied ranks using external SQLite sorting. One file per evaluation."""
    need(_file_sha(prediction, stop) == sha, "CTR_PREDICTIONS_CHANGED")

    def targets():
        for item in items:
            path = folder / item["labels"]
            h = hashlib.sha256()
            count = 0
            with path.open("rb") as stream:
                for line in stream:
                    h.update(line)
                    count += 1
                    yield json.loads(line)
            need(h.hexdigest() == item["label_sha256"] and count == item["rows"], "CTR_LABELS_CHANGED")

    with (
        tempfile.TemporaryDirectory(dir=folder.parent) as tmp,
        closing(sqlite3.connect(Path(tmp) / "scores.db")) as db,
        prediction.open("rb") as stream,
    ):
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE scores(p REAL,y INTEGER)")
        h = hashlib.sha256()
        n = positive = 0
        loss = 0.0
        for truth, line in zip(targets(), stream, strict=True):
            if n % 4096 == 0:
                _check(stop)
            h.update(line)
            index, prob = json.loads(line)
            y = truth["label"]
            need(
                index == truth["index"]
                and type(y) is int
                and y in (0, 1)
                and type(prob) in (float, int)
                and 0 <= prob <= 1,
                "CTR_PREDICTION_ROW",
            )
            db.execute("INSERT INTO scores VALUES(?,?)", (prob, y))
            n += 1
            positive += y
            loss -= math.log(max(1.0e-15, prob if y else 1 - prob))
        need(n and h.hexdigest() == sha, "CTR_SCORE_BINDING")
        negative = wins2 = 0
        for pos, neg in db.execute("SELECT SUM(y),COUNT(*)-SUM(y) FROM scores GROUP BY p ORDER BY p"):
            _check(stop)
            wins2 += pos * (2 * negative + neg)
            negative += neg
    return dict(
        rows=n,
        positives=positive,
        logloss=loss / n,
        roc_auc=wins2 / (2 * positive * negative) if positive and negative else None,
    )


class CTRStudy:
    def __init__(self, state, spec, signature):
        self.profile = spec["source"]["profile"]
        self.key = ["X05", self.profile]
        self.signature = signature
        split, features = dict(spec["split"]), dict(spec["features"])
        split["group_columns"] = tuple(split["group_columns"])
        for name in ("categorical_columns", "numeric_columns", "ignored_columns"):
            features[name] = tuple(features[name])
        self.root = Path(state) / "full_study" / "X05" / self.profile
        if self.profile == "AV":
            need(
                split["axis"] == "column" and split["column"] == 1 and 1 in features["ignored_columns"],
                "AV_HOUR_SPLIT_ONLY",
            )
        self.input = CTRFullBlock(
            self.root,
            SourceSpec(**spec["source"]),
            SplitSpec(**split),
            FeatureSpec(**features),
            shard_rows=spec["shard_rows"],
        )
        self.seeds = spec["final_seeds"]
        self.validation_seed = spec["validation_seed"]
        self.memory = spec["max_model_bytes"]
        need(
            type(self.memory) is int
            and self.memory > 0
            and type(self.seeds) is list
            and self.seeds
            and len(set(self.seeds)) == len(self.seeds)
            and all(type(s) is int and 0 <= s < 2**31 for s in [*self.seeds, self.validation_seed]),
            "CTR_RESOURCES",
        )
        self.grids = spec["grids"]
        need(set(self.grids) == set(PARAMETERS), "CTR_SCOPE")
        for method, grid in self.grids.items():
            need(isinstance(grid, dict) and grid, "CTR_GRID")
            for params in grid.values():
                validate(method, params)
        self.binding = digest(spec)
        self.spec = spec

    def prepare_full(self, rid, records, stop):
        receipt = self.input.prepare_full(rid, records, stop)
        receipt.pop("directory")
        return dict(receipt, binding=self.binding, run=rid, key=self.key)

    def inputs(self, rid, split, stop):
        need(
            re.fullmatch("[a-zA-Z0-9_-]+", rid)
            and split["run"] == rid
            and split["key"] == self.key
            and split["binding"] == self.binding == digest(self.spec),
            "CTR_SPLIT",
        )
        folder = self.root / rid / "artifacts"
        manifest = self.input._verify_artifacts(folder, stop)
        need(
            digest(manifest) == split["manifest_sha256"]
            and manifest["spec_sha256"] == self.input.spec_sha
            and split["source_sha256"] == self.input.source.archive_sha256,
            "CTR_INPUT_CHANGED",
        )
        return folder, manifest["outputs"]

    def predict(self, rid, key, config, seed, split, freeze, stop):
        need(
            len(key) == 3
            and list(key[:2]) == self.key
            and key[2] in self.grids
            and config in self.grids[key[2]]
            and type(seed) is int
            and (seed in self.seeds if freeze else seed == self.validation_seed),
            "CTR_REGISTERED_OPERATION",
        )
        method = key[2]
        params = self.grids[method][config]
        folder, parts = self.inputs(rid, split, stop)
        target = "test" if freeze else "validation"
        train = parts["train"] + (parts["validation"] if freeze else [])
        binding = digest([rid, key, self.signature, self.binding, config, params, seed, split, freeze])
        job = folder.parent / binding
        job.mkdir(exist_ok=True)
        need(not job.is_symlink() and job.resolve().parent == folder.parent.resolve(), "CTR_JOB")
        receipt, output = job / "receipt.json", job / "prediction.jsonl"
        need(not any(p.is_symlink() for p in (receipt, output, job / "state.json")), "CTR_CACHE_PATH")
        if receipt.exists():
            saved = read(receipt)
            need(saved["binding"] == binding and saved["sha"] == _file_sha(output, stop), "CTR_CACHE")
            return output, saved
        features = self.input.features
        with closing(sqlite3.connect((folder / "vocabulary.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            sizes = [
                db.execute("SELECT COALESCE(MAX(id),0)+1 FROM vocabulary WHERE field=?", (c,)).fetchone()[0]
                for c in features.categorical_columns
            ]
        numbers = len(features.numeric_columns) * (1 + features.missing_indicators)
        count = sum(x["rows"] for x in train) * params.get("epochs", 1)
        fields = numbers + len(sizes)
        if method == "LightGBM":
            need(count * 4 + min(200000, count) * fields * 8 <= self.memory, "CTR_LIGHTGBM_MATRIX_MEMORY")
        elif method != "PriorCTR":
            k = 0 if method == "LR" else params["rank"] * (fields if method == "FFM" else 1)
            need(
                32 * (sum(sizes) + numbers) * (1 + k) + 32 * params["batch"] * fields * (k + 1)
                <= self.memory,
                "CTR_EMBEDDING_MEMORY",
            )
        # Space for old and new exact checkpoints plus a complete prediction file.
        checkpoint_bytes = 0 if "epochs" not in params else 4 * (sum(sizes) + numbers) * (k + 1)
        need(
            shutil.disk_usage(job).free
            > 2 * checkpoint_bytes + 64 * sum(item["rows"] for item in parts[target]),
            "CTR_OUTPUT_DISK",
        )
        deny = [
            str(folder / parts["test"][0]["labels"]),
            str(folder / "manifest.json"),
            str(folder / "vocabulary.sqlite"),
            str(folder / parts[target][-1]["labels"]),
        ]
        request = dict(
            method=method, sizes=sizes, numbers=numbers, params=params, count=count, seed=seed, deny=deny
        )

        def x(row):
            return row["categorical"] + row["numeric"] + row.get("missing", [])

        checkpoint = job / "state.json"
        for path in job.glob("*.tmp"):
            if re.fullmatch(r"[0-9a-f]{32}\.tmp", path.name) and not path.is_symlink():
                path.unlink()
        temporary = job / (uuid.uuid4().hex + ".tmp")
        batch = params.get("batch", 4096)
        with worker(request) as (call, stream, mode):
            seen = start = 0
            if checkpoint.exists():
                saved = read(checkpoint)
                path = job / saved["file"]
                need(
                    re.fullmatch(r"[0-9a-f]{32}\.npz", saved["file"])
                    and saved["binding"] == binding
                    and path.parent == job
                    and not path.is_symlink()
                    and _file_sha(path, stop) == saved["sha"],
                    "CTR_CHECKPOINT",
                )
                start, seen = saved["shards"], saved["seen"]
                need(
                    0 < start <= len(train) * params["epochs"]
                    and seen == sum(train[i % len(train)]["rows"] for i in range(start)),
                    "CTR_POSITION",
                )
                need(
                    call(dict(action="restore", length=path.stat().st_size, seen=seen), path.read_bytes())[
                        "seen"
                    ]
                    == seen,
                    "CTR_RESUME",
                )
            for i in range(start, len(train) * params.get("epochs", 1)):
                item = train[i % len(train)]
                for group in batched(rows(folder, [item], labels=True), batch):
                    _check(stop)
                    seen += len(group)
                    result = call(dict(action="train", x=[x(r) for r, _ in group], y=[y for _, y in group]))
                    need(result["seen"] == seen, "CTR_PROGRESS")
                if "epochs" in params and (i + 1 == len(train) * params["epochs"] or (i + 1) % 16 == 0):
                    length = call(dict(action="save"))["length"]
                    need(0 < length <= self.memory and shutil.disk_usage(job).free > length, "CTR_SAVE_LIMIT")
                    path = job / (uuid.uuid4().hex + ".npz")
                    with path.open("xb") as f:
                        while length:
                            buf = stream.read(min(length, 1024**2))
                            need(buf, "CTR_TRUNCATED")
                            length -= len(buf)
                            f.write(buf)
                        f.flush()
                        os.fsync(f.fileno())
                    old = read(checkpoint)["file"] if checkpoint.exists() else None
                    _atomic_json(
                        checkpoint,
                        dict(
                            binding=binding,
                            file=path.name,
                            sha=_file_sha(path, stop),
                            shards=i + 1,
                            seen=seen,
                        ),
                    )
                    if old and re.fullmatch("[0-9a-f]{32}\\.npz", old):
                        (job / old).unlink(missing_ok=True)
            need(call(dict(action="finish"))["trained"] == count, "CTR_TRAIN")
            with temporary.open("xb") as out:
                for group in batched(rows(folder, parts[target], labels=False), batch):
                    _check(stop)
                    prediction = call(dict(action="predict", x=[x(r) for r, _ in group]))["scores"]
                    for (r, _), p in zip(group, prediction, strict=True):
                        need(type(p) in (int, float) and 0 <= p <= 1, "CTR_PROBABILITY")
                        out.write(_json([r["index"], p]) + b"\n")
                out.flush()
                os.fsync(out.fileno())
        os.replace(temporary, output)
        effective = {k: v for k, v in params.items() if not (method == "LR" and k == "rank")}
        saved = dict(
            binding=binding,
            sha=_file_sha(output, stop),
            seed=seed,
            mode=mode,
            effective=effective,
            field_sizes=sizes,
            numeric_fields=numbers,
            optimizer="sparse_embedding_sgd" if "epochs" in params else None,
        )
        _atomic_json(receipt, saved)
        return output, saved

    def validate_trial_set(self, rid, key, grid, split, stop):
        need(
            key[:2] == self.key and list(grid.items()) == list(self.grids[key[2]].items()), "CTR_GRID_CHANGED"
        )
        trials = []
        folder, parts = self.inputs(rid, split, stop)
        for config, params in grid.items():
            start = time.monotonic()
            path, receipt = self.predict(rid, key, config, self.validation_seed, split, None, stop)
            values = score(folder, parts["validation"], path, receipt["sha"], stop)
            trials.append(
                dict(
                    config=config,
                    params_sha=digest(params),
                    seconds=time.monotonic() - start,
                    status="OK",
                    value=values["logloss"],
                    metrics=values,
                    prediction=receipt,
                )
            )
        return dict(
            key=key,
            phase="validation",
            code=self.signature,
            split=digest(split),
            queries=digest(parts["validation"]),
            pool=split["feature_state_sha256"],
            metric="LogLoss",
            direction="min",
            configs=list(grid),
            trials=trials,
        )

    def analyze(self, values, stop):
        need(
            len(values) == len(self.grids)
            and {v["key"][2] for v in values} == set(self.grids)
            and len({v["freeze"] for v in values}) == 1,
            "CTR_OUTCOMES",
        )
        summary = []
        for v in values:
            _check(stop)
            need(v["key"][:2] == self.key and [r["seed"] for r in v["repeats"]] == self.seeds, "CTR_SEEDS")
            metrics = [r["metrics"] for r in v["repeats"]]
            summary.append(
                dict(
                    method=v["key"][2],
                    config=v["config"],
                    metrics=metrics,
                    mean_logloss=math.fsum(r["logloss"] for r in metrics) / len(metrics),
                )
            )
        return dict(key=self.key, summary=summary, outcomes_sha=digest(values), freeze=values[0]["freeze"])
