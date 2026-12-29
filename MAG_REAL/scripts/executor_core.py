"""Orchestration primitives. Only a reviewed release may supply adapters and isolated evaluation."""

from pathlib import Path
import math, sqlite3, contextlib, hashlib, json
from boot import need
from thesis import digest, encode
from ranking_core import prepare, fit as fit_in_memory, top
import numpy as np


def fit(method, x, *, stop=lambda: False, max_bytes=512 * 2**20, **params):
    """Select disk EASE only in the study. Keep the archived pilot code byte-identical."""
    if method == "EASE" and 40 * x.shape[1] ** 2 > max_bytes:
        from scipy import sparse
        from ease_disk import fit as blocked_ease, requirements, check_disk
        if sparse.issparse(x):
            spec = requirements(*x.shape, int(x.nnz), max_bytes)
            check_disk(spec["disk"])
        matrix = sparse.csr_matrix(x, dtype=np.float64, copy=True)
        matrix.sort_indices()
        need(matrix.has_canonical_format and matrix.nnz and (matrix.data == 1).all()
             and params.get("steps", 2) > 0 and params.get("rank", 8) > 0, "BINARY")
        return blocked_ease(matrix, params.get("reg", 0.1), max_bytes, stop)
    return fit_in_memory(method, x, stop=stop, max_bytes=max_bytes, **params)


def freeze(plan, validation, code_pin):
    keys = [j[1:] for j in plan if j[0] == "validation"]
    need(
        len(keys) == len(validation) == 538
        and keys == [j[1:] for j in plan if j[0] == "test"]
        and len(set(map(tuple, keys))) == 538,
        "INCOMPLETE",
    )
    chosen = []
    blocks = {}
    for key, v in zip(keys, validation):
        need(
            v["key"] == key and v["phase"] == "validation" and v["code"] == code_pin,
            "WRONG_CELL",
        )
        common = (v["split"], v["queries"], v["pool"], v["metric"], v["direction"])
        need(
            all(common) and blocks.setdefault(tuple(key[:2]), common) == common,
            "INCOMPARABLE",
        )
        need(v["direction"] in ("max", "min"), "DIRECTION")
        need(
            len(v["trials"]) == len(v["configs"]) > 0
            and len(set(v["configs"])) == len(v["configs"]),
            "GRID",
        )
        good = []
        for c, r in zip(v["configs"], v["trials"]):
            need(
                r["config"] == c
                and r["status"] in ("OK", "FAILED", "TIMEOUT")
                and math.isfinite(r["seconds"])
                and r["seconds"] >= 0,
                "ATTEMPT",
            )
            if r["status"] == "OK":
                need(math.isfinite(r["value"]), "METRIC")
                good.append((r["value"], c))
        need(good, "NO_VALID_TRIAL")
        best = (max if v["direction"] == "max" else min)(x for x, c in good)
        # Ties require the pre-registered ordering in configs.
        selected = next(c for x, c in good if x == best)
        chosen.append(
            dict(
                key=key,
                config=selected,
                validation=digest(v),
                params_sha=next(
                    r.get("params_sha") for r in v["trials"] if r["config"] == selected
                ),
            )
        )
    need(len(blocks) == 68, "BLOCKS")
    return dict(plan=digest(plan), code=code_pin, choices=chosen)


class Execution:
    """Bind the existing queue to per-block adapters without sharing prior test results."""

    approved = False

    def __init__(
        self,
        plan,
        signature,
        blocks,
        adapters,
        evidence,
        isolated,
        report,
        full_inputs=None,
    ):
        self.plan = plan
        self.plan_sha = digest(plan)
        self.signature = signature
        self.adapters = adapters
        self.evidence = evidence
        self.blocks = blocks
        self.isolated = isolated
        self.report = report
        self.full_inputs = full_inputs
        self.indices = {tuple(job): i for i, job in enumerate(plan)}
        need(len(self.indices) == len(plan) == 1214, "PLAN")

    def verify(self, key):
        """Check reviewed evidence against the exact adapter, plan and protocol."""
        row = self.evidence.get(key)
        block = self.blocks.get(key[:2])
        grid = self.adapters.get(key[2])
        if not isinstance(row, dict) or not grid or block is None:
            return False
        if not all(
            callable(getattr(block, n, None))
            for n in ("prepare", "validate_trial_set", "analyze")
        ):
            return False
        if not callable(getattr(self.isolated, "evaluate", None)) or not callable(
            self.report
        ):
            return False
        if (
            row.get("key") != list(key)
            or row.get("plan") != self.plan_sha
            or row.get("code") != self.signature
            or row.get("grid") != digest(list(grid.items()))
        ):
            return False
        if self.full_inputs is not None and key[1] in self.full_inputs.sources:
            if (
                not callable(getattr(block, "prepare_full", None))
                or row.get("source_sha256") != self.full_inputs.sources[key[1]]["sha"]
            ):
                return False
        records = row.get("records", {})
        required = {
            "protocol",
            "source",
            "license",
            "split",
            "reference",
            "implementation",
            "leakage",
            "metrics",
            "budget",
            "isolation",
            "recovery",
        }
        if not isinstance(records, dict) or set(records) != required:
            return False
        for label, record in records.items():
            if (
                not isinstance(record, dict)
                or record.get("status") != "PASS"
                or record.get("key") != list(key)
                or record.get("kind") != label
                or not record.get("artifact")
            ):
                return False
        return records["reference"]["artifact"] != records["implementation"][
            "artifact"
        ] and row.get("review_sha") == digest(records)

    def split_full(self, block, rid, key, stop):
        src = self.full_inputs
        need(src.ready(), "FULL_INPUT_REQUIRED")
        first = next(k for k in src.keys if k[:2] == list(key))
        complete = False
        count = 0

        def records():
            nonlocal complete, count
            for record in src.rows(first, stop):
                count += 1
                yield record
            complete = True

        with contextlib.closing(records()) as stream:
            result = block.prepare_full(rid, stream, stop)
        if stop():
            raise InterruptedError()
        need(complete and count > 0 and src.ready(), "INCOMPLETE_STREAM")
        need(isinstance(result, dict) and result, "NO_SPLIT")
        return dict(
            result, source_sha256=src.sources[key[1]]["sha"], source_records=count
        )

    def execute_interruptible(self, rid, job, previous, stop):
        if stop():
            raise InterruptedError()
        need(
            len(previous) < len(self.plan) and self.plan[len(previous)] == job, "ORDER"
        )
        phase, *key = job

        def fetch(label, *parts):
            value = previous[self.indices[(label, *parts)]]
            need(
                value["job"] == [label, *parts]
                and value["run"] == rid
                and digest(value["body"]) == value["sha"],
                "DEPENDENCY",
            )
            return value["body"]

        def sealed():
            return freeze(
                self.plan,
                [fetch(*j) for j in self.plan if j[0] == "validation"],
                self.signature,
            )

        if phase == "freeze":
            body = sealed()
        elif phase == "report":
            body = self.report(
                [fetch(*j) for j in self.plan if j[0] == "analysis"], stop
            )
        else:
            block = self.blocks[tuple(key[:2])]
            if phase == "split":
                if self.full_inputs is not None and key[1] in self.full_inputs.sources:
                    body = self.split_full(block, rid, key, stop)
                else:
                    body = block.prepare(rid, stop)
            elif phase == "validation":
                body = block.validate_trial_set(
                    rid, key, self.adapters[key[2]], fetch("split", *key[:2]), stop
                )
            elif phase == "test":
                frozen = fetch("freeze")
                need(frozen == sealed(), "CHANGED_SELECTION")
                choice = next(c for c in frozen["choices"] if c["key"] == key)
                body = self.isolated.evaluate(
                    rid, key, choice["config"], digest(frozen), stop
                )
                need(
                    body["key"] == key
                    and body["config"] == choice["config"]
                    and body["freeze"] == digest(frozen),
                    "TEST_BINDING",
                )
            elif phase == "analysis":
                body = block.analyze(
                    [fetch(*j) for j in self.plan if j[0] == "test" and j[1:3] == key],
                    stop,
                )
            else:
                raise ValueError(phase)
        need(type(body) is dict and body, "EMPTY_RESULT")
        return dict(job=job, run=rid, body=body, sha=digest(body))

    def validate(self, job, result):
        return (
            result["job"] == job
            and bool(result["run"])
            and digest(result["body"]) == result["sha"]
        )


def predict_catalog(path, events, cut, method, params, k, stop, *, max_bytes=None, read_stop=None):
    """Commit predictions before truth; separate read cancellation from denied fit.

    R01 production callers pass read_stop explicitly. A sealed prediction set
    supplies stop=True to forbid fitting, while read_stop remains the real pause
    callback. Legacy direct calls can still restore a complete cache with a
    denied-fit callback and no read cancellation callback.
    """
    from r01_adapters import METHODS as NATIVE_METHODS, dependencies, source_files
    from r01_event_store import EventRows, streaming_digest

    read_stop = (lambda: False) if read_stop is None else read_stop
    need(callable(read_stop), "R01_STOP")
    if read_stop():
        raise InterruptedError()
    disk_rows = isinstance(events, EventRows)
    if disk_rows:
        need(k > 0 and type(max_bytes) is int and max_bytes > 0, "R01_MEMORY_BUDGET")
        events.validate_window(None, cut, stop=read_stop)
        # A completed checkpoint must return without fitting or consulting the
        # training stop callback (the sealed evaluator deliberately denies fit).
        # Count on disk first; construct CSR only if predictions remain missing.
        with events.read_connection(read_stop) as source:
            where, values = events.sql_filter("e", cut=cut)
            user_count = source.execute(
                "SELECT count(*) FROM (SELECT user_key FROM events e WHERE ("
                + where + ") AND positive=1 GROUP BY user_key COLLATE EVENT_ID)", values
            ).fetchone()[0]
    else:
        source, events = iter(events), []
        for row in source:
            if read_stop():
                raise InterruptedError()
            need(row[0] < cut, "FUTURE_TRAIN")
            events.append(row)
        need(k > 0, "FUTURE_TRAIN")
        user_count = len({row[1] for row in events if row[3]})
    need(user_count > 0, "EMPTY_TRAIN")
    optional = method in {"NeuMF", "RecVAE", "DiffRec", "NGCF"}
    native = method in NATIVE_METHODS
    extra = b""
    if optional:
        from importlib.metadata import version
        from r01_library_contract import request_binding

        extra = b"".join(
            Path(__file__).with_name(n).read_bytes()
            for n in ("library_engine.py", "library_catalog.py", "r01_library_contract.py")
        )
        extra += encode(
            [version(n) for n in ("recbole", "torch", "scipy", "numpy", "pandas")]
        ).encode()
        # Verify the exact library sources/configuration before accepting a
        # completed prediction cache, whose fast path never constructs Worker.
        extra += encode(request_binding(method, **params)).encode()
    if native:
        from importlib.metadata import version

        extra += b"".join(Path(__file__).with_name(name).read_bytes()
                          for name in source_files(method))
        extra += encode([[name, version(name)] for name in dependencies(method)]).encode()
    signature = streaming_digest(
        [
            events,
            cut,
            method,
            params,
            k,
            hashlib.sha256(
                Path(__file__).with_name("ranking_core.py").read_bytes()
                + Path(__file__).with_name("ease_disk.py").read_bytes()
                + Path(__file__).read_bytes()
                + Path(__file__).with_name("r01_event_store.py").read_bytes()
                + extra
            ).hexdigest(),
        ], stop=read_stop,
    )
    with contextlib.closing(sqlite3.connect(path)) as db:
        with db:
            db.execute(
                "create table if not exists checkpoint(id integer primary key,signature text,done integer)"
            )
            db.execute(
                "create table if not exists predictions(pos integer primary key,payload text,checksum text)"
            )
            db.execute("insert or ignore into checkpoint values(1,?,0)", (signature,))
        sig, n = db.execute(
            "select signature,done from checkpoint where id=1"
        ).fetchone()
        need(sig == signature and 0 <= n <= user_count, "CHANGED_REQUEST")
        rows = []
        for i, p, h in db.execute("select * from predictions order by pos"):
            if read_stop():
                raise InterruptedError()
            need(i == len(rows) and digest([sig, i, p]) == h, "CORRUPT_RESULT")
            rows.append(json.loads(p))
        need(n == len(rows), "LOST_RESULT")
        if n == user_count:
            return rows
        if stop():
            raise InterruptedError()
        if disk_rows:
            users, items, x, history = events.catalog(cut, stop=stop, max_bytes=max_bytes)
        else:
            users, items, x, history = prepare(events, cut)
        need(len(users) == user_count, "CHANGED_REQUEST")
        if optional:
            from library_catalog import scorer

            ctx = scorer(path, signature, method, x, stop, **params)
        elif native:
            from r01_adapters import fit as native_fit

            ctx = contextlib.nullcontext(native_fit(method, x, stop=stop,
                context=dict(events=events, users=users, items=items, cut=cut), **params))
        else:
            model = fit(method, x, stop=stop, **params)
            ctx = contextlib.closing(model) if hasattr(model, "close") else contextlib.nullcontext(model)
        with ctx as score:
            for i in range(n, len(users)):
                if stop():
                    raise InterruptedError()
                seen = history.getrow(i).indices
                ids = top(score(i), seen, k)
                row = [users[i], [items[j] for j in ids]]
                payload = encode(row)
                with db:
                    db.execute(
                        "insert into predictions values(?,?,?)",
                        (i, payload, digest([sig, i, payload])),
                    )
                    need(
                        db.execute(
                            "update checkpoint set done=? where id=1 and done=?",
                            (i + 1, i),
                        ).rowcount
                        == 1,
                        "WRITER",
                    )
                rows.append(row)
            return rows
