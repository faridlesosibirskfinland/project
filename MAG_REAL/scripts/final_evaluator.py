"""Trusted coordinator for restricted fit workers and sealed final scoring."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import uuid

from boot import need, read
from thesis import digest, encode
from full_study_executor import StudyFreezeReader
from ctr_study import CTRStudy, score
from r11_study import BasketStudy
from r21_study import RerankStudy
from x07_study import BanditStudy
from r01_registered_block import RegisteredR01Block
from r01_worker import run as restricted_r01


def seal(path, body):
    """Publish once. Replays must match exactly even after a database rewrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    need(not path.is_symlink() and not path.parent.is_symlink(), "SEAL_PATH")
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(encode(body).encode())
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
    finally:
        tmp.unlink(missing_ok=True)
    need(read(path) == body, "SEAL_CHANGED")


class FinalEvaluator:
    def __init__(self, state, blocks, plan, signature):
        self.state = Path(state)
        self.reader = StudyFreezeReader(self.state / "thesis.sqlite3", plan, signature)
        self.blocks = blocks
        self.signature = signature
        self.plan = plan

    def _split(self, rid, key):
        job = ["split", *key[:2]]
        index = self.plan.index(job)
        with closing(sqlite3.connect(self.reader.path.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT payload,checksum FROM results WHERE id=? AND pos=?", (rid, index)
            ).fetchone()
        need(row and digest([rid, index, job, row[0]]) == row[1], "FINAL_SPLIT")
        value = json.loads(row[0])
        need(
            value["run"] == rid and value["job"] == job and value["sha"] == digest(value["body"]),
            "FINAL_SPLIT",
        )
        return value["body"]

    def validate_trial_set(self, rid, key, grid, split, stop):
        block = self.blocks[tuple(key[:2])]
        if isinstance(block, RegisteredR01Block):
            return restricted_r01(block, rid, stop, validation=[key, grid, split])
        need(isinstance(block, (CTRStudy, BasketStudy, BanditStudy, RerankStudy)), "VALIDATION_UNSUPPORTED")
        return block.validate_trial_set(rid, key, grid, split, stop)

    def evaluate(self, rid, key, config, freeze, stop):
        frozen = self.reader(rid)
        need(digest(frozen) == freeze, "FINAL_FREEZE")
        path = self.state / "seals" / digest([rid, self.signature])
        need(read(path / "freeze.json") == frozen, "FINAL_SEAL")
        choice = next(x for x in frozen["choices"] if x["key"] == key)
        block = self.blocks[tuple(key[:2])]
        need(
            choice["config"] == config and digest(block.grids[key[2]][config]) == choice["params_sha"],
            "FINAL_PARAMETERS",
        )
        split = self._split(rid, key)
        if isinstance(block, RegisteredR01Block):
            need(block.prepare(rid, stop) == split, "R01_FINAL_SPLIT")
            predictions = restricted_r01(block, rid, stop, frozen=frozen)
            need(predictions["freeze"] == freeze, "R01_FINAL_FREEZE")
            seal(path / (digest(key[:2]) + ".json"), predictions)
            return block.evaluate(rid, key, config, freeze, stop)
        if isinstance(block, RerankStudy):
            outputs = block.predict(rid, key, config, split, frozen, stop)
            receipt = outputs[1]
            seal(
                path / (digest(key) + ".json"),
                dict(choice=choice, freeze=freeze, split=digest(split), output=receipt),
            )
            return dict(
                key=key,
                run=rid,
                config=config,
                freeze=freeze,
                code=self.signature,
                params_sha=choice["params_sha"],
                split=digest(split),
                prediction=receipt,
                metrics=block.score(outputs, True, stop),
            )
        if isinstance(block, BanditStudy):
            output = block.predict(rid, key, config, split, freeze, stop)
            seal(
                path / (digest(key) + ".json"),
                dict(choice=choice, freeze=freeze, split=digest(split), output=output),
            )
            return dict(
                key=key,
                run=rid,
                config=config,
                freeze=freeze,
                code=self.signature,
                params_sha=choice["params_sha"],
                split=digest(split),
                prediction=output,
                metrics=block.score(rid, split, output, True, stop),
            )
        if isinstance(block, BasketStudy):
            output, receipt = block.predict(rid, key, config, split, freeze, stop)
            seal(
                path / (digest(key) + ".json"),
                dict(choice=choice, freeze=freeze, split=digest(split), output=receipt),
            )
            return dict(
                key=key,
                run=rid,
                config=config,
                freeze=freeze,
                code=self.signature,
                params_sha=choice["params_sha"],
                split=digest(split),
                prediction=receipt,
                metrics=block.score(output, receipt, split, stop),
            )
        need(isinstance(block, CTRStudy) and key[:2] == block.key, "FINAL_TASK_UNSUPPORTED")
        # No final label stream is parsed until all seeds have committed scores.
        outputs = [block.predict(rid, key, config, seed, split, freeze, stop) for seed in block.seeds]
        seal(
            path / (digest(key) + ".json"),
            dict(choice=choice, freeze=freeze, split=digest(split), outputs=[r for _, r in outputs]),
        )
        folder, parts = block.inputs(rid, split, stop)
        repeats = [
            dict(receipt, metrics=score(folder, parts["test"], prediction, receipt["sha"], stop))
            for prediction, receipt in outputs
        ]
        return dict(
            key=key,
            config=config,
            freeze=freeze,
            run=rid,
            code=self.signature,
            split=digest(split),
            params_sha=choice["params_sha"],
            repeats=repeats,
        )


def factory(root, state, spec, *, blocks, plan, signature):
    need(
        spec == {"mode": "restricted-pipes-v1"}
        and all(
            isinstance(b, (CTRStudy, RegisteredR01Block, BasketStudy, BanditStudy, RerankStudy))
            for b in blocks.values()
        ),
        "FINAL_UNSUPPORTED_ISOLATION",
    )
    need(
        os.name == "nt" or (os.name == "posix" and os.uname().sysname == "Linux"),
        "FINAL_PLATFORM_NOT_VERIFIED",
    )
    return FinalEvaluator(state, blocks, plan, signature)
