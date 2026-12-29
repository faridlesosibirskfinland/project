"""CoNet paired and residual passes on observed training labels, with exact restart."""

from dataclasses import asdict
import hashlib
from pathlib import Path
import math
import numpy as np
from boot import read, need, sha
from ctr_full_block import _atomic_json, _check
from conet_core import Batch, CoNet, Trainer
from ctr_full_block import _digest as digest


def observed(db, threshold, max_bytes, stop):
    """Align the nth observed example of each reviewer across domains.
    Unmatched rows and identical-ASIN pairs go to independent masked passes.
    """
    need(0 < threshold <= 5 and math.isfinite(threshold), "R17_THRESHOLD")
    n = db.execute("select count(*) from events").fetchone()[0]
    need(n and n * 256 <= max_bytes, "R17_DATA_MEMORY")
    columns = np.zeros((n, 7), dtype=np.int64)
    query = """WITH ordered AS (
        SELECT r.uid AS uid,c.iid AS iid,e.domain,e.asin,e.rating,
        row_number() OVER (PARTITION BY r.uid,e.domain ORDER BY e.stamp,e.asin,e.rowid) AS seq
        FROM events e JOIN reviewers r USING(reviewer) JOIN catalogs c USING(domain,asin))
        SELECT uid,a.iid,a.rating,a.asin,b.iid,b.rating,b.asin
        FROM (SELECT * FROM ordered WHERE domain='a') a
        FULL OUTER JOIN (SELECT * FROM ordered WHERE domain='b') b USING(uid,seq)
        ORDER BY uid,seq"""
    pos = 0
    for uid, ia, ra, sa, ib, rb, sb in db.execute(query):
        _check(stop)
        if ia is not None and ib is not None and sa != sb:
            columns[pos] = [uid, ia, ra >= threshold, 1, ib, rb >= threshold, 1]
            pos += 1
        else:
            if ia is not None:
                columns[pos] = [uid, ia, ra >= threshold, 1, 0, 0, 0]
                pos += 1
            if ib is not None:
                columns[pos] = [uid, 0, 0, 0, ib, rb >= threshold, 1]
                pos += 1
    uid, ia, ra, ma, ib, rb, mb = columns[:pos].T
    need(ma.sum() + mb.sum() == n and np.any(ma & mb), "R17_OBSERVED_COVERAGE")
    mode = {"joint": ma & mb, "a": ma & (1 - mb), "b": mb & (1 - ma)}
    result = {}
    for name, mask in mode.items():
        chosen = mask.astype(bool)
        if chosen.any():
            result[name] = Batch(
                uid[chosen],
                ia[chosen],
                ra[chosen].astype(float),
                ma[chosen].astype(bool),
                uid[chosen],
                ib[chosen],
                rb[chosen].astype(float),
                mb[chosen].astype(bool),
            )
    return result


def fit(
    config,
    parts,
    *,
    epochs,
    batch_size,
    order,
    shuffle,
    checkpoint_interval,
    work,
    source_binding,
    max_bytes,
    stop,
):
    """A phase checkpoint owns a model, Adam slots, order, cursor and RNG."""
    need(
        set(order) == set(parts)
        and len(order) == len(parts)
        and "joint" in parts
        and all(type(i) == int and i > 0 for i in [epochs, batch_size, checkpoint_interval, max_bytes]),
        "R17_SCHEDULE",
    )
    h = hashlib.sha256()
    for mode in order:
        batch = parts[mode]
        overlap = batch.mask_a & batch.mask_b
        need(np.array_equal(batch.users_a[overlap], batch.users_b[overlap]), "R17_USER_ALIGNMENT")
        for key, x in vars(batch).items():
            h.update(repr((mode, key, x.shape, x.dtype.str)).encode())
            h.update(np.ascontiguousarray(x))
    binding = digest(
        [
            asdict(config),
            source_binding,
            h.hexdigest(),
            order,
            shuffle,
            epochs,
            batch_size,
            sha(Path(__file__)),
            sha(Path(__file__).with_name("conet_core.py")),
            np.__version__,
        ]
    )
    size = config.users * config.user_dim + (config.items_a + config.items_b) * config.item_dim
    prev = config.user_dim + config.item_dim
    for width in config.hidden + (2,):
        size += 3 * (prev + 1) * width
        prev = width
    need(
        8 * size * 20 + sum(a.nbytes for b in parts.values() for a in vars(b).values()) * 4 <= max_bytes,
        "R17_MODEL_MEMORY",
    )
    folder = Path(work)
    folder.mkdir(exist_ok=True, parents=True)
    pointer = folder / "progress.json"
    need(not folder.is_symlink() and not pointer.is_symlink(), "R17_PATH")
    state = read(pointer) if pointer.exists() else None
    schedule = [(epoch, mode) for epoch in range(epochs) for mode in order]
    index = 0
    if state:
        need(state["binding"] == binding and 0 <= state["step"] < len(schedule), "R17_CHANGED_TRAINING")
        index = state["step"]
        file = folder / (state["sha"] + ".npz")
        need(file.parent == folder and not file.is_symlink() and sha(file) == state["sha"], "R17_CORRUPT")
        trainer = Trainer.load(file, parts[schedule[index][1]])
        need(
            (trainer.epoch, trainer.mode) == schedule[index]
            and trainer.model.config == config
            and trainer.batch_size == batch_size
            and trainer.shuffle == shuffle,
            "R17_STATE",
        )
        model = trainer.model
    else:
        model = CoNet(config)
        trainer = None
    for step in range(index, len(schedule)):
        epoch, mode = schedule[step]
        if trainer is None:
            trainer = Trainer(
                model, parts[mode], batch_size=batch_size, mode=mode, shuffle=shuffle, epoch=epoch
            )
        since = 0
        while not trainer.complete:
            _check(stop)
            trainer.step()
            since += 1
            if trainer.complete or since == checkpoint_interval or stop():
                output = folder / "step.npz"
                trainer.save(output)
                checksum = sha(output)
                output.replace(folder / (checksum + ".npz"))
                old = state
                state = dict(
                    binding=binding,
                    step=step,
                    sha=checksum,
                    completed=trainer.complete,
                    cursor=trainer.cursor,
                )
                _atomic_json(pointer, state)
                if old and old["sha"] != checksum:
                    (folder / (old["sha"] + ".npz")).unlink(missing_ok=True)
                since = 0
                _check(stop)
        trainer = None
    return model, state


def populations(db):
    """Shared target history is mandatory for the paired warm comparison."""
    rows = db.execute("""SELECT r.uid,count(distinct case when e.domain='a' then e.asin end),
           count(distinct case when e.domain='b' then e.asin end)
           FROM reviewers r JOIN events e USING(reviewer) GROUP BY r.uid ORDER BY r.uid""")
    groups = {"warm": [], "target_cold": [], "source_cold": []}
    for uid, a, b in rows:
        groups["warm" if a and b else ("target_cold" if a else "source_cold")].append(uid)
    return groups
