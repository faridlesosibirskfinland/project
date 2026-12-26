"""Instacart full order index. Preserve original IDs, cart sequence and source roles."""

import numpy as np
from boot import need
from full_core import interrupted, streams


def numeric_batches(f, cols, stop):
    next(f)
    tail = b""
    while True:
        interrupted(stop)
        buf = f.read(4 * 1024**2)
        if not buf:
            break
        body, tail = (tail + buf).rsplit(b"\n", 1)
        a = np.fromstring(
            body.replace(b"\r", b"").replace(b"\n", b","), dtype=np.int32, sep=","
        )
        need(len(a) == (body.count(b"\n") + 1) * cols, "IC_WIDTH")
        yield a.reshape(-1, cols)
    if tail:
        a = np.fromstring(tail, dtype=np.int32, sep=",")
        need(len(a) == cols, "IC_TAIL")
        yield a.reshape(1, cols)


def build(path, stop):
    # Sparse flat index; never allocate a users × orders × products tensor.
    count = 3421083
    uid = np.zeros(count + 1, np.int32)
    seq = np.zeros(count + 1, np.int16)
    role = np.zeros(count + 1, np.uint8)
    order = np.empty(count, np.int32)
    used = 0
    offsets = np.zeros(count + 1, np.int32)
    length = np.zeros(count + 1, np.int32)
    items = np.empty(32434489 + 1384617, np.int32)
    pos = 0
    for name, f in streams(path, "IC", stop):
        if name == "orders.csv":
            next(f)
            for line in f:
                if used % 16384 == 0:
                    interrupted(stop)
                i, u, kind, number, _ = line.split(b",", 4)
                i = int(i)
                need(0 < i <= count and not uid[i], "IC_DUPLICATE")
                uid[i] = int(u)
                seq[i] = int(number)
                role[i] = {b"prior": 1, b"train": 2, b"test": 3}[kind]
                order[used] = i
                used += 1
            need(used == count and uid.max() == 206209, "IC_ORDERS")
        elif name.startswith("order_products"):
            expected = 1 if "prior" in name else 2
            start = pos
            for batch in numeric_batches(f, 4, stop):
                ids, products, cart, _ = batch.T
                need(
                    np.all((ids > 0) & (ids <= count))
                    and np.all(role[ids] == expected),
                    "IC_JOIN",
                )
                need(np.all((products > 0) & (products <= 49688)), "IC_PRODUCT")
                first = np.flatnonzero(cart == 1)
                need(not length[ids[first]].any(), "IC_REPEAT")
                offsets[ids[first]] = pos + first
                need(
                    np.array_equal(
                        offsets[ids] + cart - 1, np.arange(pos, pos + len(ids))
                    ),
                    "IC_POSITION",
                )
                np.add.at(length, ids, 1)
                items[pos : pos + len(ids)] = products
                pos += len(ids)
            need(pos - start == (32434489 if expected == 1 else 1384617), "IC_LINES")
    need(
        pos == len(items) and np.array_equal(length > 0, (role == 1) | (role == 2)),
        "IC_JOIN_COUNT",
    )
    perm = np.lexsort((seq[order], uid[order]))
    order = order[perm]
    same = uid[order[1:]] == uid[order[:-1]]
    need(
        np.all((seq[order[1:]] - seq[order[:-1]])[same] == 1)
        and np.all(role[order[:-1]][same] == 1),
        "IC_SEQUENCE",
    )
    return dict(
        order=order,
        user=uid,
        number=seq,
        role=role,
        offset=offsets,
        length=length,
        items=items,
    )


def histories(index, stop):
    user = None
    rows = []
    for oid in index["order"]:
        if user != index["user"][oid]:
            interrupted(stop)
            if rows:
                yield user, rows
            user = int(index["user"][oid])
            rows = []
        if index["role"][oid] == 3:
            continue  # Unlabeled competition orders cannot be targets.
        start = index["offset"][oid]
        rows.append(
            (
                int(oid),
                int(index["role"][oid]),
                index["items"][start : start + index["length"][oid]],
            )
        )
    if rows:
        yield user, rows
