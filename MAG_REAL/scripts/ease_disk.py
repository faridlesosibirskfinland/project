"""Blocked EASE, float64. Disk-backed Cholesky and inverse panels, no pruning."""

from contextlib import closing
import math
import shutil
import tempfile

import numpy as np
from scipy.linalg import solve_triangular, cholesky
from boot import need


RESERVE = 4 * 2**30


def check_disk(required):
    need(shutil.disk_usage(tempfile.gettempdir()).free >= required + RESERVE, "EASE_DISK")


def layout(items, nnz, users, budget):
    # Sparse input copies, CSC columns, scratch in CSR products and two tall
    # panels plus triangular solve, reorder and indexing workspaces.
    fixed = 64 * (nnz + users + items + 2)
    width = min(512, items, (budget - fixed) // (128 * items))
    need(width > 0, "EASE_MEMORY")
    count = (items + width - 1) // width
    factor = count * (count + 1) // 2 * width**2 * 8
    weights = items**2 * 8
    return dict(
        width=width,
        workspace=fixed + 128 * items * width,
        disk=factor + weights,
        previous=40 * items**2,
        weights=weights,
    )


def requirements(users, items, nnz, budget):
    """Plan a disk solve before copying the input or transposing a wide matrix."""
    need(all(type(v) is int and v > 0 for v in (users, items, nnz, budget)), "EASE_SHAPE")
    need(nnz <= users * items and budget <= 8 * 2**30, "EASE_SHAPE")
    size, other = sorted((users, items))
    spec = layout(size, nnz, other, budget)
    return dict(
        spec,
        axis="users" if users < items else "items",
        dense_bytes=40 * items**2,
        free_required=spec["disk"] + RESERVE,
    )


def check(stop):
    if stop():
        raise InterruptedError()


class Scores:
    def __init__(self, x, weights, stop):
        self.x, self.weights, self.stop = x, weights, stop

    def close(self):
        self.weights.close()

    def __call__(self, user):
        m = self.x.shape[1]
        scores = np.zeros(m)
        for item in self.x.indices[self.x.indptr[user] : self.x.indptr[user + 1]]:
            check(self.stop)
            self.weights.seek(int(item) * 8 * m)
            row = np.fromfile(self.weights, dtype=np.float64, count=m)
            need(row.size == m, "EASE_WEIGHTS_TRUNCATED")
            scores += row
        return scores


class DualScores:
    """Woodbury identity. Disk holds Q = (X X^T + reg I)^-1 by column."""

    def __init__(self, x, weights, stop, reg, diag):
        self.x, self.weights, self.stop = x, weights, stop
        self.scale = reg / diag

    def close(self):
        self.weights.close()

    def __call__(self, user):
        check(self.stop)
        n = self.x.shape[0]
        self.weights.seek(user * 8 * n)
        column = np.fromfile(self.weights, dtype=np.float64, count=n)
        need(column.size == n, "EASE_WEIGHTS_TRUNCATED")
        # X P = Q X and diag(P) = (1 - diag(X^T Q X)) / reg.
        scores = -(self.x.T @ column) * self.scale
        scores[self.x.indices[self.x.indptr[user] : self.x.indptr[user + 1]]] += 1.0
        return scores


def fit(x, reg, budget, stop):
    if x.shape[0] < x.shape[1]:
        return solve(x.T.tocsr(), reg, budget, stop, original=x)
    return solve(x, reg, budget, stop)


def solve(x, reg, budget, stop, *, original=None, consume=None):
    need(consume is None or (callable(consume) and original is None), "EASE_PANEL_MODE")
    n, m = x.shape
    spec = layout(m, x.nnz, n, budget)
    width = spec["width"]
    ranges = [slice(i, min(i + width, m)) for i in range(0, m, width)]
    blocks = len(ranges)
    need(math.isfinite(reg) and reg > 0, "EASE_REG")
    check(stop)
    check_disk(spec["disk"])
    out = tempfile.TemporaryFile()
    try:
        with closing(tempfile.TemporaryFile()) as factor:

            def tile(i, j, value=None):
                pos = (i * (i + 1) // 2 + j) * width**2 * 8
                factor.seek(pos)
                if value is not None:
                    np.ascontiguousarray(value).tofile(factor)
                    return
                shape = tuple(ranges[t].stop - ranges[t].start for t in (i, j))
                return np.fromfile(factor, dtype=np.float64, count=math.prod(shape)).reshape(shape)

            columns = x.tocsc()
            for i, rows in enumerate(ranges):
                # Reserve the remaining triangular tiles and all future weights.
                check_disk(spec["disk"] - (i * (i + 1) // 2) * width**2 * 8)
                left = columns[:, rows].T
                for j in range(i + 1):
                    check(stop)
                    gram = (left @ columns[:, ranges[j]]).toarray()
                    for k in range(j):
                        check(stop)
                        gram -= tile(i, k) @ tile(j, k).T
                    if i == j:
                        gram.flat[:: gram.shape[0] + 1] += reg
                        part = cholesky(gram, lower=True)
                    else:
                        part = solve_triangular(tile(j, j), gram.T, lower=True).T
                    tile(i, j, part)
            del columns
            if original is not None:
                residual = np.ones(n)
                by_item = original.tocsc()
            # A=L L^T. Solve A P[:,J]=I[:,J] with both triangular sweeps.
            for j, cols in enumerate(ranges):
                size = cols.stop - cols.start
                # A partially written row-major file may be sparse. Reserve space
                # for the next panel even if the apparent file length is already m².
                check_disk(8 * m * size)
                panel = np.zeros((m, size))
                panel[cols] = np.eye(size)
                for i in range(j, blocks):
                    rows = ranges[i]
                    for k in range(j, i):
                        check(stop)
                        panel[rows] -= tile(i, k) @ panel[ranges[k]]
                    panel[rows] = solve_triangular(tile(i, i), panel[rows], lower=True)
                for i in reversed(range(blocks)):
                    check(stop)
                    rows = ranges[i]
                    for k in range(i + 1, blocks):
                        check(stop)
                        panel[rows] -= tile(k, i).T @ panel[ranges[k]]
                    panel[rows] = solve_triangular(tile(i, i), panel[rows], lower=True, trans="T")
                diagonal = np.diag(panel[cols]).copy()
                need(np.isfinite(panel).all() and (diagonal > 0).all(), "EASE_INVERSE")
                if original is not None:
                    # Accumulate only nonzero entries of X in the diagonal.
                    # Each column is contiguous on disk for per-user scoring.
                    for offset, uid in enumerate(range(cols.start, cols.stop)):
                        check(stop)
                        col = np.ascontiguousarray(panel[:, offset])
                        touched = original.indices[original.indptr[uid] : original.indptr[uid + 1]]
                        residual[touched] -= by_item[:, touched].T @ col
                        col.tofile(out)
                    continue
                panel /= -diagonal
                np.fill_diagonal(panel[cols], 0)
                if consume is not None:
                    consume(cols, panel)
                    continue
                for start, row in enumerate(panel):
                    if start % 256 == 0:
                        check(stop)
                    out.seek((start * m + cols.start) * 8)
                    out.write(row.tobytes())
        if consume is not None:
            out.close()
            return
        out.flush()
        check_disk(0)
        need(out.seek(0, 2) == spec["weights"], "EASE_WEIGHTS_TRUNCATED")
        if original is not None:
            need(np.isfinite(residual).all() and (residual > 0).all(), "EASE_DUAL_DIAGONAL")
            return DualScores(original, out, stop, reg, residual)
        return Scores(x, out, stop)
    except BaseException:
        out.close()
        raise
