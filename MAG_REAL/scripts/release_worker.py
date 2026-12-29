"""One fit from anonymous past-only rows on stdin. No data or result paths granted."""

import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))

from boot import need
from worker_guard import restrict
from native_diagnostics import step, diagnostic


def peak():
    if os.name == "nt":
        import ctypes as c
        from windows_isolation import api, check

        counters = (c.c_size_t * 9)()
        check(
            api("psapi", "GetProcessMemoryInfo", c.c_int, [c.c_void_p, c.c_void_p, c.c_uint32])(
                c.c_void_p(-1), c.byref(counters), c.sizeof(counters)
            ),
            "GetProcessMemoryInfo",
        )
        return counters[1]
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def predict(header, raw):
    import numpy as np
    from scipy.sparse import csr_matrix
    import ranking_core

    rows = np.frombuffer(raw, dtype="<i4").reshape(-1, 3)
    users, items = header["shape"]
    indices = rows[:, 0], rows[:, 1]
    seen = csr_matrix((np.ones(len(rows)), indices), shape=(users, items))
    x = csr_matrix((rows[:, 2].astype(float), indices), shape=seen.shape)
    x.eliminate_zeros()
    need(x.nnz and x.max() == 1 and seen.max() == 1, "INVALID_BINARY_HISTORY")
    method = header["method"]
    fields = {
        "MostPopular": set(),
        "ItemKNN": {"k"},
        "UserKNN": {"k"},
        "PureSVD": {"rank"},
        "EASE": {"reg"},
        "iALS": {"reg", "alpha", "steps", "rank"},
    }
    need(method in fields and set(header["params"]) == fields[method], "UNREGISTERED_FIT")
    start = time.perf_counter()
    score = ranking_core.fit(method, x, seed=header["seed"], max_bytes=header["bytes"], **header["params"])
    fit = time.perf_counter() - start
    result = []
    for u in range(users):
        viewed = seen.indices[seen.indptr[u] : seen.indptr[u + 1]]
        result.append(ranking_core.top(score(u), viewed, 10).tolist())
    return dict(ranks=result, fit_seconds=fit, total_seconds=time.perf_counter() - start)


def main():
    header = json.loads(sys.stdin.buffer.readline())
    paths = [
        HERE,
        Path(sys.prefix) / "lib",
        Path(sys.base_prefix) / "lib",
        Path("/usr/lib"),
        Path("/dev/urandom"),
    ]
    with step("worker", "verify_token_and_deny_read"):
        mode = restrict(header["deny"], [str(p) for p in paths if p.exists()], [os.getcwd()])
    for path in header["deny"]:
        try:
            fd = os.open(path, os.O_WRONLY)
        except PermissionError:
            continue
        os.close(fd)
        raise RuntimeError("PRIVATE_FILE_WRITABLE")
    # Verify both the runtime and a writable private scratch directory.
    with step("worker", "numeric_import"):
        import numpy, scipy
        import ranking_core

    assert callable(ranking_core.fit)
    with step("worker", "scratch_write"), open("scratch", "xb") as out:
        out.write(b"ok")
    raw = sys.stdin.buffer.read()
    value = predict(header, raw) if header["method"] else {}
    print(
        json.dumps(
            dict(
                value,
                mode=mode,
                peak_bytes=peak(),
                denied=len(header["deny"]),
                numpy=numpy.__version__,
                scipy=scipy.__version__,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps(dict(failure=diagnostic(exc, "worker", "release_worker"))), flush=True)
        raise SystemExit(1)
