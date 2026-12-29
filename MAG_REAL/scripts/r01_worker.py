"""Restricted R01 validation and prediction. No evaluator, database or label grant."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path[:0] = [str(HERE), str(HERE.parents[1] / "MAG_Handoff/app")]
from boot import need
from thesis import digest


def run(block, rid, stop, *, validation=None, frozen=None):
    need(sys.platform in ("linux","win32") and (validation is None) != (frozen is None), "R01_WORKER_POLICY")
    block._guard()
    delegate = block._materialize(stop)
    store, _ = delegate._session(rid)
    if frozen and store.get("prediction_set"):
        return store.get("prediction_set")
    allowed = [block.root / "validation", block.root / "runs" / digest([block.profile, rid])]
    for directory in allowed:
        need(directory.resolve() == directory and directory.is_dir(), "R01_WORKER_DIRECTORY")
        for path in directory.rglob("*"):
            need(
                not path.is_symlink() and (path.is_dir() or path.stat().st_nlink == 1), "R01_LINKED_WORKSPACE"
            )
    history = [[str(x.path), x.binding] for x in (delegate.events, delegate.past)]
    truth = block._source_root / block._spec["truth"]["path"]
    request = dict(
        root=str(block.root),
        settings=block._settings,
        task=block.task,
        rid=rid,
        history=history,
        plan_sha=block.plan_sha,
        signature=block.signature,
        frozen=frozen,
        validation=validation,
        writable=list(map(str, allowed)),
        deny=[str(truth)],
    )
    with tempfile.TemporaryDirectory(dir=block.root) as work:
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            HOME=work,
            TMPDIR=work,
            SQLITE_TMPDIR=work,
        )
        from windows_isolation import isolated
        with isolated(Path(__file__).resolve(),work,env,request) as process, ThreadPoolExecutor(max_workers=1) as pipe:
            payload = json.dumps(request, allow_nan=False).encode()
            # A full 538-choice freeze exceeds the OS pipe buffer. Keep a
            # single writer alive across cancellation polls, including on NT.
            transfer = pipe.submit(process.communicate, payload)
            try:
                while True:
                    if stop():
                        raise InterruptedError()
                    try:
                        data, _ = transfer.result(timeout=0.5)
                        break
                    except TimeoutError:
                        if transfer.done():
                            data, _ = transfer.result()
                            break
                need(process.returncode == 0, "R01_WORKER_EXIT")
            finally:
                if process.poll() is None:
                    process.kill()
    block._guard()
    value = json.loads(data)
    name = "prediction_set" if frozen else "validation:" + validation[0][2]
    need((value["mode"].startswith("landlock-") if sys.platform=="linux" else value["mode"]=="appcontainer-no-capabilities") and store.get(name) == value["body"], "R01_WORKER_RECEIPT")
    print("R01_RESTRICTED", value["mode"], rid, name, flush=True)
    return value["body"]


def main():
    from worker_guard import restrict
    from r01_block import R01Block
    from r01_event_store import EventRows

    request = json.load(sys.stdin)
    # Loading shared runtime libraries requires read permission on the Python
    # installation, never on project data, other runs or the general cache.
    paths = [
        HERE,
        HERE.parents[1] / "MAG_Handoff/app",
        Path(sys.prefix) / "lib",
        Path(sys.base_prefix) / "lib",
        Path("/usr/lib"),
        Path("/dev/urandom"),
    ]
    paths.extend(Path(p) for p, _ in request["history"])
    mode = restrict(
        request["deny"], [str(p) for p in paths if p.exists()], [*request["writable"], os.getcwd()]
    )
    with contextlib.redirect_stdout(sys.stderr):
        train, past = [EventRows.open(path, binding=b) for path, b in request["history"]]
        rid, frozen = request["rid"], request["frozen"]

        def deny(*args):
            raise RuntimeError("NO_LABELS")

        block = R01Block(
            Path(request["root"]),
            **request["settings"],
            task=request["task"],
            signature=request["signature"],
            plan_sha=request["plan_sha"],
            validation_events=train,
            final_training=past,
            read_truth=deny,
            read_freeze=lambda _: frozen,
        )
        if frozen is None:
            body = block.validate_trial_set(rid, *request["validation"], lambda: False)
        else:
            store, root = block._session(rid)
            _, chosen = block._freeze(rid, store, digest(frozen))
            body = block._predictions(rid, store, root, chosen, digest(frozen), block._guard(lambda: False))
    print(json.dumps(dict(body=body, mode=mode), allow_nan=False))


if __name__ == "__main__":
    main()
