"""Resumable training loops for local CPU controls. No test labels."""

from pathlib import Path
import numpy as np, torch, io, hashlib
from q10_models import PolicyGame
from heldout import checkpoint
from boot import sha, need
from factor_checks import hyper, conditional


def restore(path, key):
    if not path or not path.is_file():
        return None
    b = path.read_bytes()
    need(hashlib.sha256(b[32:]).digest() == b[:32], "CHECKPOINT_HASH")
    s = torch.load(io.BytesIO(b[32:]), weights_only=True, map_location="cpu")
    need(s["key"] == key, "CHECKPOINT_INPUT")
    return s


def solve(name, x, seed, steps, rank, path, stop, *, burn=0, alpha=2.0):
    need(
        name in ("IRGAN", "BPMF")
        and x.ndim == 2
        and 0 <= burn < steps
        and rank > 1
        and alpha > 0
        and np.isfinite(x).all(),
        "GRID",
    )
    import factor_checks, q10_models

    key = (
        name,
        x.shape,
        str(x.dtype),
        hashlib.sha256(x.tobytes()).hexdigest(),
        seed,
        steps,
        rank,
        burn,
        alpha,
        *[
            sha(Path(p))
            for p in (__file__, factor_checks.__file__, q10_models.__file__)
        ],
    )
    state = restore(path, key)
    start = state["step"] if state else 0
    if name == "IRGAN":
        need(np.isin(x, [0, 1]).all() and (x.sum(1) < x.shape[1]).all(), "DOMAIN")
        torch.manual_seed(seed)
        model = PolicyGame(torch.tensor(x, dtype=torch.float32), rank)
        components = model.players + model.opts
        if state:
            for c, v in zip(components, state["components"], strict=True):
                c.load_state_dict(v)
            torch.set_rng_state(state["rng"])
        for step in range(start, steps):
            if stop():
                raise InterruptedError
            model.step()
            if path:
                checkpoint(
                    path,
                    dict(
                        key=key,
                        step=step + 1,
                        components=[o.state_dict() for o in components],
                        rng=torch.get_rng_state(),
                    ),
                )
        return model.score(0).detach().numpy()
    mask = x > 0
    need(mask.any(), "EMPTY")
    avg = x[mask].mean()
    rng = np.random.default_rng(seed)
    if state:
        rng.bit_generator.state = state["rng"]
        a, b, sums = [z.numpy() for z in state["arrays"]]
    else:
        a = rng.normal(size=(len(x), rank))
        b = rng.normal(size=(x.shape[1], rank))
        sums = np.zeros_like(x, dtype=float)
    for step in range(start, steps):
        if stop():
            raise InterruptedError
        for u, v, r, m in [(a, b, x, mask), (b, a, x.T, mask.T)]:
            mu, prec = hyper(u, rng)
            for j, ids in enumerate(m):
                loc, p = conditional(v[ids], r[j, ids] - avg, mu, prec, alpha)
                u[j] = loc + np.linalg.solve(
                    np.linalg.cholesky(p).T, rng.normal(size=rank)
                )
        if step >= burn:
            sums += avg + a @ b.T
        if path:
            checkpoint(
                path,
                dict(
                    key=key,
                    step=step + 1,
                    arrays=list(map(torch.from_numpy, [a, b, sums])),
                    rng=rng.bit_generator.state,
                ),
            )
    return sums / (steps - burn)
