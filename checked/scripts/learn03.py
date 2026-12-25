"""Measure actual parameter displacement in the two CPU optimiser steps."""
import math
from contextlib import contextmanager
from contextvars import ContextVar

_trace = ContextVar('mag_update_trace', default=None)

@contextmanager
def track_updates(trace):
    token = _trace.set(trace)
    try:
        yield
    finally:
        _trace.reset(token)

def snapshot(params):
    if _trace.get() is None:
        return None
    return [t.detach().clone() for t in params]

def record_step(params, before):
    log = _trace.get()
    if log is None:
        return
    if not before or len(before) != len(params):
        raise ValueError('missing or incomplete parameter snapshot')
    size = math.sqrt(sum((a.detach().double()-b.double()).square().sum().item()
                         for a,b in zip(params,before)))
    if not math.isfinite(size) or size <= 0:
        raise ValueError('no finite parameter update')
    log.append((len(log)+1,size))
