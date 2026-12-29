"""Common R01/R23 catalog scorer for workers. Never accept a file containing later events."""

from contextlib import contextmanager, ExitStack, closing
import numpy as np
from boot import need
from executor_core import fit
import r01_adapters
from ranking_core import top
from r01_event_store import EventRows
from query_contracts import timed_catalog
from thesis import digest

CORE = {
    "MostPopular": set(),
    "ItemKNN": {"k"},
    "UserKNN": {"k"},
    "PureSVD": {"rank"},
    "iALS": {"reg", "rank", "alpha", "steps"},
    "BPR-MF": {"reg", "rank", "lr", "steps"},
    "EASE": {"reg"},
}
SHARED = {"MostPopular", "ItemKNN", "BPR-MF", "iALS", "EASE", "MultiVAE", "LightGCN"}


class Catalog:
    """One physical past-only event store and one canonical order, independent of method."""

    def __init__(self, events, cut, *, max_bytes, stop):
        window = dict(start=None, end=cut)
        need(
            isinstance(events, EventRows)
            and events.binding["source_window"] == window
            and events.binding["view_window"] == window
            and 0 < max_bytes <= 8 * 2**30,
            "PHYSICAL_WINDOW",
        )
        events.verify(stop=stop)
        self.users, self.items, self.x, self.seen = events.catalog(cut, stop, max_bytes)
        self.identity = digest([events.binding["events_sha256"], self.users, self.items, cut])
        self.events, self.cut, self.stop, self.max_bytes = events, cut, stop, max_bytes
        self.positions = {u: i for i, u in enumerate(self.users)}

    def queries(self, ids):
        need(ids and list(ids) == sorted(set(ids)) and set(ids) <= self.positions.keys(), "QUERY_AXIS")

        def excluded(u):
            r = self.positions[u]
            return [self.items[j] for j in self.seen.indices[self.seen.indptr[r] : self.seen.indptr[r + 1]]]

        return [[u, excluded(u)] for u in ids]

    @contextmanager
    def score(self, method, params, seed):
        with ExitStack() as stack:
            if method in CORE:
                need(set(params) == CORE[method], "UNUSED_CORE_SETTING")
                model = fit(method, self.x, seed=seed, stop=self.stop, max_bytes=self.max_bytes, **params)
                if hasattr(model, "close"):
                    stack.enter_context(closing(model))
            else:
                need(
                    method in r01_adapters.METHODS
                    and params.get("max_bytes", self.max_bytes) <= self.max_bytes,
                    "CATALOG_METHOD",
                )
                context = dict(events=self.events, users=self.users, items=self.items, cut=self.cut)
                model = r01_adapters.fit(method, self.x, seed=seed, stop=self.stop, context=context, **params)

            def rank(query):
                if self.stop():
                    raise InterruptedError
                r = self.positions[query[0]]
                z = model(r)
                need(np.shape(z) == (len(self.items),), "CATALOG_WIDTH")
                seen = self.seen.indices[self.seen.indptr[r] : self.seen.indptr[r + 1]]
                return [self.items[j] for j in top(z, seen, 10)]

            yield rank

    def execute(self, task, method, params, seed, queries, binding, **timing):
        need(task in ("R01", "R23") and (task == "R01" or method in SHARED), "CATALOG_TASK")
        need(
            binding == digest([self.identity, queries]) and queries == self.queries([q[0] for q in queries]),
            "QUERY_BINDING",
        )
        with self.score(method, params, seed) as rank:
            if task == "R23":
                predictions, cost = timed_catalog(queries, digest(queries), rank, self.stop, **timing)
                return [[u, list(items)] for u, items in predictions], cost
            need(not timing, "R01_TIMING")
            return [[q[0], rank(q)] for q in queries], None

    def replay(self, method, params, seed, queries, binding, *, clock):
        """One fit for identical R01/R23 inputs. Return a single ranking and a linked cost record.

        The trusted coordinator supplies the frozen common queries and checks the
        target window separately. No validation or final labels enter this call.
        """
        need(method in SHARED and callable(clock), "SHARED_SCORER")
        need(
            binding == digest([self.identity, queries]) and queries == self.queries([q[0] for q in queries]),
            "QUERY_BINDING",
        )
        identity = digest([binding, method, params, seed])
        with self.score(method, params, seed) as rank:
            predictions, cost = timed_catalog(queries, digest(queries), rank, self.stop, clock=clock)
            # Check the untimed scoring path against the timed one on the same fit.
            for query, (user, items) in zip(queries, predictions, strict=True):
                need(user == query[0] and tuple(rank(query)) == items, "R23_R01_MISMATCH")
        need(
            identity == digest([binding, method, params, seed])
            and binding == digest([self.identity, queries]),
            "REPLAY_MUTATION",
        )
        rows = [[u, list(items)] for u, items in predictions]
        return rows, dict(
            cost,
            method=method,
            seed=seed,
            fit_sha256=identity,
            predictions_sha256=digest(rows),
            binding=binding,
            independent_replication=False,
        )
