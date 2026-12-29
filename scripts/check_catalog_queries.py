"""Engineering only. Identical query contracts and logical clocks, never student timing."""

from pathlib import Path
import tempfile
from itertools import count
from study_inventory import ROOT, read, digest
from catalog_queries import Catalog, EventRows
from boot import need


def go():
    return False


def reject(fn):
    try:
        fn()
    except RuntimeError as err:
        print("PASS rejected", err)
        return
    raise AssertionError("MISSING_REJECTION")


with tempfile.TemporaryDirectory() as work:
    data = [
        (1, str(u), str(i), int(i % 5 != 0))
        for u in range(1, 151)
        for i in range(1, 151)
        if (u * 127 + i * 79) % 151 < 12
    ]

    def create(name, rows, cut):
        return EventRows.create(
            Path(work) / name,
            rows,
            stop=go,
            max_events=5000,
            max_users=151,
            max_items=151,
            end=cut,
            identity=name,
        )

    future = create("future", data + [(3, "1", "2", 1)], 4)
    opts = dict(max_bytes=8 * 2**30, stop=go)
    reject(lambda: Catalog(future.window(None, 3), 3, **opts))
    catalog = Catalog(create("past", data, 3), 3, **opts)
    queries = catalog.queries(catalog.users[:4])
    binding = digest([catalog.identity, queries])
    reject(lambda: catalog.execute("R23", "Random", {}, 17, queries, binding))
    reject(lambda: catalog.execute("R01", "MostPopular", {"rank": 2}, 17, queries, binding))
    reject(lambda: catalog.execute("R23", "MostPopular", {}, 17, queries[::-1], binding))
    changed = [[q[0], []] for q in queries]
    reject(
        lambda: catalog.execute("R01", "MostPopular", {}, 17, changed, digest([catalog.identity, changed]))
    )
    methods = read(ROOT / "project/STUDY_PROPOSAL.json")["blocks"]["R01/ML1"]["methods"]
    for method in (
        "MostPopular",
        "ItemKNN",
        "iALS",
        "BPR-MF",
        "EASE",
        "UserKNN",
        "PureSVD",
        "Random",
        "RecentPop",
        "ItemKNN-BM25",
        "AsymKNN",
        "P3α",
        "RP3β",
    ):
        for config, params in methods[method]["effective"].items():
            args = method, params, 17, queries, binding
            predictions, _ = catalog.execute("R01", *args)
            for (uid, seen), (u, rank) in zip(queries, predictions, strict=True):
                need(
                    uid == u and len(rank) == len(set(rank)) == 10 and not set(rank).intersection(seen),
                    "BAD_TOP10",
                )
            if method in ("MostPopular", "ItemKNN", "iALS", "BPR-MF", "EASE"):
                repeated, receipt = catalog.execute("R23", *args, clock=count().__next__)
                need(
                    predictions == repeated
                    and receipt["p95_ns"] == 1
                    and receipt["warmups"] == 100
                    and receipt["n"] == 20
                    and receipt["passes"] == 5
                    and receipt["batch"] == 1,
                    "TIMING_REPLAY",
                )
        print("PASS", method, "all grid candidates on past-only fixture")
    print("PASS 13 R01 scorers, five exact R23 replays, logical clock only, no admission")
