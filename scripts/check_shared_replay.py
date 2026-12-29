"""Small engineering examples with logical clocks. No scientific timing or registration."""

from pathlib import Path
from itertools import count
from tempfile import TemporaryDirectory
from unittest.mock import patch
from study_inventory import ROOT, read, digest
from catalog_queries import Catalog, EventRows, SHARED
import catalog_queries as module
import r01_adapters


def go():
    return False


def reject(fn):
    try:
        fn()
    except RuntimeError as err:
        print("PASS rejected", err)
        return
    raise AssertionError("MISSING_REJECTION")


with TemporaryDirectory() as work:
    # Entirely synthetic, including the small training budgets below.
    past = [(1, str(u), str(i), int(i % 7 != 0)) for u in range(32) for i in range(40) if (u + 3 * i) % 9 < 2]
    events = EventRows.create(
        Path(work) / "past",
        past,
        stop=go,
        max_events=500,
        max_users=32,
        max_items=40,
        end=2,
        identity="fixture",
    )
    catalog = Catalog(events, 2, max_bytes=8 * 2**30, stop=go)
    queries = catalog.queries(catalog.users[:3])
    binding = digest([catalog.identity, queries])
    source = ROOT / "project/STUDY_PROPOSAL.json"
    grid = read(source)["blocks"]["R01/ML1"]["methods"]
    registry = read(ROOT / "project/SCIENTIFIC_MATRIX.json")
    assert SHARED == {r["method"] for r in registry if r["block"] == "R23/ML1"} & set(grid)
    for name in sorted(SHARED):
        for config, original in grid[name]["effective"].items():
            settings = original.copy()
            if name in ("MultiVAE", "LightGCN"):
                r01_adapters.validate_parameters(name, original)
                settings.update(epochs=2, batch_size=8)
                if name == "LightGCN":
                    settings["samples_per_epoch"] = 24
            if name == "BPR-MF":
                settings["steps"] = 2
            lib = module.r01_adapters if name in r01_adapters.METHODS else module
            with patch.object(lib, "fit", wraps=lib.fit) as fit:
                output, receipt = catalog.replay(name, settings, 17, queries, binding, clock=count().__next__)
                assert fit.call_count == 1 and receipt["independent_replication"] is False
            assert receipt["fit_sha256"] == digest([binding, name, settings, 17])
            assert receipt["predictions_sha256"] == digest(output)
            assert receipt["n"] == 15 and receipt["p95_ns"] == 1 and receipt["warmups"] == 100
            for (u, rank), (uid, seen) in zip(output, queries, strict=True):
                assert u == uid and len(set(rank)) == 10 and not set(seen).intersection(rank)
        print("PASS common ranking", name, "one fit per candidate")

    def replay():
        return catalog.replay("MostPopular", {}, 17, queries, binding, clock=count().__next__)

    with patch.object(module, "timed_catalog", return_value=([(q[0], ("invented",)) for q in queries], {})):
        reject(replay)
    queries[0][1].clear()
    reject(replay)
    print(
        "PASS all seven overlapping R01/R23 methods on fixture, logical clock, no production timings or admission"
    )
