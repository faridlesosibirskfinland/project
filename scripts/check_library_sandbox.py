"""Use pinned RecBole inside actual restricted R01 workers, with tiny control settings."""

from check_r01_library_integration import configurations
from check_r01_registered_storage import RegisteredStorage, GO, outcomes
from check_r01_block import validate
from r01_worker import run
from unittest.mock import patch


def check():
    fixture = RegisteredStorage()
    fixture.setUp()
    try:
        settings = fixture.spec["settings"]
        grids = {"MostPopular": settings["grids"]["MostPopular"], **configurations()}
        settings.update(
            grids=grids,
            validation_seeds={k: 3 for k in grids},
            final_seeds={k: [7] for k in grids},
            analysis=dict(
                baseline="MostPopular", contrasts=sorted(configurations()), alpha=0.05, draws=100, seed=5
            ),
        )
        settings["resources"].update(max_seconds=300.0, max_bytes=32 * 2**20)
        block = fixture.block()

        def execute(rid, key, grid, split, stop):
            return run(block, rid, stop, validation=[key, grid, split])

        with patch.object(block, "validate_trial_set", execute):
            results = validate(block, fixture.holder)
        assert all(t["status"] == "OK" for row in results for t in row["trials"])
        sealed = run(block, "control", GO, frozen=fixture.holder["lock"])
        assert len(sealed["outputs"]) == 5 and "truth" not in block._stores
        values = outcomes(block, fixture.holder)
        summary = block.analyze(values, GO)
        assert summary["users"] == 5 and len(summary["quality"]) == 5
        print("PASS four restricted RecBole workers, baseline, sealed refit and outcome")
    finally:
        fixture.tearDown()


if __name__ == "__main__":
    check()
