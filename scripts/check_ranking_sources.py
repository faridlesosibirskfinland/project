"""Reproduce the source commitments and construct configured blocks without training."""

from copy import deepcopy
from pathlib import Path
import tempfile
import sys
from study_inventory import ROOT, SCIENCE, read, sha, digest, compile_plan
from boot import need
from decision_guard import verify_ranking_sources
from full_study_release import BLOCK_FACTORIES
from r02_sources import FOLDS
import r01_sources
import r02_sources


def main():
    need(sys.argv[1:] in ([], ["--local"]), "ARGUMENTS")
    local = bool(sys.argv[1:])
    pins = read(ROOT / "project/RANKING_SOURCE_PINS.json")
    design = read(ROOT / "project/STUDY_PROPOSAL.json")
    plan = compile_plan(read(ROOT / "checked/scope.json"))
    settings = design["R01"]
    rows = {}
    total = 0
    with tempfile.TemporaryDirectory(dir=ROOT / "logs") as temp:
        state = Path(temp)
        for task in ("R01", "R02"):
            for profile, receipt in pins[task].items():
                cuts = settings["windows"][profile] if task == "R01" else FOLDS
                if local:
                    if task == "R01":
                        expected = r01_sources.prepare(
                            ROOT, profile, read(SCIENCE / "windows.json")[profile], cuts, lambda: False
                        )
                    else:
                        expected = r02_sources.prepare(ROOT, profile, lambda: False)
                    need(expected == receipt, "LOCAL_PIN_MISMATCH")
                members = design["blocks"][task + "/" + profile]["methods"]
                count = sum(receipt["counts"])
                # Only constructor bounds for this engineering check, no run budget.
                cfg = dict(
                    profile=profile,
                    **cuts,
                    k=settings["k"],
                    expected_truth_sha=receipt["expected_truth_sha"],
                    analysis=settings["analysis"],
                    resources=dict(
                        max_events=count,
                        max_users=count,
                        max_items=count,
                        max_seconds=1,
                        max_bytes=design["limits"]["checked_bytes"],
                    ),
                )
                for name in ("grids", "validation_seeds", "final_seeds"):
                    cfg[name] = {m: settings[name][m] for m in members}
                spec = dict(
                    settings=cfg, **{k: receipt[k] for k in ("validation_events", "final_training", "truth")}
                )
                factory = task.lower() + "-v1"
                rows[task, profile] = dict(factory=factory, spec=spec)
                block = BLOCK_FACTORIES[factory](
                    ROOT,
                    state,
                    spec,
                    plan=plan,
                    signature=digest("source check"),
                    history_path=state / "thesis.sqlite3",
                )
                need(not block.loaded and set(block.grids) == set(members), "BLOCK_CONSTRUCTION")
                total += len(members)
                print(task, profile, count, len(members), receipt["binding"], flush=True)
        need(total == 154 and len(rows) == 8 and not list(state.iterdir()), "SOURCE_SCOPE")
        verify_ranking_sources(ROOT, rows)
        changed = deepcopy(rows)
        changed["R01", "ML1"]["spec"]["truth"]["sha256"] = digest("tampered")
        for invalid in [changed, {("R02", "KL"): rows["R02", "KA"]}]:
            try:
                verify_ranking_sources(ROOT, invalid)
            except RuntimeError as err:
                need("RANKING_SOURCE" in str(err), "WRONG_REJECTION")
            else:
                raise RuntimeError("INVALID_SOURCE_ACCEPTED")
    print(
        "PASS 8 constructors, 154 method keys, tamper and KL rejected, verify local archives =",
        local,
        sha(ROOT / "project/RANKING_SOURCE_PINS.json"),
    )


if __name__ == "__main__":
    main()
