"""Enforce approved design constraints independently of the release producer."""

from pathlib import Path
from boot import need, read, sha
from thesis import digest


def verify_design(root, plan, block_rows, grids, protocol):
    root = Path(root)
    path = root / "project/STUDY_PROPOSAL.json"
    contract = read(path)
    decision = root / "project/DECISIONS_20261229.md"
    need(
        not path.is_symlink()
        and not decision.is_symlink()
        and contract["decision_sha256"] == sha(decision) == protocol["decision_sha256"]
        and sha(path) == protocol["design_sha256"]
        and contract["plan_sha256"] == digest(plan),
        "DECISION_ANCHOR",
    )
    for relative, expected in contract["pinned_inputs"].items():
        source = root / relative
        need(
            source.resolve().is_relative_to(root.resolve())
            and not source.is_symlink()
            and sha(source) == expected,
            "DECISION_SOURCES",
        )
    need(set(contract["blocks"]) == {"/".join(k) for k in block_rows}, "DESIGN_BLOCKS")
    for key, grid in grids.items():
        task, profile, m = key
        cell = contract["blocks"][task + "/" + profile]["methods"][m]
        if "grid_sha256" in cell:
            need(
                cell["candidate_order"] == list(grid) and digest(list(grid.items())) == cell["grid_sha256"],
                "APPROVED_CANDIDATES",
            )
        need(len(grid) in (1, 2) and len({digest(p) for p in grid.values()}) == len(grid), "CANDIDATE_BUDGET")
    for (task, profile), row in block_rows.items():
        spec = row["spec"]
        need(row["factory"].split("-")[0].upper() == task, "TASK_FACTORY")
        if task == "X05":
            need(spec == contract[task][profile], "APPROVED_X05")
        if task in ("R01", "R02"):
            reference = contract["R01"]
            cfg = spec["settings"]
            need(
                cfg["profile"] == profile
                and cfg["k"] == reference["k"]
                and cfg["resources"]["max_bytes"] <= contract["limits"]["checked_bytes"],
                "RANKING_SETTINGS",
            )
            for m in cfg["grids"]:
                need(
                    all(cfg[name][m] == reference[name][m] for name in ("validation_seeds", "final_seeds")),
                    "APPROVED_SEEDS",
                )
            if task == "R01":
                need(
                    cfg["analysis"] == reference["analysis"]
                    and all(cfg[k] == v for k, v in reference["windows"][profile].items()),
                    "APPROVED_R01",
                )
            else:
                from r02_sources import FOLDS

                need(all(cfg[k] == v for k, v in FOLDS.items()), "APPROVED_R02")


def verify_ranking_sources(root, rows):
    """The release must reproduce the reviewed source layout, including the separate target pin."""
    pins = read(Path(root) / "project/RANKING_SOURCE_PINS.json")
    for (task, profile), row in rows.items():
        if task not in ("R01", "R02"):
            continue
        need(
            profile in pins[task] and task + "/" + profile not in pins["excluded"],
            "RANKING_SOURCE_NOT_RESOLVED",
        )
        reference = pins[task][profile]
        spec = row["spec"]
        need(
            all(spec[k] == reference[k] for k in ("validation_events", "final_training", "truth"))
            and spec["settings"]["expected_truth_sha"] == reference["expected_truth_sha"],
            "RANKING_SOURCE_CHANGED",
        )
