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
