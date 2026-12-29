"""Maintainer command. Freeze only the approved ML1 grid and inspected code."""

from pathlib import Path
import json
import subprocess
import sys
import re
from study_inventory import ROOT, SCIENCE, CODE, read, sha, digest, compile_plan
from boot import need
from full_study_executor import EVIDENCE_KINDS, selected_plan


def protocol():
    original = ROOT / "project/STUDY_PROPOSAL_ORIGINAL.json"
    need(sha(original) == "01cb452591ab96c42b6975388ca4dec1ef86c53b83fc75dbc7a1adea632eeb1f", "DESIGN_DRIFT")
    design = read(ROOT / "project/STUDY_PROPOSAL.json")
    target = compile_plan(read(ROOT / "checked/scope.json"))
    need(
        design["R01"] == read(original)["R01"] and digest(target) == read(original)["plan_sha256"],
        "PLAN_DRIFT",
    )
    settings = design["R01"]
    members = {}
    for m in ("MostPopular", "ItemKNN", "iALS", "EASE"):
        cell = design["blocks"]["R01/ML1"]["methods"][m]
        grid = settings["grids"][m]
        need(
            list(grid) == cell["candidate_order"]
            and settings["final_seeds"][m] == cell["final_seeds"]
            and all(
                all(grid[c][k] == v for k, v in params.items()) for c, params in cell["effective"].items()
            )
            and len({digest(p) for p in cell["effective"].values()}) == len(grid),
            "EFFECTIVE_GRID",
        )
        members[m] = {k: cell[k] for k in ("candidate_order", "effective", "final_seeds", "grid_sha256")}
    return dict(
        status="REGISTERED",
        release_id="MAG-A1-R01-ML1-20261229",
        block=["R01", "ML1"],
        dataset="MovieLens 1M",
        source=read(SCIENCE / "windows.json")["ML1"],
        pins=read(ROOT / "project/RANKING_SOURCE_PINS.json")["R01"]["ML1"],
        target_sha256=digest(target),
        decision=sha(ROOT / "project/START_DECISIONS_20261229.md"),
        windows=settings["windows"]["ML1"],
        unit="Unix seconds, [cut,end), training strictly before cut",
        history="binary rating >= 4, every past item in catalog, exclude all seen incl. negatives",
        queries="all positive-history users ranked, evaluate those with >=1 new positive in catalog, decimal string ID ascending for ties",
        methods=members,
        selection="max macro nDCG@10, first registered tie, all trials required, seed 17",
        algorithms=dict(
            MostPopular="positive user counts",
            ItemKNN="item cosine top k per target, no self, sum over positives",
            EASE="exact ridge, zero diagonal, float64 solve",
            iALS="binary confidence 1+alpha*x, PCG64 normal(0,0.1) items, user then item SPD solves, fixed 30 sweeps, no convergence claim",
        ),
        metrics=["nDCG@10", "Recall@10"],
        analysis=settings["analysis"],
        inference="mean seeds within user, paired user bootstrap, linear percentile two-sided Bonferroni 0.05/15",
        limitations="Conditional on limited candidate grids and seeds. Only 85 final users. No general ranking or convergence claim. Later additions on disclosed targets exploratory.",
        resources=dict(
            cpu=True,
            threads=1,
            concurrent_fits=1,
            session_hours_max=12,
            checked_bytes=8 * 2**30,
            disk_reserve_gib=4,
            ram_available_gib=3,
            on_interrupt="repeat incomplete operation",
        ),
        isolation="Windows AppContainer, no capabilities, one process Job Object, deny private reads and writes before fit",
        citation="Harper & Konstan (2015), The MovieLens Datasets: History and Context, doi:10.1145/2827872. GroupLens, research only, no redistribution.",
    )


def pin(path):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path))


def write_new(path, value):
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists():
        need(path.read_bytes() == raw, "NEW_RELEASE_ID_REQUIRED")
    else:
        with path.open("xb") as f:
            f.write(raw)


def main(log):
    p = protocol()
    path = SCIENCE / "A1_protocol.json"
    write_new(path, p)
    need(
        "PASS SELECTED CONTROLS" in log.read_text() and "STATUS=PASS EXIT=0" in log.read_text(),
        "MISSING_CONTROL",
    )
    paths = [
        CODE / n
        for n in (
            "full_study_release.py",
            "full_study_executor.py",
            "release_worker.py",
            "release_metrics.py",
            "release_runtime.py",
            "r01_sources.py",
            "ranking_core.py",
            "worker_guard.py",
            "windows_isolation.py",
            "study_metrics.py",
            "thesis.py",
            "final_evaluator.py",
            "boot.py",
            "ctr_full_block.py",
            "webapp.py",
            "wheels.json",
        )
    ]
    paths.extend(
        ROOT / n
        for n in (
            "scripts/check_r01_windows.py",
            "scripts/check_q10_windows.py",
            "scripts/fetch_data.py",
            "project/START_DECISIONS_20261229.md",
            "project/STUDY_PROPOSAL_ORIGINAL.json",
            "checked/scope.json",
        )
    )
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], check=True)
    evidence = [
        pin(log),
        pin(ROOT / "logs/close29_ml_population_20261229_040144_BDXfRE.log"),
        pin(ROOT / "project/RELEASE_A1_REVIEW.md"),
    ]
    manifest = dict(
        release_id=p["release_id"],
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        protocol=pin(path),
        cells=[[*p["block"], m] for m in p["methods"]],
        queue=selected_plan(p),
        code=[pin(f) for f in paths],
        checks=sorted(EVIDENCE_KINDS),
        evidence=evidence,
        native="REQUIRED_BEFORE_START",
    )
    target = SCIENCE / "A1.json"
    write_new(target, manifest)
    approval = CODE / "full_study_approval.py"
    approval.write_text(
        re.sub(r"SELECTED_SHA256 = .*", 'SELECTED_SHA256 = "' + sha(target) + '"', approval.read_text())
    )
    print(p["release_id"], sha(path), sha(target), len(manifest["queue"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
