"""Register the unopened R01/OR profile from the owner's original grid, without fitting."""

import json, re, subprocess, sys
from register_selected import (
    SCIENCE,
    ROOT,
    CODE,
    pin,
    write_new,
    read,
    sha,
    need,
    digest,
    compile_plan,
    selected_plan,
    EVIDENCE_KINDS,
)

METHODS = ("MostPopular", "ItemKNN", "iALS", "EASE", "UserKNN", "PureSVD")
SCOPE_LOG = ROOT / "logs/close29_or_population_20261229_040234_poNk8f.log"


def protocol():
    source = ROOT / "project/STUDY_PROPOSAL_ORIGINAL.json"
    need(sha(source) == "01cb452591ab96c42b6975388ca4dec1ef86c53b83fc75dbc7a1adea632eeb1f", "APPROVED_DESIGN")
    original = read(source)
    proposal = read(ROOT / "project/STUDY_PROPOSAL.json")
    target = compile_plan(read(ROOT / "checked/scope.json"))
    settings = original["R01"]
    need(proposal["R01"] == settings and digest(target) == original["plan_sha256"], "R01_DRIFT")
    methods = {}
    for m in METHODS:
        cell = proposal["blocks"]["R01/OR"]["methods"][m]
        grid = settings["grids"][m]
        need(
            list(grid) == cell["candidate_order"]
            and settings["final_seeds"][m] == cell["final_seeds"]
            and settings["validation_seeds"][m] == 17
            and all(
                all(grid[c][k] == v for k, v in params.items()) for c, params in cell["effective"].items()
            )
            and len({digest(v) for v in cell["effective"].values()}) == len(grid)
            and ["test", "R01", "OR", m] in target,
            "OR_GRID",
        )
        methods[m] = {k: cell[k] for k in ("candidate_order", "effective", "final_seeds", "grid_sha256")}
    archive = read(SCIENCE / "windows.json")["OR"]
    pins = read(ROOT / "project/RANKING_SOURCE_PINS.json")["R01"]["OR"]
    counts = json.loads(next(s for s in SCOPE_LOG.read_text().splitlines() if s.startswith("{")))
    need(
        counts["source"] == archive["sha256"]
        and counts["rows"] == archive["rows"] == sum(pins["counts"]) == 802632,
        "OR_COUNTS",
    )
    coverage = {}
    for k in ("validation", "test"):
        row = counts[k]
        need(not row["record_differences"] and row["catalog"] <= 14654, "OR_DOMAIN")
        coverage[k] = dict(
            train_users=row["train_users"],
            catalog=row["catalog"],
            events=row["positive_events"],
            pairs=row["pairs"],
            eligible_users=row["eligible"],
            eligible_targets=row["unique_eligible_targets"],
            excluded=row["excluded_in_order"],
        )
    registry = read(ROOT / "checked/inputs.json")
    need(registry["files"]["OR.zip"]["sha"] == archive["sha256"], "OR_SOURCE")
    # Only import common definitions, never ML1 measurements or its selected configurations.
    base = read(SCIENCE / "A1_protocol.json")
    need(
        base["analysis"] == settings["analysis"]
        and base["decision"] == sha(ROOT / "project/START_DECISIONS_20261229.md"),
        "R01_POLICY",
    )
    return dict(
        status="REGISTERED",
        release_id="MAG-A2-R01-OR-20261229",
        block=["R01", "OR"],
        dataset="Online Retail II",
        source=archive,
        source_url=registry["files"]["OR.zip"]["url"],
        xlsx_sha256=registry["repack"]["OR.zip"]["online_retail_II.xlsx"]["sha"],
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        citation="Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. CC BY 4.0. Filtered purchases and binary interaction matrices.",
        coverage=coverage,
        pins=pins,
        target_sha256=digest(target),
        decision=base["decision"],
        windows=settings["windows"]["OR"],
        unit="Excel 1900 local wall time as recorded, round((serial-25569)*86400), [cut,end). Train strictly before cut.",
        history="Both sheets, numeric invoice, known positive integer customer, stock code starting with a digit, quantity and price positive. One binary edge per distinct past customer and stock code. No retroactive cancellation.",
        queries="Rank all customers with history over the full historical catalog. Exclude all seen items. Exact string IDs in ascending order for ties. Distinct new positive pairs in the window, users with at least one such target only.",
        methods=methods,
        selection=base["selection"],
        algorithms=dict(
            base["algorithms"],
            UserKNN="binary user cosine, k nearest other users by similarity then canonical ID, sum similarity of buyers",
            PureSVD="unscaled binary matrix, SciPy svds ARPACK with seeded normal starting vector, rank-r right subspace projection",
        ),
        metrics=base["metrics"],
        analysis=settings["analysis"],
        inference=base["inference"],
        exploratory=["UserKNN", "PureSVD"],
        limitations="Conditional on candidate grids and seeds. 1348 eligible final customers. Repeated purchases excluded. No convergence or general superiority claim. UserKNN and PureSVD exploratory. Later OR comparisons exploratory.",
        resources=base["resources"],
        isolation=base["isolation"],
    )


def publish(logs):
    p = protocol()
    proto = SCIENCE / "A2_protocol.json"
    write_new(proto, p)
    old = read(SCIENCE / "A1_win203.json")
    paths = [ROOT / r["path"] for r in old["code"]] + [
        CODE / "retail_metrics.py",
        CODE / "completed_release.py",
        ROOT / "checked/inputs.json",
        SCIENCE / "A1_completed.json",
        CODE.parent / "web/thesis.js",
        CODE.parent / "web/thesis.html",
    ]
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], check=True)
    subprocess.run(["git", "ls-files", "--error-unmatch", *paths], check=True, stdout=subprocess.DEVNULL)
    need(len(logs) == 2, "CONTROL_LOGS")
    for path, marker in zip(logs, ["PASS A2 CHAIN", "PASS OR SOURCE"]):
        text = path.read_text()
        need(marker in text and "STATUS=PASS EXIT=0" in text, "CHECK_A2")
    plan = selected_plan(p)
    need(len(plan) == 29, "A2_LENGTH")
    record = dict(
        release_id=p["release_id"],
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        protocol=pin(proto),
        cells=[[*p["block"], m] for m in p["methods"]],
        queue=plan,
        code=list(map(pin, paths)),
        checks=sorted(EVIDENCE_KINDS),
        evidence=list(map(pin, [*logs, SCOPE_LOG, ROOT / "project/RELEASE_A2_REVIEW.md"])),
        native="REQUIRED_BEFORE_START",
    )
    target = SCIENCE / "A2.json"
    write_new(target, record)
    approval = CODE / "full_study_approval.py"
    text = re.sub("SELECTED_PATH = .*", 'SELECTED_PATH = "MAG_REAL/science/A2.json"', approval.read_text())
    approval.write_text(re.sub("SELECTED_SHA256 = .*", 'SELECTED_SHA256 = "' + sha(target) + '"', text))
    print(record["release_id"], sha(proto), sha(target), record["cells"], len(plan))


if __name__ == "__main__":
    publish([ROOT / arg for arg in sys.argv[1:]])
