"""Generate the three disjoint A3 queues exclusively from the approved grid and input records."""

import json, subprocess, sys
from register_selected import (
    ROOT,
    SCIENCE,
    CODE,
    read,
    sha,
    need,
    digest,
    compile_plan,
    selected_plan,
    EVIDENCE_KINDS,
    pin,
    write_new,
)

ML = ROOT / "logs/close29_ml_population_20261229_040144_BDXfRE.log"
OR = ROOT / "logs/close29_or_population_20261229_040234_poNk8f.log"
BASE = ("MostPopular", "ItemKNN", "iALS", "EASE")
GRAPH = ("ItemKNN-BM25", "AsymKNN", "P3α", "RP3β")
EXTRAS = ("Random", *GRAPH, "BPR-MF")
EDITIONS = {
    "A3": ("ML20", (*BASE, "PureSVD", "Random", *GRAPH[:2])),
    "A3B": ("ML1", ("UserKNN", "PureSVD", *EXTRAS)),
    "A3C": ("OR", EXTRAS),
}
LENGTHS = {"A3": 38, "A3B": 39, "A3C": 29}


def protocol(edition):
    profile, names = EDITIONS[edition]
    src = ROOT / "project/STUDY_PROPOSAL_ORIGINAL.json"
    need(sha(src) == "01cb452591ab96c42b6975388ca4dec1ef86c53b83fc75dbc7a1adea632eeb1f", "APPROVED_DESIGN")
    proposal = read(ROOT / "project/STUDY_PROPOSAL.json")
    original = read(src)
    target = compile_plan(read(ROOT / "checked/scope.json"))
    settings = original["R01"]
    need(proposal["R01"] == settings and digest(target) == original["plan_sha256"], "R01_DRIFT")
    methods = {}
    for m in names:
        cell = proposal["blocks"]["R01/" + profile]["methods"][m]
        grid = settings["grids"][m]
        need(
            list(grid) == cell["candidate_order"] == list(cell["effective"])
            and settings["final_seeds"][m] == cell["final_seeds"]
            and settings["validation_seeds"][m] == 17
            and all(
                all(grid[c][k] == v for k, v in params.items()) for c, params in cell["effective"].items()
            )
            and len({digest(v) for v in cell["effective"].values()}) == len(grid)
            and ["test", "R01", profile, m] in target,
            "GRID",
        )
        methods[m] = {k: cell[k] for k in ("candidate_order", "effective", "final_seeds", "grid_sha256")}
    source = read(SCIENCE / "windows.json")[profile]
    pins = read(ROOT / "project/RANKING_SOURCE_PINS.json")["R01"][profile]
    windows = settings["windows"][profile]
    records = (OR if profile == "OR" else ML).read_text().splitlines()
    (counts,) = (json.loads(s) for s in records if s.startswith("{") and json.loads(s)["profile"] == profile)
    registry = read(ROOT / "checked/inputs.json")
    meta = registry["files"][profile + ".zip"]
    need(
        counts["source"] == source["sha256"] == meta["sha"]
        and counts["rows"] == source["rows"] == sum(pins["counts"])
        and pins["binding"] == digest([source, profile, windows, sha(CODE / "r01_sources.py")]),
        "SOURCE_BINDING",
    )
    coverage = {}
    for i, k in enumerate(("validation", "test"), 1):
        row = counts[k]
        need(
            not row["record_differences"]
            and row["eligible"] == source[k]["eligible"]
            and row["positive_events"] + row["nonpositive"] == pins["counts"][i],
            "DOMAIN",
        )
        coverage[k] = dict(
            train_users=row["train_users"],
            catalog=row["catalog"],
            events=pins["counts"][i],
            pairs=row["pairs"],
            eligible_users=row["eligible"],
            eligible_targets=row["unique_eligible_targets"],
            excluded=row["excluded_in_order"],
        )
        if profile != "OR":
            coverage[k]["excluded"]["nonpositive"] = row["nonpositive"]
    p = read(SCIENCE / ("A2_protocol.json" if profile == "OR" else "A1_protocol.json"))
    need(
        p["decision"] == sha(ROOT / "project/START_DECISIONS_20261229.md")
        and p["analysis"] == settings["analysis"],
        "POLICY",
    )
    algorithms = dict(p["algorithms"], **read(SCIENCE / "A2_protocol.json")["algorithms"])
    algorithms.update(
        {
            "BPR-MF": "PCG64 Gaussian factors, shuffled positives, uniform nonpositive item by rejection, pairwise logistic SGD, fixed sweeps",
            "Random": "PCG64 uniform in canonical row-major order per seed",
            "ItemKNN-BM25": "binary BM25 weighting then cosine, top k per source, X W",
            "AsymKNN": "cooccurrence / (source degree^alpha * target degree^(1-alpha)), top k per source, X W",
            "P3α": "item-user and user-item probabilities to alpha, no diagonal, all paths",
            "RP3β": "P3alpha with target item degree penalty beta",
        }
    )
    if profile != "OR":
        p.update(
            license="GroupLens research only, attribution, no redistribution or commercial use",
            dataset="MovieLens 20M" if profile == "ML20" else "MovieLens 1M",
        )
    if edition == "A3":
        algorithms["EASE"] += " via exact disk Cholesky, no pruning, no catalog reduction"
    else:
        p["analysis"] = dict(baseline=None, contrasts=[])
        p["inference"] = "Descriptive only. Previously disclosed test. No new confirmatory contrast."
    p.update(
        release_id=f"MAG-{edition}-R01-{profile}-20261230",
        edition=edition,
        block=["R01", profile],
        source=source,
        source_url=meta["url"],
        pins=pins,
        coverage=coverage,
        windows=windows,
        methods=methods,
        algorithms={m: algorithms[m] for m in methods},
        exploratory=[m for m in methods if m not in BASE],
        limitations="Conditional on windows, selection grids, fixed budgets and seeds. No general ranking or convergence claim. "
        + (
            "Only the three original contrasts vs MostPopular are confirmatory."
            if edition == "A3"
            else "All comparisons on this disclosed test are exploratory."
        ),
    )
    need(len(selected_plan(p)) == LENGTHS[edition], "QUEUE_LENGTH")
    return p


def publish(logs):
    old = read(SCIENCE / "A2.json")
    paths = [ROOT / r["path"] for r in old["code"]] + [
        CODE / name
        for name in (
            "movies_metrics.py",
            "ease_disk.py",
            "r01_native_adapters.py",
            "r01_graph_adapters.py",
            "a3_ranking.py",
        )
    ]
    paths.extend([SCIENCE / "A2_completed.json", ROOT / "project/RANKING_SOURCE_PINS.json"])
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], check=True)
    subprocess.run(["git", "ls-files", "--error-unmatch", *paths], check=True, stdout=subprocess.DEVNULL)
    need(len(logs) == 2, "EVIDENCE")
    for path, marker in zip(logs, ["PASS A3 SOURCE", "PASS A3 CHAINS"]):
        text = path.read_text()
        need(marker in text and "STATUS=PASS EXIT=0" in text, "EVIDENCE_FAILED")
    used = {tuple(c) for name in ("A1", "A2") for c in read(SCIENCE / (name + ".json"))["cells"]}
    anchors = {}
    for edition in EDITIONS:
        p = protocol(edition)
        proto = SCIENCE / (edition + "_protocol.json")
        write_new(proto, p)
        cells = [[*p["block"], m] for m in p["methods"]]
        need(not used.intersection(map(tuple, cells)), "REPEATED_CELL")
        used.update(map(tuple, cells))
        manifest = dict(
            release_id=p["release_id"],
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            protocol=pin(proto),
            cells=cells,
            queue=selected_plan(p),
            code=list(map(pin, paths)),
            checks=sorted(EVIDENCE_KINDS),
            evidence=list(map(pin, [*logs, ML, OR, ROOT / "project/RELEASE_A3_REVIEW.md"])),
            native="REQUIRED_BEFORE_START",
        )
        path = SCIENCE / (edition + ".json")
        write_new(path, manifest)
        anchors[edition] = pin(path)
        print(edition, sha(proto), sha(path), cells, len(manifest["queue"]))
    approval = CODE / "full_study_approval.py"
    approval.write_text(
        approval.read_text().split("# Scoped admission")[0]
        + "# Scoped admission. Only the pinned A3 series can run.\nEDITIONS = "
        + json.dumps(anchors, indent=4)
        + '\nSELECTED_PATH = EDITIONS["A3"]["path"]\nSELECTED_SHA256 = EDITIONS["A3"]["sha256"]\n'
    )


if __name__ == "__main__":
    publish([ROOT / arg for arg in sys.argv[1:]])
