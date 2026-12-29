"""Generate the owner-approved design layer. Missing model contracts cannot be registered."""

import csv
from copy import deepcopy
from study_inventory import ROOT, SCIENCE, read, sha, digest, compile_plan
from boot import need

ACTIVE = {
    "MostPopular": (),
    "ItemKNN": ("k",),
    "UserKNN": ("k",),
    "PureSVD": ("rank",),
    "EASE": ("reg",),
    "iALS": ("rank", "steps", "reg", "alpha"),
    "BPR-MF": ("rank", "steps", "reg", "lr"),
}
RULES = {
    "R01": ("window30", "user", "nDCG@10"),
    "R02": ("static_known", "user", "nDCG@10"),
    "R03": ("window30", "user", "nDCG@10"),
    "R04": ("window30", "user", "nDCG@10"),
    "R05": ("whole_user", "user", "nDCG@10"),
    "R06": ("whole_item", "item", "nDCG@10"),
    "R07": ("next_time_group", "user", "nDCG@10"),
    "R08": ("next_time_group", "user", "nDCG@10"),
    "R09": ("whole_session", "session", "MRR@20"),
    "R10": ("next_basket", "customer", "Recall@10"),
    "R11": ("half_basket", "customer", "Recall@10"),
    "R12": ("trajectory_prefix", "user", "nDCG@10"),
    "R13": ("static_links", "user", "feasibility_then_nDCG@10"),
    "R14": ("static_known", "user", "nDCG@10"),
    "R15": ("static_links", "user", "nDCG@10"),
    "R16": ("verified_time_only", "user", "nDCG@10"),
    "R17": ("shared_cut_exact_reviewerID", "warm_user", "nDCG@10"),
    "R18": ("static_links", "group", "nDCG@10"),
    "R19": ("dialogue_prefix", "dialogue", "Recall@10"),
    "R20": ("whole_impression", "user", "nDCG@10"),
    "R21": ("window30", "user", "nDCG@10"),
    "R22": ("official_five_tracks_by_title_presence", "playlist", "R-precision"),
    "R23": ("window30", "user", "nDCG@10"),
    "X01": ("static_links", "user", "RMSE"),
    "X02": ("static_links", "user", "RMSE"),
    "X03": ("static_links", "user", "RMSE"),
    "X04": ("static_links", "user", "RMSE"),
    "X05": ("archive", "impression", "LogLoss"),
    "X06": ("random_panel", "user", "MSE"),
    "X07": ("random_men_position_1", "logged_round", "DR"),
    "X08": ("separate_calibration_period", "episode", "cumulative_reward"),
}


def effective(method, params):
    result = deepcopy(params)
    if method in ACTIVE:
        result = {k: result[k] for k in ACTIVE[method]}
    if method == "RecVAE" and result["params"]["gamma"]:
        result["params"].pop("beta")
    if method == "DiffRec":
        p = result["params"]
        if not p["time-aware"]:
            p.pop("w_min")
            p.pop("w_max")
        if p["noise_schedule"] in ("cosine", "binomial"):
            p.pop("noise_min")
            p.pop("noise_max")
        result["inference"] = dict(initial_noise_steps=p["sampling_steps"], reverse_steps=p["steps"])
    if method == "LR":
        result.pop("rank")
    return result


def expand(draft):
    files = {
        "STUDY_PROPOSAL_ORIGINAL.json": "01cb452591ab96c42b6975388ca4dec1ef86c53b83fc75dbc7a1adea632eeb1f",
        "SCIENTIFIC_DECISIONS_REQUIRED.md": "70f40dfaff3b2f827ae4b6c3edf23abba824a89300abf061ac65201b383aca5e",
    }
    for f, pin in files.items():
        need(sha(ROOT / "project" / f) == pin, "ORIGINAL_DECISION_INPUT")
    original = read(ROOT / "project/STUDY_PROPOSAL_ORIGINAL.json")
    av = original["X05"]["AV"]["features"]
    need(av["categorical_columns"].pop(0) == 1, "HOUR_INDEX")
    av["ignored_columns"] = [1]
    need(original == draft, "UNAPPROVED_GRID_CHANGE")
    scope = read(ROOT / "checked/scope.json")
    need(draft["plan_sha256"] == digest(compile_plan(scope)), "DESIGN_PLAN")
    with (SCIENCE / "tasks.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))[1:]
    tasks = {r[0]: r for r in rows}
    need(set(RULES) == set(scope["blocks"]) == set(tasks), "TASK_RULES")
    methods = {r["method"]: r for r in read(SCIENCE / "methods.json")}
    populations = read(SCIENCE / "windows.json")
    blocks = {}
    for task, profile, method in ((r["task"], r["dataset"], r["method"]) for r in scope["cells"]):
        rule, unit, metric = RULES[task]
        if rule == "static_known" and profile != "LF":
            rule = "provider_test_inner_validation"
        if task == "X05":
            rule = "absolute_hour" if profile == "AV" else "row_position"
        block = blocks.setdefault(
            task + "/" + profile,
            dict(
                mask=rule,
                unit=unit,
                profile=scope["dataset_profiles"][profile],
                metrics=tasks[task][3],
                constraints=tasks[task][-2:],
                selection=dict(
                    metric=metric,
                    direction="min" if metric in {"RMSE", "MSE", "LogLoss"} else "max",
                    ties="first_registered",
                    validation_seed=17,
                ),
                methods={},
            ),
        )
        if task in ("R01", "R23", "R21"):
            block["windows"] = draft["R01"]["windows"][profile]
            block["reference_population"] = populations[profile]
            block["exclusions"] = ["nonpositive", "no_positive_history", "outside_catalog", "seen"]
        if task == "R02":
            block["partition"] = dict(
                unit="distinct (user,item)",
                order="ascending user,item",
                seed=17,
                provider_test=profile != "LF",
                training_fraction="8/9" if profile != "LF" else "8/10",
                provider_overlap="reject",
                alternative="unseen_provider_test requires review" if profile == "KL" else None,
            )
        if task == "R17":
            block["pairing"] = dict(
                key="reviewerID",
                ties="time, asin, source row number",
                positive="rating >= 4",
                warm="positive history in both",
                cold="positive source and no target history",
                negative_only="separate",
                exclude="seen pairs in both domains",
                provisional_cuts=[1393459200, 1399939200],
            )
        if task in ("R01", "R02"):
            source = draft["R01"]
        elif task == "R11":
            from r11_study import GRIDS

            source = {"grids": GRIDS, "final_seeds": {m: [17] for m in GRIDS}}
            block["split"] = (
                "ordered_basket_time"
                if profile != "IC"
                else "last labelled prior for validation, provider train as test"
            )
            block["aggregation"] = "equal customers; mean within customer"
        elif task == "X05":
            source = draft[task][profile]
        else:
            source = None
        cell = dict(source=methods[method]["code"], readiness="MODEL_CONTRACT_REQUIRED")
        if source:
            grid = source["grids"][method]
            projected = {k: effective(method, v) for k, v in grid.items()}
            need(len(set(map(digest, projected.values()))) == len(grid), "DUPLICATE_EFFECTIVE_CANDIDATE")
            cell.update(
                candidate_order=list(grid),
                grid_sha256=digest(list(grid.items())),
                effective=projected,
                final_seeds=source["final_seeds"] if task == "X05" else source["final_seeds"][method],
                readiness="CANDIDATES_ONLY",
            )
        block["methods"][method] = cell
    need(
        len(blocks) == 68
        and sum(len(b["methods"]) for b in blocks.values()) == 538
        and {m for b in blocks.values() for m in b["methods"]} == set(methods)
        and len(methods) == 122,
        "SCOPE",
    )
    for p in ("AV", "CR"):
        need(
            len(draft["X05"][p]["grids"]) == 9
            and set(draft["X05"][p]["grids"]) == set(blocks["X05/" + p]["methods"]),
            "X05_SCOPE",
        )
    return dict(
        **{**draft, "status": "DESIGN_APPROVED_INCOMPLETE"},
        decision_sha256=sha(ROOT / "project/DECISIONS_20261229.md"),
        inputs=files,
        scientific_registration=False,
        blocks=blocks,
        pinned_inputs={
            n: sha(ROOT / n)
            for n in (
                "checked/inputs.json",
                "project/RANKING_SOURCE_PINS.json",
                "MAG_REAL/scripts/full_sources.json",
                "MAG_REAL/scripts/wheels.json",
                "MAG_REAL/science/windows.json",
                "MAG_REAL/science/tasks.csv",
                "MAG_REAL/science/methods.json",
            )
        },
        limits=dict(
            cpu=True,
            trainings=1,
            session_seconds=43200,
            checked_bytes=8 * 2**30,
            warmups=100,
            repetitions=5,
            batch=1,
        ),
        design=dict(
            ordered_quantile="sorted[floor(n * p / 100)], ties right",
            seed=17,
            static="whole keys, PCG64",
            R11="floor(n/2) hidden, n>=2",
            R16="time proof mandatory",
            R17="shared warm only; cold separate without BPR",
            R19="first new movie mention by recommender; explicit acceptance separate",
            R21="ItemKNN top100, head ceil(20%), count desc then ID, unknown genre pairs unscored",
            R22="official evaluation only, exclude seeds, 500 distinct predictions",
            X07=dict(
                estimand="slot 1 clicks under fixed policy, no interference",
                primary="DR=pi.mu+mean(pi[a]/p*(y-mu[a]))",
                interval="conditional iid normal 95% round influence values",
                diagnostics=["IPW", "SNIPW", "ESS"],
            ),
            X08=dict(
                gamma=0.99,
                horizon=50,
                starts=1000,
                reward="click",
                response="pinned KRMBUserResponse",
                action="softmax then inverse-CDF sample, sorted full past IDs",
                transition="append (item,click), drop oldest",
                evaluation="same scenario seeds across policies, disjoint training/selection/test",
                calibration="later period, Brier below past mean, ECE and coverage limits required before fitting",
            ),
        ),
    )
