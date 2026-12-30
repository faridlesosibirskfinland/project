"""Reconcile the four scope registries and trace candidate implementations. No admission."""

import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "MAG_REAL/scripts"
SCIENCE = CODE.parent / "science"
sys.path[:0] = [str(CODE), str(ROOT / "MAG_Handoff/app")]
from thesis import compile_plan, digest
from full_study_executor import EVIDENCE_KINDS
from r01_block import CORE_PARAMS, CORE_METHODS, LIBRARY_METHODS, SUPPORTED_METHODS
from r01_library_contract import COMMON, MODEL_PARAMETERS
import r01_adapters


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(rows, dataset="dataset"):
    result = {(r["task"], r[dataset], r["method"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("DUPLICATE_KEY")
    return result


def build():
    scope = read(ROOT / "checked/scope.json")
    plan = compile_plan(scope)
    cells = index(scope["cells"])
    methods = {r["method"]: r for r in read(SCIENCE / "methods.json")}
    stage = index(read(SCIENCE / "stage.json")["cells"])
    historic = index(read(SCIENCE / "contracts538.json"), "profile")
    inputs = read(ROOT / "checked/inputs.json")
    full = read(CODE / "full_sources.json")
    extra = read(CODE / "names.json")
    from full_study_release import BLOCK_FACTORIES

    with (SCIENCE / "cells.csv").open(encoding="utf-8-sig") as stream:
        table = index(list(csv.DictReader(stream)))
    if not (
        cells.keys() == stage.keys() == table.keys() == historic.keys()
        and set(methods) == {m for _, _, m in cells}
        and len(scope["blocks"]) == 31
        and len(scope["dataset_profiles"]) == 41
    ):
        raise ValueError("REGISTRY_MISMATCH")
    records, blocks, implementations = [], {}, {}
    for key in cells:
        t, p, m = key
        task, spec = scope["blocks"][t], methods[m]
        if (
            table[key]["metrics"] != task["metrics"]
            or p not in task["datasets"]
            or m not in task["controls"] + task["challengers"]
        ):
            raise ValueError(key)
        block = t + "/" + p
        blocks[block] = dict(
            input=scope["dataset_profiles"][p],
            metrics=task["metrics"],
            constraints=task["conditions"],
            source=full.get(p) or {n: inputs["files"][n] for n in inputs["profiles"].get(p, [])},
            additional_files=extra.get(p, []),
            registration="REQUIRED",
        )
        source = spec["code"].split("#")[0]
        files = [source] if (ROOT / source).is_file() else []
        factory, params, recovery = None, None, None
        defect = spec["check"]
        if t in ("R01", "R02"):
            if m not in SUPPORTED_METHODS:
                raise ValueError(key)
            factory = t.lower() + "-v1"
            files = [
                "MAG_REAL/scripts/" + n
                for n in (
                    "r01_registered_block.py",
                    "r01_block.py",
                    "executor_core.py",
                    "r01_sql_metrics.py",
                    "r01_worker.py",
                    "worker_guard.py",
                    "windows_isolation.py",
                    "r01_sources.py",
                    "final_evaluator.py",
                )
            ]
            if t == "R02":
                files.extend(["MAG_REAL/scripts/r02_sources.py", "MAG_REAL/scripts/study_masks.py"])
            if m in CORE_METHODS:
                if m == "EASE":
                    files.append("MAG_REAL/scripts/ease_disk.py")
                params = sorted(CORE_PARAMS)
                files.append("MAG_REAL/scripts/ranking_core.py")
            elif m in LIBRARY_METHODS:
                params = dict(
                    epochs="int", batch="int", gpu="bool", params=sorted(COMMON | MODEL_PARAMETERS[m])
                )
                files.extend(
                    "MAG_REAL/scripts/" + n
                    for n in ("r01_library_contract.py", "library_engine.py", "library_catalog.py")
                )
            else:
                params = sorted(r01_adapters._module(m).PARAMETERS[m])
                files.extend("MAG_REAL/scripts/" + n for n in r01_adapters.source_files(m))
            recovery = "completed trials / sealed predictions"
        elif t == "X07":
            from x07_study import FIELDS

            factory = "x07-v1"
            params = [FIELDS[m]] if FIELDS[m] else []
            files = [
                "MAG_REAL/scripts/" + n
                for n in (
                    "x07_study.py",
                    "policy_worker.py",
                    "bandit_core.py",
                    "ctr_study.py",
                    "worker_guard.py",
                    "windows_isolation.py",
                    "final_evaluator.py",
                )
            ]
            recovery = "repeat incomplete operation, seal frozen distributions"
        elif t == "R21":
            factory = "r21-v1"
            params = [] if m == "OriginalOrder" else ["weight"]
            files = [
                "MAG_REAL/scripts/" + n
                for n in (
                    "r21_study.py",
                    "rerank_worker.py",
                    "ranking_core.py",
                    "r01_registered_block.py",
                    "r01_sql_metrics.py",
                    "ctr_study.py",
                    "worker_guard.py",
                    "windows_isolation.py",
                    "final_evaluator.py",
                )
            ]
            recovery = "completed prediction file per candidate, otherwise repeat fit"
        elif t == "R11":
            from r11_study import GRIDS

            factory = "r11-v1"
            params = sorted(next(iter(GRIDS[m].values())))
            files = [
                "MAG_REAL/scripts/" + n
                for n in (
                    "r11_study.py",
                    "basket_worker.py",
                    "r01_sources.py",
                    "study_masks.py",
                    "ctr_study.py",
                    "worker_guard.py",
                    "windows_isolation.py",
                    "final_evaluator.py",
                )
            ]
            recovery = "completed prediction file per candidate, otherwise repeat fit"
        elif t == "X05" and (CODE / "ctr_study.py").exists():
            from ctr_study import PARAMETERS

            factory = "x05-v1"
            params = sorted(PARAMETERS[m])
            files = [
                "MAG_REAL/scripts/" + n
                for n in (
                    "ctr_full_block.py",
                    "ctr_study.py",
                    "ctr_worker.py",
                    "ctr_step.py",
                    "heldout.py",
                    "worker_guard.py",
                    "windows_isolation.py",
                    "final_evaluator.py",
                )
            ]
            recovery = (
                "raw shards / completed predictions"
                if m in ("LightGBM", "PriorCTR")
                else "raw shards / SGD weights and shard position / predictions"
            )
        elif t == "R10" and m in {"MostPopular", "PersonalFreq", "LastBasket","ItemKNN"}:
            files.extend(["MAG_REAL/scripts/r10_history.py", "MAG_REAL/scripts/r10_evaluation.py","MAG_REAL/scripts/r10_order_stream.py","MAG_REAL/scripts/r11_study.py"])
        elif t == "R17" and m in {"BPR-MF", "MostPopular", "CoNet"}:
            files.extend(["MAG_REAL/scripts/r17_inputs.py", "MAG_REAL/scripts/r17_ranking.py"])
            if m == "CoNet":
                files.extend(["MAG_REAL/scripts/conet_core.py", "MAG_REAL/scripts/conet_schedule.py"])
            else:
                files.append("MAG_REAL/scripts/ranking_core.py")
        elif t == "X08":
            files.extend(
                "MAG_REAL/scripts/" + n
                for n in (
                    "x08_response.py",
                    "policy_core.py",
                    "kuai_trace.py",
                    "online_ddpg.py",
                    "policy_evaluation.py",
                )
            )
        elif t in ("R19", "R23"):
            files.append("MAG_REAL/scripts/query_contracts.py")
        if t in ("R01", "R23") and m in {
            "MostPopular",
            "ItemKNN",
            "BPR-MF",
            "iALS",
            "EASE",
            "LightGCN",
            "MultiVAE",
            "UserKNN",
            "PureSVD",
            "Random",
            "RecentPop",
            "ItemKNN-BM25",
            "AsymKNN",
            "P3α",
            "RP3β",
        }:
            files.append("MAG_REAL/scripts/catalog_queries.py")
        if factory and factory not in BLOCK_FACTORIES:
            raise ValueError("UNBOUND_FACTORY")
        impl = (
            (factory or ("historical/" + t if t in ("R10", "R17", "R19", "R23", "X08") else "historical")) + "/" + m
        )
        implementations[impl] = dict(
            files={f: sha(ROOT / f) for f in files},
            contract=params,
            historical=spec["code"],
            references=spec["references"],
            tier=spec["tier"],
        )
        records.append(
            dict(
                key=key,
                block=block,
                implementation=impl,
                factory=factory,
                validation="grid" if factory else None,
                predictions={
                    "R01": "catalog Top-K",
                    "R02": "static catalog Top-K",
                    "R21": "common ItemKNN Top100 to Top10",
                    "X07": "frozen action probabilities",
                    "R11": "masked basket Top-10",
                    "X05": "click probability",
                }.get(t),
                metrics=task["metrics"],
                leakage="OS review required",
                recovery=recovery,
                historical_evidence=stage[key]["component"],
                admission=spec["admission"],
                defect=defect,
                missing=["protocol", "qualification"] + ([] if factory else ["block"]),
            )
        )
    return dict(
        plan_sha256=digest(plan),
        operations=len(plan),
        evidence_required=sorted(EVIDENCE_KINDS),
        dependencies_sha256=sha(CODE / "wheels.json"),
        blocks=blocks,
        implementations=implementations,
        cells=records,
    )


if __name__ == "__main__":
    matrix = build()
    path = ROOT / "project/FULL_STUDY_MATRIX.json"
    payload = (json.dumps(matrix, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode()
    if sys.argv[1:] == ["--check"]:
        if path.read_bytes() != payload:
            raise SystemExit("STALE_MATRIX")
    else:
        path.write_bytes(payload)
    from collections import Counter

    print(matrix["plan_sha256"], matrix["operations"], len(matrix["blocks"]), len(matrix["cells"]))
    print(Counter(r["factory"] for r in matrix["cells"]), Counter(r["admission"] for r in matrix["cells"]))
