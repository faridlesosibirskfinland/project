"""Load a reviewed full scientific release through explicit, bundled factories.

A local configuration or an HTTP command cannot approve a scientific release.
The immutable manifest hash is set only by a separately reviewed code release.
No diagnostic implementation or pilot result is substituted for missing work.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from full_study_approval import REVIEWED_RELEASE_SHA256


RELEASE_RELATIVE_PATH = "MAG_REAL/science/full_study_release.json"
SCOPE = dict(methods=122, cells=538, blocks=68, operations=1214)
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class ReleaseBlocked(RuntimeError):
    def __init__(self, code, details=None):
        super().__init__(code)
        self.code = code
        self.details = details or {}


def require(value, code, details=None):
    if not value:
        raise ReleaseBlocked(code, details)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source(root, record, *, maximum=16 * 1024**2):
    require(type(record) is dict and set(record) == {"path", "sha256"}, "RELEASE_ARTIFACT_RECORD")
    relative = record["path"]
    require(
        type(relative) is str
        and relative
        and not Path(relative).is_absolute()
        and "\\" not in relative
        and ":" not in relative
        and ".." not in Path(relative).parts,
        "RELEASE_ARTIFACT_PATH",
    )
    require(type(record["sha256"]) is str and HEX64.fullmatch(record["sha256"]), "RELEASE_ARTIFACT_SHA256")
    path = root / relative
    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(root)
        and all(not parent.is_symlink() for parent in path.parents if parent != root.parent),
        "RELEASE_ARTIFACT_UNAVAILABLE",
        {"path": relative},
    )
    require(path.stat().st_size <= maximum, "RELEASE_ARTIFACT_TOO_LARGE", {"path": relative})
    raw = path.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == record["sha256"], "RELEASE_ARTIFACT_CHANGED", {"path": relative}
    )
    return raw


def code_signature(plan, protocol_sha256, code_pins, blocks, cell_grids):
    # Do not include the release file's own hash: evidence refers to this value.
    return digest(
        dict(
            plan=digest(plan),
            protocol=protocol_sha256,
            code_pins=code_pins,
            blocks=blocks,
            cell_grids=cell_grids,
        )
    )


def r01_factory(root, state, spec, *, plan, signature, history_path):
    from full_study_executor import build_registered_r01

    return build_registered_r01(root, state, spec, plan=plan, signature=signature, history_path=history_path)


def r02_factory(root, state, spec, *, plan, signature, history_path):
    from full_study_executor import build_registered_r01

    return build_registered_r01(
        root, state, spec, plan=plan, signature=signature, history_path=history_path, task="R02"
    )


def r11_factory(root, state, spec, *, plan, signature, history_path):
    from r11_study import BasketStudy

    return BasketStudy(root, state, spec, signature)


def x07_factory(root, state, spec, *, plan, signature, history_path):
    from x07_study import BanditStudy

    return BanditStudy(root, state, spec, signature)


def r21_factory(root, state, spec, *, plan, signature, history_path):
    from r21_study import RerankStudy

    return RerankStudy(root, state, spec, signature)


def x05_factory(root, state, spec, *, plan, signature, history_path):
    from ctr_study import CTRStudy

    return CTRStudy(state, spec, signature)


def evaluator_factory(*args, **kwargs):
    from final_evaluator import factory

    return factory(*args, **kwargs)


def block_report_factory(spec, *, plan):
    require(
        type(spec) is dict and spec == {"grouping": "task_profile", "global_method_ranking": False},
        "REPORT_SPECIFICATION",
    )
    block_keys = [job[1:] for job in plan if job[0] == "analysis"]

    def report(values, stop):
        require(type(values) is list and len(values) == len(block_keys) == 68, "REPORT_BLOCKS_INCOMPLETE")
        records = []
        for key, value in zip(block_keys, values):
            if stop():
                raise InterruptedError()
            require(type(value) is dict and value, "REPORT_EMPTY_ANALYSIS", {"key": key})
            records.append(dict(key=list(key), sha256=digest(value), analysis=deepcopy(value)))
        return dict(
            schema=1,
            purpose="FULL_SCIENTIFIC_BLOCK_REPORT",
            scope=dict(SCOPE),
            plan_sha256=digest(plan),
            grouping="task_profile",
            global_method_ranking=False,
            blocks=records,
        )

    return report


# These names resolve only to reviewed Python code bundled with the application.
# An absent evaluator is a blocking fact; a same-process callback is not isolation.
BLOCK_FACTORIES = {
    "r01-v1": r01_factory,
    "r02-v1": r02_factory,
    "r11-v1": r11_factory,
    "r21-v1": r21_factory,
    "x07-v1": x07_factory,
    "x05-v1": x05_factory,
}
ISOLATED_EVALUATOR_FACTORIES = {"restricted-pipes-v1": evaluator_factory}
REPORT_FACTORIES = {"per-block-v1": block_report_factory}


def _load(root, state, plan, full_inputs):
    root, state = Path(root).resolve(), Path(state).resolve()
    require(state.is_relative_to(root) and state.is_dir(), "RELEASE_STATE_DIRECTORY")
    require(
        REVIEWED_RELEASE_SHA256 is not None,
        "SCIENTIFIC_RELEASE_NOT_REVIEWED",
        {
            "scope": SCOPE,
            "action": "COMPLETE_AND_REVIEW_FULL_SCIENTIFIC_RELEASE",
            "pilot_required": False,
        },
    )
    require(
        type(REVIEWED_RELEASE_SHA256) is str and HEX64.fullmatch(REVIEWED_RELEASE_SHA256),
        "REVIEWED_RELEASE_ANCHOR_INVALID",
    )
    raw = source(root, dict(path=RELEASE_RELATIVE_PATH, sha256=REVIEWED_RELEASE_SHA256))
    spec = json.loads(raw.decode("utf-8"))
    fields = {
        "schema",
        "scope",
        "plan_sha256",
        "protocol",
        "code_pins",
        "blocks",
        "cell_grids",
        "evidence",
        "evaluator",
        "report",
    }
    require(
        type(spec) is dict
        and set(spec) == fields
        and type(spec["schema"]) is int
        and spec["schema"] == 1
        and canonical(spec["scope"]) == canonical(SCOPE),
        "RELEASE_SCHEMA",
    )
    keys = [tuple(job[1:]) for job in plan if job[0] == "test"]
    blocks = [tuple(job[1:]) for job in plan if job[0] == "split"]
    require(
        len(plan) == 1214
        and len(set(keys)) == len(keys) == 538
        and len({key[2] for key in keys}) == 122
        and len(set(blocks)) == len(blocks) == 68
        and spec["plan_sha256"] == digest(plan),
        "RELEASE_PLAN_CHANGED",
    )
    protocol = json.loads(source(root, spec["protocol"]).decode("utf-8"))
    require(
        type(protocol) is dict
        and protocol.get("status") == "REGISTERED"
        and protocol.get("plan_sha256") == digest(plan),
        "SCIENTIFIC_PROTOCOL_NOT_REGISTERED",
    )
    pins = spec["code_pins"]
    required_code = {
        "MAG_REAL/scripts/decision_guard.py",
        "MAG_REAL/scripts/r01_sources.py",
        "MAG_REAL/scripts/ctr_study.py",
        "MAG_REAL/scripts/ctr_worker.py",
        "MAG_REAL/scripts/ctr_full_block.py",
        "MAG_REAL/scripts/worker_guard.py",
        "MAG_REAL/scripts/windows_isolation.py",
        "MAG_REAL/scripts/final_evaluator.py",
        "MAG_REAL/scripts/r01_worker.py",
        "MAG_REAL/scripts/full_study_release.py",
        "MAG_REAL/scripts/full_study_executor.py",
        "MAG_REAL/scripts/thesis.py",
        "MAG_REAL/scripts/r01_block.py",
        "MAG_REAL/scripts/executor_core.py",
        "MAG_REAL/scripts/ranking_core.py",
        "MAG_REAL/scripts/ease_disk.py",
        "MAG_REAL/scripts/x07_study.py",
        "MAG_REAL/scripts/policy_worker.py",
        "MAG_REAL/scripts/bandit_core.py",
        "MAG_REAL/scripts/r21_study.py",
        "MAG_REAL/scripts/rerank_worker.py",
        "MAG_REAL/scripts/r11_study.py",
        "MAG_REAL/scripts/basket_worker.py",
        "MAG_REAL/scripts/r02_sources.py",
        "MAG_REAL/scripts/study_masks.py",
        "MAG_REAL/scripts/validation_core.py",
        "MAG_REAL/scripts/outcome_core.py",
        "MAG_REAL/scripts/study_metrics.py",
        "MAG_REAL/scripts/r01_native_adapters.py",
        "MAG_REAL/scripts/r01_adapters.py",
        "MAG_REAL/scripts/r01_graph_adapters.py",
        "MAG_REAL/scripts/r01_cluster_adapters.py",
        "MAG_REAL/scripts/r01_temporal_adapters.py",
        "MAG_REAL/scripts/r01_neural_adapters.py",
        "MAG_REAL/scripts/r01_two_tower.py",
        "MAG_REAL/scripts/r01_sgl.py",
        "MAG_REAL/scripts/r01_irgan.py",
        "MAG_REAL/scripts/r01_event_store.py",
        "MAG_REAL/scripts/r01_sql_metrics.py",
        "MAG_REAL/scripts/r01_registered_block.py",
        "MAG_REAL/scripts/library_catalog.py",
        "MAG_REAL/scripts/library_engine.py",
        "MAG_REAL/scripts/r01_library_contract.py",
        "MAG_REAL/scripts/heldout.py",
        "MAG_REAL/scripts/full_core.py",
        "MAG_REAL/scripts/preflight_core.py",
        "MAG_REAL/scripts/boot.py",
    }
    require(type(pins) is dict and required_code <= set(pins), "RELEASE_CODE_PINS_INCOMPLETE")
    require("MAG_REAL/scripts/full_study_approval.py" not in pins, "APPROVAL_ANCHOR_IS_SEPARATE")
    for path, sha256 in pins.items():
        source(root, dict(path=path, sha256=sha256))

    def unique(rows, length, kind):
        require(type(rows) is list, kind)
        result = {}
        for row in rows:
            require(
                type(row) is dict
                and type(row.get("key")) is list
                and len(row["key"]) == length
                and all(type(x) is str for x in row["key"]),
                kind,
            )
            key = tuple(row["key"])
            require(key not in result, kind + "_DUPLICATE")
            result[key] = row
        return result

    block_rows = unique(spec["blocks"], 2, "RELEASE_BLOCKS")
    grid_rows = unique(spec["cell_grids"], 3, "RELEASE_GRIDS")
    evidence = unique(spec["evidence"], 3, "RELEASE_EVIDENCE")
    require(
        set(block_rows) == set(blocks) and set(grid_rows) == set(evidence) == set(keys),
        "RELEASE_SCOPE_INCOMPLETE",
    )
    missing = []
    for key, row in block_rows.items():
        require(
            set(row) == {"key", "factory", "spec"} and type(row["factory"]) is str, "RELEASE_BLOCK_SCHEMA"
        )
        if row["factory"] not in BLOCK_FACTORIES:
            missing.append(dict(key=list(key), factory=row["factory"]))
    require(not missing, "SCIENTIFIC_BLOCK_ADAPTERS_MISSING", {"blocks": missing})
    evaluator = spec["evaluator"]
    require(type(evaluator) is dict and set(evaluator) == {"factory", "spec"}, "EVALUATOR_SCHEMA")
    require(
        evaluator["factory"] in ISOLATED_EVALUATOR_FACTORIES,
        "INDEPENDENT_EVALUATOR_NOT_REGISTERED",
        {"factory": evaluator["factory"]},
    )
    report = spec["report"]
    require(
        type(report) is dict and set(report) == {"factory", "spec"} and report["factory"] in REPORT_FACTORIES,
        "REPORT_FACTORY_NOT_REGISTERED",
    )
    cell_grids = {}
    for key, row in grid_rows.items():
        require(
            set(row) == {"key", "configs"} and type(row["configs"]) is list and row["configs"],
            "RELEASE_GRID_SCHEMA",
        )
        grid = {}
        for item in row["configs"]:
            require(
                type(item) is dict
                and set(item) == {"id", "params"}
                and type(item["id"]) is str
                and item["id"]
                and item["id"] not in grid
                and type(item["params"]) is dict,
                "RELEASE_CONFIGURATION_SCHEMA",
            )
            grid[item["id"]] = deepcopy(item["params"])
        cell_grids[key] = grid
    if any(
        row["factory"] in {"r01-v1", "r02-v1", "r11-v1", "r21-v1", "x05-v1", "x07-v1"}
        for row in block_rows.values()
    ):
        from decision_guard import verify_design, verify_ranking_sources

        try:
            verify_design(root, plan, block_rows, cell_grids, protocol)
            verify_ranking_sources(root, block_rows)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
            raise ReleaseBlocked("APPROVED_DESIGN_MISMATCH") from error
    signature = code_signature(plan, spec["protocol"]["sha256"], pins, spec["blocks"], spec["cell_grids"])
    bound = {
        key: BLOCK_FACTORIES[row["factory"]](
            root,
            state,
            deepcopy(row["spec"]),
            plan=plan,
            signature=signature,
            history_path=state / "thesis.sqlite3",
        )
        for key, row in block_rows.items()
    }
    for key, block in bound.items():
        name = block_rows[key]["factory"]
        if name in ("r01-v1", "r02-v1", "r11-v1", "r21-v1", "x07-v1", "x05-v1"):
            require(key == (name[:3].upper(), block.profile), "BLOCK_PROFILE_MISMATCH")
            expected = {k[2]: list(grid.items()) for k, grid in cell_grids.items() if k[:2] == key}
            require({m: list(g.items()) for m, g in block.grids.items()} == expected, "BLOCK_GRID_MISMATCH")
            if name == "x07-v1":
                require(
                    block.pin
                    == json.loads((root / "checked/inputs.json").read_text(encoding="utf-8-sig"))["files"][
                        "OB.zip"
                    ]["sha"],
                    "OB_ARCHIVE_SHA",
                )
            if name == "r21-v1":
                block.reference = bound[("R01", block.profile)]
                require(
                    block.pin
                    == json.loads((root / "checked/inputs.json").read_text(encoding="utf-8-sig"))["files"][
                        block.profile + ".zip"
                    ]["sha"],
                    "R21_ARCHIVE_SHA",
                )
            if name == "r11-v1":
                pin = (
                    full_inputs.sources["IC"]["sha"]
                    if block.profile == "IC"
                    else json.loads((root / "checked/inputs.json").read_text(encoding="utf-8-sig"))["files"][
                        block.profile + ".zip"
                    ]["sha"]
                )
                require(pin == block.pin, "R11_ARCHIVE_SHA")
            if name == "x05-v1":
                source_info = full_inputs.sources[key[1]]
                require(
                    block.input.source.archive_sha256 == source_info["sha"]
                    and block.input.source.expected_records == source_info["counts"]["labeled"],
                    "CTR_FULL_SOURCE_BINDING",
                )
    isolated = ISOLATED_EVALUATOR_FACTORIES[evaluator["factory"]](
        root, state, deepcopy(evaluator["spec"]), blocks=bound, plan=plan, signature=signature
    )
    reporter = REPORT_FACTORIES[report["factory"]](deepcopy(report["spec"]), plan=plan)
    from full_study_executor import FullStudyExecutor

    release = FullStudyExecutor(
        plan,
        signature,
        bound,
        cell_grids,
        evidence,
        isolated,
        reporter,
        root=root,
        code_pins=pins,
        protocol_sha256=spec["protocol"]["sha256"],
        reviewed=True,
        full_inputs=full_inputs,
    )
    require(
        release.approved is True and all(release.verify(key) is True for key in keys),
        "SCIENTIFIC_EVIDENCE_INCOMPLETE",
    )
    return release


def load_reviewed_release(root, state, plan, full_inputs):
    try:
        return _load(root, state, plan, full_inputs)
    except ReleaseBlocked:
        raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
        raise ReleaseBlocked("SCIENTIFIC_RELEASE_INVALID", {"error_type": type(error).__name__}) from error


def verify_selected(root, manifest):
    from full_study_approval import EDITIONS

    record = EDITIONS.get(manifest["release_id"].split("-")[1])
    require(record is not None, "UNKNOWN_EDITION")

    require(
        json.loads(source(root, record)) == manifest,
        "SELECTED_MANIFEST_CHANGED",
    )
    for record in [manifest["protocol"], *manifest["evidence"], *manifest["code"]]:
        source(root, record)


def load_selected(root, state, target, edition="A3"):
    from full_study_approval import EDITIONS
    from full_study_executor import SelectedExecutor, selected_plan, EVIDENCE_KINDS

    try:
        record = EDITIONS[edition]
        manifest = json.loads(source(root, record))
        verify_selected(root, manifest)
        protocol = json.loads(source(root, manifest["protocol"]))
        keys = [[*protocol["block"], m] for m in protocol["methods"]]
        require(
            protocol["status"] == "REGISTERED"
            and keys
            and keys == manifest["cells"]
            and protocol["edition"] == edition
            and protocol["block"] == ["R01", {"A3": "ML20", "A3B": "ML1", "A3C": "OR"}[edition]]
            and protocol["target_sha256"] == digest(target)
            and all(["test", *k] in target for k in keys)
            and manifest["queue"] == selected_plan(protocol)
            and manifest["release_id"] == protocol["release_id"]
            and set(manifest["checks"]) == EVIDENCE_KINDS,
            "SELECTED_SCOPE",
        )
        return SelectedExecutor(root, state, manifest, protocol, record["sha256"])
    except ReleaseBlocked:
        raise
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as exc:
        raise ReleaseBlocked("SELECTED_RELEASE_INVALID", dict(error_type=type(exc).__name__)) from exc
