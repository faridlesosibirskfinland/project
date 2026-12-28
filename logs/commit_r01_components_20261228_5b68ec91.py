"""Record completed R01 changes in separate local commits; never publish."""
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
SESSION_BASE = "e89db720368bbd9a6cc28b4d49725c120cce9800"


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, check=False,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        print(result.stdout, flush=True)
        result.check_returncode()
    return result.stdout.strip()


def main():
    part = sys.argv[1]
    groups = {
        "adapters": (
            [f"MAG_REAL/scripts/r01_{name}_adapters.py" for name in ("graph", "cluster", "temporal", "neural")]
            + [f"scripts/check_r01_{name}_adapters.py" for name in ("graph", "cluster", "temporal", "neural")],
            r"(?:r01_(?:graph|cluster|temporal|neural)_|f04_neural_|graph_precision_|capture_r01_graph_|check_graph_|review_graph_|review_r01_neural_|record_r01_(?:cluster|temporal)_|write_f04_neural_)",
            "Implement ten explicit R01 catalog adapters with numerical controls",
        ),
        "approved_variants": (
            [f"MAG_REAL/scripts/r01_{name}.py" for name in ("two_tower", "sgl", "irgan")]
            + [f"scripts/check_r01_{name}.py" for name in ("two_tower", "sgl", "irgan")]
            + ["project/R01_METHOD_CHOICES_DRAFT.md"],
            r"(?:r01_(?:two_tower|sgl|irgan|variants)_|irgan_|sgl_|two_tower_|fetch_sgl_|read_irgan_|review_(?:irgan|sgl|two_tower)_|record_r01_(?:irgan|variants)_|write_(?:irgan|sgl|two_tower)_)",
            "Implement the approved Two-Tower, SGL-ED and pointwise IRGAN variants",
        ),
        "disk_integration": (
            ["MAG_REAL/scripts/" + name + ".py" for name in (
                "r01_adapters", "r01_event_store", "r01_registered_block", "r01_sql_metrics",
                "executor_core", "r01_block", "validation_core", "outcome_core",
                "full_study_executor", "full_study_release")]
            + ["scripts/" + name + ".py" for name in (
                "check_r01_catalog_integration", "check_r01_disk_integration", "check_r01_event_store",
                "check_r01_sql_metrics", "check_r01_registered_storage", "check_r01_block",
                "check_r01_native_adapters", "check_full_study_executor", "check_full_study_release")],
            r"(?:r01_(?:26_|catalog_|disk_|cached_|event_|registered_|sql_|storage_|legacy_|read_stop_|truth_cache_)|full_study_(?:executor|release)_controls_|record_r01_(?:disk|event|f08)_|review_registered_|write_r01_registered_|probe_r01_)",
            "Integrate all R01 routes with immutable disk events and deferred evaluation",
        ),
    }
    files, pattern, message = groups[part]
    if len(sys.argv) == 3:
        inventory = sys.argv[2]
        record = json.loads((ROOT / inventory).read_text(encoding="utf-8"))
        expected = set(record["files"]) | {inventory}
        if (record["part"] != part or record["before"] != git("rev-parse", "HEAD")
                or set(git("diff", "--cached", "--name-only").splitlines()) != expected
                or git("diff", "--name-only", "--", *sorted(expected))):
            raise RuntimeError("Staged recovery does not match the recorded local change")
        # Preserve evidence bytes, including whitespace in source excerpts.
        print(git("diff", "--cached", "--check", "--", ".", ":(exclude)logs/*"))
        print(git("commit", "-m", message))
        print("LOCAL_COMMIT:", git("rev-parse", "HEAD"))
        print("RECOVERED_INVENTORY:", inventory)
        print("REMOTE_PUBLICATION: NOT_REQUESTED")
        return
    if git("diff", "--cached", "--name-only"):
        raise RuntimeError("Refuse to mix another staged change with this commit")
    start = int(git("show", "-s", "--format=%ct", SESSION_BASE))
    tracked = set(git("ls-files", "logs").splitlines())
    for path in (ROOT / "logs").iterdir():
        relative = path.relative_to(ROOT).as_posix()
        if (path.is_file() and not path.is_symlink() and relative not in tracked
                and path.stat().st_mtime >= start and path.suffix in {".py", ".md", ".json", ".log"}
                and re.match(pattern, path.name)):
            files.append(relative)
    files = sorted(set(files))
    for relative in files:
        path = ROOT / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("Missing or unsafe source: " + relative)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    inventory = "logs/r01_git_" + part + "_" + stamp + ".json"
    (ROOT / inventory).write_text(json.dumps({
        "purpose": "Exact local commit inventory; no remote publication",
        "part": part, "before": git("rev-parse", "HEAD"), "files": files,
        "scientific_qualification_changed": False,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files.append(inventory)
    print(git("add", "--force", "--", *files))
    # Keep raw evidence unchanged; whitespace checking applies to shipped code/docs.
    print(git("diff", "--cached", "--check", "--", ".", ":(exclude)logs/*"))
    print(git("diff", "--cached", "--stat"))
    print(git("commit", "-m", message))
    print("LOCAL_COMMIT:", git("rev-parse", "HEAD"))
    print("INVENTORY:", inventory)
    print("REMOTE_PUBLICATION: NOT_REQUESTED")


if __name__ == "__main__":
    main()
