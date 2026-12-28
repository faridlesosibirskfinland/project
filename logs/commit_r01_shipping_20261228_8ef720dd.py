"""Commit the verified R01 engineering delivery; no remote operation."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
SESSION_BASE = "e89db720368bbd9a6cc28b4d49725c120cce9800"


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode:
        print(result.stdout)
        result.check_returncode()
    return result.stdout.strip()


def main():
    if git("diff", "--cached", "--name-only"):
        raise RuntimeError("Another change is staged")
    subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", "-u",
                    "scripts/build_manifest.py"], cwd=ROOT, check=True)
    protected = ["MAG_REAL/science/methods.json", "MAG_REAL/science/stage.json",
        "MAG_REAL/science/PROTOCOL.md", "checked/scope.json", "MAG_REAL/scripts/full_study_approval.py"]
    if git("diff", "45fc198d633c69e2ea4646a2262fa453025da747", "--name-only", "--", *protected):
        raise RuntimeError("Scientific admission or protocol changed")
    source = ROOT / "scripts/student_update_research.py"
    module_spec = importlib.util.spec_from_file_location("r01_shipping_helper", source)
    helper = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(helper)
    helper.verify_installed(ROOT)
    delivery = ROOT.parent / "delivery_R01_COMPONENTS_20261228/STUDENT_UPDATE_RESEARCH.py"
    if delivery.read_bytes() != source.read_bytes():
        raise RuntimeError("Standalone helper does not match the shipped helper")
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        path = ROOT / line[66:]
        if hashlib.sha256(path.read_bytes()).hexdigest() != line[:64]:
            raise RuntimeError("Manifest mismatch: " + line[66:])
    names = [
        "CHECK_R01.cmd", "MAG_REAL/scripts/extension.json", "README.md", "SHA256SUMS",
        "project/CURRENT_STATE.md", "project/FULL_STUDY_DELIVERY_STATUS.md",
        "project/PROJECT_CONTEXT.md", "project/README_PROJECT_HISTORY.md",
        "project/RUN_FULL_STUDY_RU.md", "project/TODO.md", "project/R01_EXECUTION_UPDATE.md",
        "scripts/build_manifest.py", "scripts/check_named_owner_handoff.py",
        "scripts/check_student_update_research.py", "scripts/name_owner_handoff.py",
        "scripts/student_update_research.py", "scripts/check_r01_windows.py",
        "scripts/check_r01_windows_controls.py",
    ]
    tracked = set(git("ls-files", "logs").splitlines())
    start = int(git("show", "-s", "--format=%ct", SESSION_BASE))
    for path in (ROOT / "logs").iterdir():
        relative = path.relative_to(ROOT).as_posix()
        if (path.is_file() and not path.is_symlink() and relative not in tracked
                and path.stat().st_mtime >= start
                and path.suffix in {".py", ".log", ".json", ".md", ".txt"}
                and not path.name.startswith("r01_candidate_commit_")
                and "r01_windows" not in path.name):
            names.append(relative)
    changed = set(git("diff", "--name-only").splitlines())
    untracked = set(git("ls-files", "--others", "--exclude-standard").splitlines())
    if (changed | untracked) - set(names):
        raise RuntimeError("Unexpected worktree files: " + repr(sorted((changed | untracked) - set(names))))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    inventory = "logs/r01_candidate_files_" + stamp + ".json"
    (ROOT / inventory).write_text(json.dumps({
        "purpose": "R01 candidate delivery inventory; owner publication still pending",
        "before": git("rev-parse", "HEAD"), "files": sorted(set(names)),
        "scientific_admission_unchanged": True,
        "source_manifest_sha256": hashlib.sha256((ROOT / "SHA256SUMS").read_bytes()).hexdigest(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    names.append(inventory)
    git("add", "--force", "--", *sorted(set(names)))
    git("diff", "--cached", "--check", "--", ".", ":(exclude)logs/*")
    result = git("commit", "-m", "Package R01 components and isolated Windows acceptance")
    print(result.splitlines()[0])
    print("LOCAL_CANDIDATE_COMMIT:", git("rev-parse", "HEAD"))
    print("INVENTORY:", inventory)
    print("STATUS:", repr(git("status", "--porcelain")))
    print("REMOTE_PUBLICATION: NOT_REQUESTED")


if __name__ == "__main__":
    main()
