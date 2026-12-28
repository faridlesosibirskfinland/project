"""Bind completed non-native acceptance and closed reviews to the final delivery."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return result.stdout.strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if git("status", "--porcelain"):
        raise RuntimeError("The tested source checkout is not clean")
    candidate = git("rev-parse", "HEAD")
    receipt = ROOT / "logs/r01_windows_20261228T082047Z_ba868100.json"
    result = json.loads(receipt.read_text(encoding="utf-8"))
    if not (result["status"] == "PASS_NON_NATIVE" and result["exit"] == 0
            and result["source_unchanged"] is True and result["commit"] == candidate
            and result["mode"] == "NON_NATIVE_LOCAL_CONTROL"
            and result["manifest_sha256"] == sha(ROOT / "SHA256SUMS")):
        raise RuntimeError("Actual copied-release control is not bound to this candidate")
    with zipfile.ZipFile(receipt.with_suffix(".zip")) as archive:
        if (archive.testzip() is not None or set(archive.namelist()) != {"result.json", "check.log"}
                or archive.read("result.json") != receipt.read_bytes()
                or b"STATUS=PASS_NON_NATIVE EXIT=0" not in archive.read("check.log")):
            raise RuntimeError("Acceptance archive binding failed")
    tracked = set(git("ls-files", "logs").splitlines())
    start = int(git("show", "-s", "--format=%ct", "e89db720368bbd9a6cc28b4d49725c120cce9800"))
    paths = sorted(path for path in (ROOT / "logs").iterdir()
        if path.is_file() and not path.is_symlink() and path.stat().st_mtime >= start
        and path.relative_to(ROOT).as_posix() not in tracked
        and path.suffix in {".py", ".md", ".json", ".log", ".txt", ".zip"}
        and not path.name.startswith("r01_final_evidence_commit_"))
    if any(path.stat().st_size > 2 * 2**20 for path in paths):
        raise RuntimeError("Unexpected large evidence file")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    record = ROOT / "logs" / ("r01_release_evidence_" + stamp + ".json")
    record.write_text(json.dumps({
        "purpose": "Final engineering evidence; no scientific release or publication claim",
        "tested_candidate": candidate, "source_manifest_sha256": sha(ROOT / "SHA256SUMS"),
        "copied_release_control": receipt.relative_to(ROOT).as_posix(),
        "runtime": result["runtime"], "native_windows_acceptance": "PENDING",
        "owner_publication": "PENDING", "scientific_admission": "0/122",
        "evidence": {path.relative_to(ROOT).as_posix(): sha(path) for path in paths},
        "closed_review": "logs/r01_windows_independent_review_20261228T082023Z_5479d1ce.json",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    paths.append(record)
    names = [path.relative_to(ROOT).as_posix() for path in paths]
    git("add", "--force", "--", *names)
    print(git("commit", "-m", "Record isolated R01 release controls and closed independent findings").splitlines()[0])
    delta = git("diff", "--name-only", candidate, "HEAD").splitlines()
    if not delta or any(not name.startswith("logs/") for name in delta):
        raise RuntimeError("Final evidence commit changed tested source")
    print("FINAL_DELIVERY_TARGET:", git("rev-parse", "HEAD"))
    print("TESTED_SOURCE_UNCHANGED:", True)
    print("EVIDENCE_RECORD:", record.relative_to(ROOT).as_posix())
    print("STATUS:", repr(git("status", "--porcelain")))
    print("REMOTE_PUBLICATION: NOT_REQUESTED")


if __name__ == "__main__":
    main()
