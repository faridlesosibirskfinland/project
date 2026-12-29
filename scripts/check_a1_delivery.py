"""Simulate a student's fast-forward from the blocked A1 tree in a disposable local clone."""

from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as work:
    clone = Path(work) / "MAG"
    subprocess.run(
        ["git", "clone", "--quiet", "--local", "--no-hardlinks", str(root), str(clone)], check=True
    )

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=clone)

    run("git", "switch", "--quiet", "-c", "blocked-a1", "26f998a")
    run("git", "pull", "--quiet", "--ff-only", "origin", "main")
    run("git", "diff", "--exit-code", "origin/main", "HEAD")
    run("git", "rev-parse", "HEAD")
    run("sha256sum", "--quiet", "-c", "SHA256SUMS")
    run(
        "git",
        "diff",
        "--exit-code",
        "40bb0c8",
        "HEAD",
        "--",
        "MAG_REAL/science/A1.json",
        "MAG_REAL/science/A1_protocol.json",
    )
    run(sys.executable, "-B", "scripts/check_full_study_site.py")
    run("node", "scripts/check_full_study_ui.cjs")
    run(sys.executable, "-B", "scripts/check_a1_receipt.py")
    run("git", "diff", "--exit-code", "HEAD")
    print(
        "PASS local fast-forward, shipped hashes, intact A1, site, UI and synthetic receipt. No native run."
    )
