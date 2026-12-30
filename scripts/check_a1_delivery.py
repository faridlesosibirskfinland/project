"""Simulate a student's fast-forward from the completed A2 tree in a disposable local clone."""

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

    student = "5b2bb6ce6e825d147c2524e476c61211810a005a"
    run("git", "switch", "--quiet", "-c", "completed-a2", student)
    old = clone / "MAG_Handoff/state/studies/9b78ad52eaf1b4a4/thesis.sqlite3"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b"fixture untouched")
    old2 = clone / "MAG_Handoff/state/studies/2fe5d3e1507fa805/thesis.sqlite3"
    old2.parent.mkdir(parents=True, exist_ok=True)
    old2.write_bytes(b"fixture A2")
    run("git", "pull", "--quiet", "--ff-only", "origin", "main")
    run("git", "diff", "--exit-code", "origin/main", "HEAD")
    run("git", "rev-parse", "HEAD")
    assert old.read_bytes() == b"fixture untouched" and old2.read_bytes() == b"fixture A2"
    run(
        "git",
        "diff",
        "--exit-code",
        student,
        "HEAD",
        "--",
        "MAG_REAL/science/A1_win203.json",
        "START_MAG.cmd",
        "MAG_REAL/science/A2.json",
        "MAG_REAL/science/A2_protocol.json",
        "MAG_REAL/science/A1_completed.json",
    )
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
    for edition in ("A3", "A3B", "A3C"):
        run(sys.executable, "-B", "scripts/check_a1_receipt.py", edition)
    run(sys.executable, "-B", "scripts/check_saved_rankings.py")
    run(sys.executable, "-B", "scripts/check_r10_order_stream.py")
    run("git", "diff", "--exit-code", "HEAD")
    print(
        "PASS local fast-forward, shipped hashes, intact A1 and A2, site, UI and synthetic receipt. No native run."
    )
