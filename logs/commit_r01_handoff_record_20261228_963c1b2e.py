"""Keep post-build receipts in local Git; the delivered target remains 4948899."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TARGET = "49488999e4f2cbd3fe15e0903db3078f323fb960"


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return result.stdout.strip()


def main():
    git("merge-base", "--is-ancestor", TARGET, "HEAD")
    previous_delta = git("diff", "--name-only", TARGET, "HEAD").splitlines()
    if any(not name.startswith("logs/") for name in previous_delta) or git("diff", "--cached", "--name-only"):
        raise RuntimeError("Unexpected state before recording the prepared delivery")
    changed = git("diff", "--name-only").splitlines()
    if any(not name.startswith("logs/") for name in changed):
        raise RuntimeError("A tested source file changed")
    tracked = set(git("ls-files", "logs").splitlines())
    start = int(git("show", "-s", "--format=%ct", "e89db720368bbd9a6cc28b4d49725c120cce9800"))
    names = list(changed)
    for path in (ROOT / "logs").iterdir():
        relative = path.relative_to(ROOT).as_posix()
        if (path.is_file() and not path.is_symlink() and path.stat().st_mtime >= start
                and relative not in tracked and path.suffix in {".py", ".log", ".json", ".md", ".txt"}
                and not path.name.startswith("r01_post_handoff_record_")):
            names.append(relative)
    git("add", "--force", "--", *sorted(set(names)))
    print(git("commit", "-m", "Record prepared owner handoff 4948899 and versioned student entry").splitlines()[0])
    delta = git("diff", "--name-only", TARGET, "HEAD").splitlines()
    if any(not name.startswith("logs/") for name in delta):
        raise RuntimeError("Delivery record changed shipped source")
    print("LOCAL_RECORD_COMMIT:", git("rev-parse", "HEAD"))
    print("DELIVERED_TARGET:", TARGET)
    print("DELIVERY_SOURCE_UNCHANGED:", True)
    print("WORKTREE:", repr(git("status", "--porcelain")))
    print("OWNER_PUBLICATION: PENDING; NATIVE_WINDOWS_ACCEPTANCE: PENDING")


if __name__ == "__main__":
    main()
