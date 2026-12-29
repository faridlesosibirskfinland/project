"""Maintainer-only negative control of unmodified CMD, boot.verify and recovery ZIP in Wine."""

from pathlib import Path
import tempfile, hashlib, subprocess, shutil, os, zipfile, json

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as work:
    clone = Path(work) / "MAG"
    command = ["git", "clone", "--quiet", "--local", "--no-hardlinks", str(root), str(clone)]
    subprocess.run(command, check=True)
    env = dict(os.environ, WINEDEBUG="-all", WINEDLLOVERRIDES="mscoree,mshtml=", WINEPREFIX=work + "/prefix")
    original = json.loads((clone / "MAG_REAL/scripts/original.json").read_bytes())
    wheels = hashlib.sha256((clone / "MAG_REAL/scripts/wheels.json").read_bytes()).hexdigest()
    sig = hashlib.sha256(
        (
            wheels
            + json.dumps({k: v for k, v in original.items() if k.startswith("runtime/")}, sort_keys=True)
        ).encode()
    ).hexdigest()
    assert sig == "31de5f6f0c7ed3e64d6b2098579353f1b3a34ae77c31c3ed4945d6a368d228e3"
    # An empty install directory must be rejected before dependency download or training.
    (clone / "MAG_REAL" / ("env313_" + sig[:16])).mkdir()
    try:
        proc = subprocess.run(
            ["xvfb-run", "-a", "wine", "cmd.exe", "/c", "START_MAG.cmd"],
            cwd=clone,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=100,
        )
        print("Wine CMD negative control, expected refusal after verification. exit", proc.returncode)
        text = proc.stdout.decode("utf8", "replace")
        assert (
            proc.returncode != 0
            and "VERIFIED MAG_WINDOWS" in text
            and "ENV_VERSION_MISMATCH" in text
            and "SEND_ARCHIVE=" in text
        ), text[-800:]
        (archive,) = (clone / "logs").glob("boot_*.log.zip")
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and json.loads(z.read("failure.json"))["exit"] != 0
        subprocess.run(["git", "diff", "--exit-code", "HEAD"], check=True, cwd=clone)
        print(
            "PASS unmodified START_MAG.cmd, START_REAL.cmd, boot.verify and boot ZIP on incomplete environment. No Windows native result."
        )
    finally:
        subprocess.run(
            [shutil.which("wineserver") or "/usr/lib/x86_64-linux-gnu/wine/wineserver", "-w"],
            env=env,
            check=True,
            timeout=30,
        )
