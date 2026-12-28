#!/usr/bin/env python3
"""Read-only remote base check before handing the update to its Ubuntu owner."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c0e39699264a595f565df1b95a8f10e7a3872de1"
env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_TRACE")}
if env.get("SSL_CERT_FILE"):
    env["GIT_SSL_CAINFO"] = env["SSL_CERT_FILE"]
print("PURPOSE: read-only verification of the currently published GitHub main")
result = subprocess.run(["git", "-c", "http.sslVerify=true", "ls-remote", "--heads",
    "https://github.com/faridlesosibirskfinland/project.git", "refs/heads/main"],
    cwd=ROOT, env=env, text=True, encoding="utf-8", stdout=subprocess.PIPE,
    stderr=subprocess.PIPE, timeout=45)
if result.returncode:
    raise RuntimeError("ls-remote failed with exit " + str(result.returncode))
lines = result.stdout.splitlines()
assert len(lines) == 1 and lines[0].split() == [EXPECTED, "refs/heads/main"], "REMOTE_BASE_CHANGED"
print("VERIFIED_REMOTE_MAIN:", EXPECTED)
print("NETWORK_WRITES: none; NEXT_PUBLICATION: owner action")
