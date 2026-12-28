#!/usr/bin/env python3
"""Read-only release bindings; run through scripts/log_task.sh. No model rerun."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]
BASE = "e210e3635c06828ebcb5e693ca56a4fba5307dc2"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def at_base(relative):
    return subprocess.run(["git", "show", BASE + ":" + relative], cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=30).stdout


class Ids(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.ids = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.ids.append(value)


def main():
    started = datetime.now(timezone.utc).isoformat()
    fixed = "MAG_REAL/scripts/ranking_core.py"
    expected_core = "fb38d8fa00483d1017fd47ac5667db468c78feb07c5bf89ed0e9aae87a8f597e"
    require(sha(ROOT / fixed) == expected_core, "EASE source differs from reviewed fix")
    difference = subprocess.run(["git", "diff", BASE, "--", fixed], cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=30).stdout.decode()
    added = [line[1:] for line in difference.splitlines() if line.startswith("+") and not line.startswith("+++")]
    removed = [line for line in difference.splitlines() if line.startswith("-") and not line.startswith("---")]
    require(not removed and len(added) == 2 and added[-1].strip() == "w = np.ascontiguousarray(w)"
            and added[0].strip().startswith("#"), "Unexpected formula/source change")
    preserved = ["scripts/pilot_workload.py", "MAG_REAL/scripts/pilot_control.py",
        "MAG_REAL/scripts/boot.py", "MAG_REAL/science/windows.json", "checked/inputs.json",
        "scripts/pilot_queue_compat.json", "MAG_REAL/science/methods.json"]
    for relative in preserved:
        require((ROOT / relative).read_bytes() == at_base(relative), "Unexpected change: " + relative)
    print("PASS: one EASE layout operation; worker, plan builder, data registry, parameters, old IO policy and science registry unchanged")

    policy = json.loads((ROOT / "scripts/pilot_code_compat.json").read_text())
    require(policy == dict(schema=1, purpose="EASE_CONTIGUOUS_LAYOUT_FIX",
        from_queue_sha256=hashlib.sha256(at_base("scripts/pilot_queue.py")).hexdigest(),
        to_queue_sha256=sha(ROOT / "scripts/pilot_queue.py"), input_change=dict(path=fixed,
            from_sha256=hashlib.sha256(at_base(fixed)).hexdigest(), to_sha256=expected_core)),
        "Wrong exact code transition")
    print("PASS: exact published queue/core to reviewed queue/core policy")

    spec = importlib.util.spec_from_file_location("student_update_release_gate", ROOT / "scripts/student_update_pilot.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.verify_installed(ROOT)
    require(len(helper.COMPLETED) == 37 and helper.MINIMUM_BASE == BASE, "Student helper is not the 37-result continuation")
    print("PASS: student helper 10 installed pins; 37 confirmed results; published base ancestor")

    ui = "MAG_REAL/web/pilot.html"
    require(Ids(at_base(ui).decode()).ids == Ids((ROOT / ui).read_text()).ids, "UI control IDs changed")
    require((ROOT / "MAG_REAL/web/pilot.js").read_bytes() == at_base("MAG_REAL/web/pilot.js"), "UI behavior changed")
    print("PASS: interface explanation only; all IDs and JavaScript behavior preserved")

    count = 0
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line[:64], line[66:]
        path = ROOT / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT), "Unsafe manifest path")
        require(sha(path) == expected, "Manifest mismatch: " + relative)
        count += 1
    for manifest, base in ((ROOT / "MAG_REAL/scripts/extension.json", ROOT / "MAG_REAL"),
                           (ROOT / "MAG_REAL/scripts/original.json", ROOT)):
        for relative, expected in json.loads(manifest.read_text()).items():
            require(sha(base / relative) == expected, "Runtime manifest mismatch: " + relative)
    print("PASS: all release and runtime manifest hashes; shipped files", count)

    for name in ("PILOT_ROUTE_RU.md", "THIRD_PILOT_REVIEW.md"):
        doc = ROOT / "project" / name
        for link in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", doc.read_text()):
            if "://" not in link:
                require((doc.parent / link).resolve().is_file(), "Broken evidence link: " + name + ": " + link)
    print("PASS: route and analysis evidence links resolve")

    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_TRACE")}
    if env.get("SSL_CERT_FILE"):
        env["GIT_SSL_CAINFO"] = env["SSL_CERT_FILE"]
    remote = subprocess.run(["git", "-c", "http.sslVerify=true", "ls-remote", "--heads",
        "https://github.com/faridlesosibirskfinland/project.git", "refs/heads/main"], cwd=ROOT,
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=60, check=True).stdout.split()
    require(remote == [BASE, "refs/heads/main"], "Remote main changed; rebuild handoff from reviewed current base")
    print("PASS: remote main still matches owner handoff base", BASE)
    receipt = dict(purpose="Verify EASE release bindings before owner handoff", start_utc=started,
        finish_utc=datetime.now(timezone.utc).isoformat(), status="PASS", exit=0, base=BASE,
        ranking_core_sha256=expected_core, queue_sha256=policy["to_queue_sha256"],
        compatibility_policy_sha256=sha(ROOT / "scripts/pilot_code_compat.json"),
        verified_manifest_files=count, student_installed_pins=len(helper.PINS),
        native_ease_acceptance="PENDING", remote_publication_performed=False)
    path = ROOT / "logs" / ("ease_release_bindings_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8] + ".json")
    with path.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print("RECEIPT:", path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
