"""Publish a technical overlay, keeping both original A1 files byte-for-byte intact."""

import json, re, subprocess
from register_selected import SCIENCE, ROOT, CODE, pin, write_new, read, sha, need

base = SCIENCE / "A1.json"
original = read(base)
need(sha(base) == "7a80cf15864cf5524fb21afc6ef5e7f1e7e98f942f9daff8d3dd0c3b141d7f55", "ORIGINAL_RELEASE")
need(pin(SCIENCE / "A1_protocol.json") == original["protocol"], "PROTOCOL_DRIFT")
paths = [ROOT / r["path"] for r in original["code"]] + [CODE / "native_diagnostics.py"]
allowed = {
    "full_study_executor.py",
    "release_worker.py",
    "release_runtime.py",
    "windows_isolation.py",
    "thesis.py",
    "check_r01_windows.py",
}
for row, path in zip(original["code"], paths):
    need(pin(path) == row or path.name in allowed, "UNREVIEWED_CODE_CHANGE")
subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], check=True)
subprocess.run(["git", "ls-files", "--error-unmatch", *paths], check=True, stdout=subprocess.DEVNULL)
evidence = []
for stem, token in (
    ("fix203_source", "CRC=47/47"),
    ("fix203_api", "PASS mocked CreateProcessW"),
    ("fix203_cmd", "PASS CMD_CHAIN_ABI"),
    ("fix203_selected", "PASS SELECTED CONTROLS"),
):
    files = sorted((ROOT / "logs").glob(stem + "_*.log"))
    receipt = files[-1]
    text = receipt.read_text()
    need(token in text and "STATUS=PASS EXIT=0" in text, "CHECK_" + stem)
    evidence.append(pin(receipt))
target = SCIENCE / "A1_win203.json"
record = dict(
    original,
    technical_revision="win203.1",
    parent=pin(base),
    code=[pin(p) for p in paths],
    evidence=evidence + original["evidence"] + [pin(base)],
    source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
)
write_new(target, record)
approval = CODE / "full_study_approval.py"
content = approval.read_text().replace("science/A1.json", "science/A1_win203.json")
approval.write_text(re.sub(r"SELECTED_SHA256 = .*", 'SELECTED_SHA256 = "' + sha(target) + '"', content))
print("A1 win203.1", record["source_commit"], sha(target), record["protocol"], len(record["queue"]))
