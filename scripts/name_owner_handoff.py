#!/usr/bin/env python3
"""Give an already verified owner updater a unique name without changing its payload.

Run through log_task.sh. This only writes a new delivery artifact; it does not
run Git publication, alter refs, or overwrite an earlier updater.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import re


PAYLOAD_FIELDS = {"BASE", "TARGET", "BUNDLE_SHA256", "BUNDLE_SIZE", "BUNDLE_DATA"}
# Exact artifacts already supplied to the owner. They may stay in the clone;
# they are never read, executed, moved, added, or committed by the new updater.
# No wildcard exemption is made for unrelated scripts or archives.
PREVIOUS_OWNER_ARTIFACTS = {
    "UPDATE_MAG_STUDY_c0e3969.py",
    "UPDATE_MAG_STUDY_e210e36.py",
    "UPDATE_MAG_STUDY_45fc198.py",
    "UPDATE_MAG_STUDY_4948899.py",
    "UPDATE_MAG_STUDY_e402f99.py",
    "MAG_STUDY_UPDATE_c0e3969.zip",
    "MAG_STUDY_UPDATE_20261228T032749Z_e0052c62.zip",
}


def fields(data):
    result = {}
    for node in ast.parse(data).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in PAYLOAD_FIELDS | {"ALLOWED_UNTRACKED"}:
                result[name] = ast.literal_eval(node.value)
    if not PAYLOAD_FIELDS.issubset(result):
        raise ValueError("Missing owner package metadata")
    return result


def prepare(source, destination, expected_target):
    if not re.fullmatch(r"[0-9a-f]{40}", expected_target):
        raise ValueError("Expected full target commit ID")
    original = source.read_bytes()
    metadata = fields(original)
    if metadata["TARGET"] != expected_target:
        raise ValueError("This is not the selected new package; no artifact written")
    name = "UPDATE_MAG_STUDY_" + expected_target[:7] + ".py"
    if destination.name != name:
        raise ValueError("The unique entry filename must be " + name)
    text = original.decode("utf-8")
    old_allowlist = 'ALLOWED_UNTRACKED = {"UPDATE_MAG_Q10.py", "UPDATE_MAG_Q10.cmd"}'
    if text.count(old_allowlist) != 1:
        raise ValueError("Unsupported updater template; keep the original file")
    approved = metadata["ALLOWED_UNTRACKED"] | PREVIOUS_OWNER_ARTIFACTS | {name}
    allowlist = "ALLOWED_UNTRACKED = {" + ", ".join(repr(item) for item in sorted(approved)) + "}"
    text = text.replace(old_allowlist, allowlist)
    text = text.replace("Owner on Ubuntu: extract UPDATE_MAG_Q10.py", "Owner on Ubuntu: save " + name)
    text = text.replace("Run: python3 UPDATE_MAG_Q10.py", "Run: python3 " + name)
    text = text.replace("outside the two updater files", "outside the approved updater artifacts")
    text = text.replace("Place the two updater files in the root", "Place the updater file in the root")
    purpose = 'emit("PURPOSE: Owner publication of the prepared MAG project update to GitHub")'
    if text.count(purpose) != 1:
        raise ValueError("Unsupported log header")
    text = text.replace(purpose, 'emit("PURPOSE: Owner publication of STUDY ' + expected_target[:7] +
                        ' to GitHub")\n        emit("UPDATER_FILE: ' + name + '")')
    data = text.encode("utf-8")
    changed = fields(data)
    if any(changed[key] != metadata[key] for key in PAYLOAD_FIELDS):
        raise ValueError("Payload or commit binding changed")
    if changed["ALLOWED_UNTRACKED"] != approved:
        raise ValueError("Unexpected worktree exception")
    compile(data, name, "exec")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        output.write(data)
    print("ENTRY:", destination)
    print("BASE:", metadata["BASE"])
    print("TARGET:", metadata["TARGET"])
    print("PAYLOAD_SHA256:", metadata["BUNDLE_SHA256"])
    print("ENTRY_SHA256:", hashlib.sha256(data).hexdigest())
    print("SOURCE_UNCHANGED:", source.read_bytes() == original)
    print("PUBLICATION_ACTIONS: none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.target)


if __name__ == "__main__":
    main()
