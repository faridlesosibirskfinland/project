"""Offline R22 format checks only. No acquisition, submission or inference of access rights."""

import json
from pathlib import Path
import re
from boot import need, sha

TRACK = re.compile(r"spotify:track:[A-Za-z0-9]{22}")


def queries(path):
    need(path.stat().st_size <= 512 * 2**20, "MPD_QUERY_SIZE")
    with path.open(encoding="utf-8-sig") as source:
        playlists = json.load(source)["playlists"]
    result, seen = {}, set()
    for row in playlists:
        pid = row["pid"]
        need(type(pid) is int and pid >= 0 and pid not in seen, "MPD_PID")
        seen.add(pid)
        if row["num_samples"] != 5:
            continue
        tracks = row["tracks"]
        need(len(tracks) == 5, "MPD_LENGTH")
        positions = [t["pos"] for t in tracks]
        need(all(type(i) is int and i >= 0 for i in positions) and len(set(positions)) == 5, "MPD_POSITION")
        if sorted(positions) != list(range(5)):
            continue
        prefix = tuple(t["track_uri"] for t in sorted(tracks, key=lambda x: x["pos"]))
        need(all(TRACK.fullmatch(s) for s in prefix), "MPD_TRACK")
        name = row.get("name")
        need(name is None or isinstance(name, str), "MPD_TITLE")
        need(row["num_holdouts"] > 0 and row["num_tracks"] == 5 + row["num_holdouts"], "MPD_HOLDOUT")
        result[pid] = (bool(name and name.strip()), prefix)
    need(result, "MPD_EMPTY")
    return result


def verify_rankings(rows, selected, catalog):
    pending = set(selected)
    for pid, rank in rows:
        need(type(pid) is int and pid in pending, "MPD_QUERY")
        pending.remove(pid)
        need(isinstance(rank, (list, tuple)) and len(rank) == len(set(rank)) == 500, "MPD_TOP500")
        need(all(TRACK.fullmatch(s) and s in catalog for s in rank), "MPD_CATALOG")
        need(set(rank).isdisjoint(selected[pid][1]), "MPD_SEED")
    need(not pending, "MPD_MISSING")


def inspect_local(root):
    root = Path(root).resolve()
    path = root / "data/manual/MP/challenge_set.json"
    train = root / "data/full/MP.zip"
    report = dict(
        training_archive_present=train.is_file(),
        query_status="MISSING",
        lawful_access="UNVERIFIED",
        hidden_evaluator="UNVERIFIED",
    )
    if path.exists() or path.is_symlink():
        report["query_status"] = "INVALID"
        try:
            need(path.resolve() == path and path.is_file(), "MPD_PATH")
            signature = sha(path)
            cohorts = queries(path)
            need(sha(path) == signature, "MPD_CHANGED")
            titled = sum(title for title, _ in cohorts.values())
            report.update(
                query_status="FORMAT_ONLY",
                query_sha256=signature,
                with_title=titled,
                without_title=len(cohorts) - titled,
            )
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
            pass
    return report
