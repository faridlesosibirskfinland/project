"""Count real input populations and size exact EASE layouts. Never fit, rank or score."""

import json
import sys
import numpy as np
from study_inventory import ROOT, SCIENCE, read, sha
from r01_sources import events, FILES
from boot import need
from ease_disk import layout


def inspect(profile):
    raw = ROOT / "data/mag_verified_cache" / FILES[profile]
    pin = read(SCIENCE / "windows.json")[profile]
    cuts = read(ROOT / "project/STUDY_PROPOSAL.json")["R01"]["windows"][profile]
    need(sha(raw) == pin["sha256"], "ARCHIVE_PIN")
    n = pin["rows"]
    parts = np.empty(n, np.uint8)
    keys = np.empty(n, np.uint64)
    users, items = {}, {}
    latest = 0
    a, b, end = cuts["validation_cut"], cuts["final_cut"], cuts["final_end"]
    need(b == cuts["validation_end"] and end - b == b - a == 30 * 86400, "SPLIT")
    for j, (stamp, u, i, pos) in enumerate(events(profile, raw)):
        latest = max(stamp, latest)
        uid = users.setdefault(u, len(users))
        iid = items.setdefault(i, len(items))
        keys[j] = (uid << 32) | iid
        parts[j] = 2 * ((stamp >= a) + (stamp >= b)) + pos
    need(j + 1 == n and latest + 1 == end == pin["end"] and sha(raw) == pin["sha256"], "SOURCE_EXTENT")
    result = dict(profile=profile, source=pin["sha256"], rows=n, max_timestamp=latest, unit="seconds")
    del users, items
    for phase, p in (("validation", 2), ("test", 4)):
        history = parts < p
        past = keys[history]
        positive = keys[history & ((parts & 1) == 1)]
        warm = np.unique(positive >> 32)
        catalog = np.unique(past.astype(np.uint32))
        targets = keys[parts == p + 1]
        unique = np.unique(targets)
        all_users = np.unique(unique >> 32)
        cold = ~np.isin(unique >> 32, warm)
        outside = ~np.isin(unique.astype(np.uint32), catalog)
        past.sort()
        seen = past[np.minimum(np.searchsorted(past, unique), len(past) - 1)] == unique
        kept = unique[~(cold | outside | seen)]
        sizes = dict(
            pairs=len(unique),
            active_positive=len(all_users),
            cold_users=len(np.setdiff1d(all_users, warm)),
            outside_catalog=int(outside.sum()),
            repeats=int(seen.sum()),
            eligible=len(np.unique(kept >> 32)),
        )
        counts = dict(
            sizes,
            train_users=len(warm),
            catalog=len(catalog),
            positive_events=len(targets),
            unique_eligible_targets=len(kept),
            nonpositive=int((parts == p).sum()),
            excluded_in_order=dict(
                no_history=int(cold.sum()),
                outside=int((outside & ~cold).sum()),
                seen=int((seen & ~cold & ~outside).sum()),
            ),
            ease_axis="users" if len(warm) < len(catalog) else "items",
            ease_estimate=layout(
                min(len(catalog), len(warm)), len(positive), max(len(warm), len(catalog)), 8 * 2**30
            ),
        )
        result[phase] = counts
        counts["record_differences"] = {k: [pin[phase][k], v] for k, v in sizes.items() if v != pin[phase][k]}
        need(len(kept) > 0, "NO_USERS")
        del positive, past
    return result


if __name__ == "__main__":
    need(len(sys.argv) > 1, "PROFILE")
    for profile in sys.argv[1:]:
        data = inspect(profile)
        print(json.dumps(data), flush=True)
        need(not any(data[k]["record_differences"] for k in ("validation", "test")), "RECONCILE_COUNTS")
