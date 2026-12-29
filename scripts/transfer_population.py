"""Aggregate R17 eligibility audit, no model access, scores, user IDs or target release."""

from array import array
import csv
import json
import numpy as np
from study_inventory import ROOT, read, sha
from boot import need
from study_masks import temporal
from r17_inputs import DIRECTIONS


def load():
    pins = read(ROOT / "checked/inputs.json")["files"]
    users, items = {}, {}
    keys, stamps, flags = array("Q"), array("Q"), array("B")
    for j, key in enumerate(("AB.csv", "AS.csv")):
        path = ROOT / "data/mag_verified_cache" / key
        need(not path.is_symlink() and sha(path) == pins[key]["sha"], "R17_PIN")
        with path.open(encoding="utf-8-sig", newline="") as src:
            for uid, iid, rating, stamp in csv.reader(src):
                need(uid and iid and 0 < float(rating) <= 5 and int(stamp) > 0, "R17_DATA")
                keys.append((users.setdefault(uid, len(users)) << 32) | items.setdefault(iid, len(items)))
                stamps.append(int(stamp))
                flags.append(j * 2 + int(float(rating) >= 4))
        need(sha(path) == pins[key]["sha"], "R17_CHANGED")
    return np.asarray(keys), np.asarray(stamps), np.asarray(flags)


def measure(keys, stamps, flags):
    fold, info = temporal(stamps)
    result = dict(axis=info)
    for p in (1, 2):
        history = fold < p
        out = {}
        for profile, (source, target) in DIRECTIONS.items():
            dest = flags // 2 == int(target == "AS")
            left = keys[history & ~dest]
            past = keys[history & dest]
            available = np.unique(past.astype(np.uint32))
            candidates = np.unique(keys[(fold == p) & dest & ((flags & 1) == 1)])
            common = np.intersect1d(left >> 32, past >> 32)
            pos = [np.unique(keys[history & mask & ((flags & 1) == 1)] >> 32) for mask in (~dest, dest)]
            known = candidates[np.isin(candidates.astype(np.uint32), available)]
            unseen = known[~np.isin(known, np.concatenate([left, past]))]
            matched = unseen[np.isin(unseen >> 32, pos[0])]
            warm = matched[np.isin(matched >> 32, pos[1])]
            cold = matched[~np.isin(matched >> 32, past >> 32)]
            out[profile] = dict(
                shared_reviewers=len(common),
                source_reviewers=len(np.unique(left >> 32)),
                target_reviewers=len(np.unique(past >> 32)),
                common_asins=len(np.intersect1d(left.astype(np.uint32), available)),
                positive_pairs=len(candidates),
                known=len(known),
                unseen_both=len(unseen),
                source_positive=len(matched),
                warm_users=len(np.unique(warm >> 32)),
                warm_targets=len(warm),
                zero_history_users=len(np.unique(cold >> 32)),
                zero_history_targets=len(cold),
                only_negative_target_history=len(matched) - len(warm) - len(cold),
            )
            need(len(warm), "NO_WARM_PAIR")
        result["validation" if p == 1 else "test"] = out
    return result


if __name__ == "__main__":
    print(json.dumps(measure(*load())))
