"""Read only pinned archives and pre-test histories. No test labels, fitting or speed measurement."""

import zipfile
from register_a3 import EDITIONS, protocol, ROOT, need, sha, read, SCIENCE
import movies_metrics, retail_metrics
from ease_disk import requirements

for edition, (profile, names) in EDITIONS.items():
    p = protocol(edition)
    path = ROOT / "data/mag_verified_cache" / (profile + ".zip")
    need(sha(path) == p["source"]["sha256"], "SOURCE")
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None, "CRC")
    pins = p["pins"]
    metrics = retail_metrics if profile == "OR" else movies_metrics
    past = metrics.read_rows(ROOT, pins["final_training"], lambda: False)
    need(len(past) == sum(pins["counts"][:2]) and max(past[:, 0]) < p["windows"]["final_cut"], "WINDOW")
    print(profile, p["source"]["sha256"], pins["counts"], p["license"], flush=True)
    for k, phase in (("validation_cut", "validation"), ("final_cut", "test")):
        v = metrics.view(past, p["windows"][k])
        coverage = p["coverage"][phase]
        n, m = len(v["users"]), len(v["items"])
        need((n, m) == (coverage["train_users"], coverage["catalog"]), "DOMAIN")
        print(phase, n, m, len(v["train"]) // 12, "warm history rows")
        if phase == "validation":
            _, c = metrics.targets(v, past[past[:, 0] >= v["cut"]], p["windows"]["validation_end"], coverage)
            print(c)
        if "EASE" in names:
            plan = requirements(n, m, len(v["train"]) // 12, 8 * 2**30)
            need(plan["workspace"] < 8 * 2**30 and plan["free_required"] < 13 * 2**30, "DISK")
            print(plan)
        del v
    del past
print(
    "PASS A3 SOURCE full SHA and CRC, axes and validation queries. No final targets read, no scientific fit."
)
