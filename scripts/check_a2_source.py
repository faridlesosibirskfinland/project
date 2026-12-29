"""Engineering only. Authenticate the full OR file and verify pre-test windows, no fit or final labels."""

from types import SimpleNamespace
from register_a2 import protocol, ROOT, sha, need, digest
from release_runtime import _source
import retail_metrics as metrics

p = protocol()
archive = ROOT / "data/mag_verified_cache/OR.zip"
need(_source(ROOT, SimpleNamespace(protocol=p, archive=archive)) == p["source"]["sha256"], "OR_INPUT")
pins = p["pins"]
need(
    pins["binding"]
    == digest([p["source"], "OR", p["windows"], sha(ROOT / "MAG_REAL/scripts/r01_sources.py")]),
    "SPLIT_BINDING",
)
past = metrics.read_rows(ROOT, pins["final_training"], lambda: False)
need(len(past) == sum(pins["counts"][:2]) and max(past[:, 0]) < p["windows"]["final_cut"], "PAST_ONLY")
for key, phase in [("validation_cut", "validation"), ("final_cut", "test")]:
    window = metrics.view(past, p["windows"][key])
    coverage = p["coverage"][phase]
    m = len(window["items"])
    need(
        (len(window["users"]), m) == (coverage["train_users"], coverage["catalog"])
        and 40 * m * m <= 8 * 2**30,
        "AXES",
    )
    print(
        phase,
        "users",
        len(window["users"]),
        "catalog",
        m,
        "binary edges",
        len(window["train"]) // 12,
        "EASE",
        40 * m * m,
    )
    if phase == "validation":
        _, result = metrics.targets(
            window, past[past[:, 0] >= window["cut"]], p["windows"]["validation_end"], coverage
        )
        print("validation coverage", result)
print(
    "PASS OR SOURCE",
    p["source"]["sha256"],
    pins["counts"],
    "No final targets, model, timing or metric calculation",
)
