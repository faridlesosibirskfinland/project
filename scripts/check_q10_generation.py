from q10_inputs import out, cache, need, sha, spec
from generative_inputs import next_items, prompt, dialogue_prefixes, semantic_prefix
import io, zipfile, json, csv, itertools


def source(n):
    p = cache / n
    need(sha(p) == spec["files"][n]["sha"], n)
    return p


counts = {}
for p in ["AB", "AS", "AT"]:
    with source(p + ".csv").open() as stream:
        events = [
            (u, i, int(t)) for u, i, r, t in itertools.islice(csv.reader(stream), 45000)
        ]
    pairs = list(next_items(events))
    need(len(pairs) > 0, "NO_CASE")
    counts[p] = len(pairs)
    for h, y in pairs[:128]:
        prior = {i for b in h for i in b}
        need(all(i in prior or i not in prompt(h) for i in y), "FUTURE")
    print(p, len(pairs))
need(
    list(next_items([("u", "a", 0), ("u", "b", 1), ("u", "c", 1)]))
    == [((("a",),), ("b", "c"))],
    "TIES",
)
try:
    semantic_prefix((("missing",),), {})
except KeyError:
    pass
else:
    raise ValueError("UNKNOWN_CODE")
with (
    zipfile.ZipFile(source("RD.zip")) as z,
    zipfile.ZipFile(io.BytesIO(z.read("website-data/redial_dataset.zip"))) as inner,
):
    n = 0
    for line in inner.open("train_data.jsonl"):
        row = json.loads(line)
        for h, y in dialogue_prefixes(row["messages"], row["respondentWorkerId"]):
            truncated = row["messages"][: len(h)] + [
                dict(senderWorkerId=row["respondentWorkerId"], text="@99999999999")
            ]
            need(
                list(dialogue_prefixes(truncated, row["respondentWorkerId"]))[-1][0]
                == h,
                "PREFIX",
            )
            n += 1
    need(n > 0, "RD")
    counts["RD"] = n
    print("RD", n)
(out / "prefix.json").write_text(json.dumps(counts))
