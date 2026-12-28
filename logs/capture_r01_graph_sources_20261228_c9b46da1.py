"""Read-only primary source snapshots for review; never execute downloaded code."""
import datetime
import hashlib
import json
from pathlib import Path
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
TAG = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
CACHE = ROOT.parent / ("r01_graph_primary_" + TAG)
CACHE.mkdir()


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "MAG-R01-source-review"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read()


evidence = []
for repo, branch, names in (
    ("MaurizioFD/RecSys2019_DeepLearning_Evaluation", "master",
     ("GraphBased/P3alphaRecommender.py", "GraphBased/RP3betaRecommender.py")),
    ("benfred/implicit", "main", ("implicit/nearest_neighbours.py",)),
):
    commit = json.loads(get("https://api.github.com/repos/" + repo + "/commits/" + branch))["sha"]
    for name in names:
        url = "https://raw.githubusercontent.com/" + repo + "/" + commit + "/" + name
        content = get(url)
        local = CACHE / (repo.replace("/", "_") + "_" + name.replace("/", "_"))
        local.write_bytes(content)
        row = dict(repo=repo, commit=commit, source_path=name, url=url, local=str(local),
                   bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
        evidence.append(row)
        print("SOURCE:", json.dumps(row, ensure_ascii=False))
receipt = ROOT / "logs" / ("r01_graph_primary_" + TAG + ".json")
receipt.write_text(json.dumps({"purpose": "primary source read-only snapshots",
    "execute_downloaded_code": False, "sources": evidence}, ensure_ascii=False, indent=2) + "\n")
print("RECEIPT:", receipt.relative_to(ROOT))
