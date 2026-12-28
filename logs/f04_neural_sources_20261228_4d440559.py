"""Fetch small primary implementation sources and probe local CPU-test dependencies."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import urllib.request
import uuid

root = Path(__file__).resolve().parents[1]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
out = root / "logs" / ("f04_neural_primary_" + stamp)
out.mkdir()
print("PURPOSE: primary code/version capture and local synthetic-control dependency probe")
records = []

def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "MAG-source-review/1.0"})
    with urllib.request.urlopen(request, timeout=25) as response:
        raw = response.read(4 * 1024**2)
        if len(raw) >= 4 * 1024**2:
            raise RuntimeError("SOURCE_TOO_LARGE")
        return raw

for repo, paths in (
    ("dawenl/vae_cf", ("VAE_ML20M_WWW2018.ipynb", "LICENSE")),
    ("gusye1234/LightGCN-PyTorch", ("code/model.py", "code/utils.py", "LICENSE")),
):
    commit = json.loads(get("https://api.github.com/repos/" + repo + "/commits/master"))["sha"]
    for path in paths:
        url = "https://raw.githubusercontent.com/" + repo + "/" + commit + "/" + path
        raw = get(url)
        target = out / (repo.replace("/", "_") + "_" + path.replace("/", "_"))
        target.write_bytes(raw)
        item = dict(repo=repo, commit=commit, path=path, url=url,
                    artifact=str(target.relative_to(root)), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        records.append(item)
        print("SOURCE", json.dumps(item, ensure_ascii=False))

for name in ("torch", "filelock", "typing_extensions", "sympy", "networkx", "jinja2", "fsspec"):
    try:
        print("LOCAL_PACKAGE", name, importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        print("LOCAL_PACKAGE", name, "NOT_INSTALLED")
index = get("https://download.pytorch.org/whl/cpu/torch/")
print("OFFICIAL_CPU_INDEX", len(index), "bytes")
receipt = out / "sources.json"
receipt.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("SOURCES", receipt.relative_to(root))
print("STATUS: PASS")
