"""Read exact official PyPI wheel sources, without installing/executing RecBole."""
import datetime
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import uuid
import zipfile

root = Path(__file__).resolve().parents[1]
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
suffix = uuid.uuid4().hex[:8]
destination = root.parent / ("f04_recbole_primary_" + stamp + "_" + suffix)
destination.mkdir()
print("PURPOSE: inspect published RecBole 1.2.1 item remapping and full-sort source without installation")
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MAG-source-review/1.0"}), timeout=30) as response:
        return response.read()

metadata_url = "https://pypi.org/pypi/recbole/1.2.1/json"
metadata = json.loads(get(metadata_url))
wheel = next(entry for entry in metadata["urls"] if entry["filename"].endswith(".whl"))
payload = get(wheel["url"])
sha = hashlib.sha256(payload).hexdigest()
assert sha == wheel["digests"]["sha256"]
files = ["recbole/data/dataset/dataset.py",
         "recbole/model/general_recommender/neumf.py",
         "recbole/model/general_recommender/recvae.py",
         "recbole/model/general_recommender/diffrec.py",
         "recbole/model/general_recommender/ngcf.py"]
receipt = {"purpose": "primary_source_read_only", "metadata_url": metadata_url,
           "distribution": "recbole", "version": "1.2.1", "wheel_url": wheel["url"],
           "wheel_name": wheel["filename"], "wheel_sha256": sha, "wheel_bytes": len(payload), "files": []}
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for name in files:
        value = archive.read(name)
        output = destination / Path(name).name
        output.write_bytes(value)
        record = {"archive_name": name, "local_path": str(output), "sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
        receipt["files"].append(record)
        print("SOURCE:", json.dumps(record, sort_keys=True))
output = root / "logs" / ("f04_recbole_primary_" + stamp + "_" + suffix + ".json")
output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
print("RECEIPT:", output.relative_to(root))
print("STATUS: PASS; no package installation, training or scientific admission")
