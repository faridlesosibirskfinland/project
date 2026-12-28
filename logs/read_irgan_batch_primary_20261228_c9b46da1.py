"""Read the author's batch utility; never import or execute fetched code."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import uuid

ROOT = Path(__file__).resolve().parents[1]
url = "https://raw.githubusercontent.com/geek-ai/irgan/master/item_recommendation/utils.py"
print("PURPOSE: read primary IRGAN batch pair expansion; no external execution")
with urlopen(url, timeout=30) as response:
    data = response.read(64 * 1024 + 1)
if len(data) > 64 * 1024:
    raise RuntimeError("PRIMARY_SOURCE_SIZE")
digest = hashlib.sha256(data).hexdigest()
target = ROOT.parent / "irgan_primary_sources" / ("utils_" + digest[:12] + ".py")
if target.exists():
    if target.read_bytes() != data:
        raise RuntimeError("PRIMARY_SOURCE_COLLISION")
else:
    with target.open("xb") as file:
        file.write(data)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
receipt = ROOT / "logs" / ("irgan_batch_primary_" + stamp + ".json")
record = dict(url=url, sha256=digest, bytes=len(data), local_read_only_snapshot=str(target),
              external_code_executed=False, copied_to_repository=False)
with receipt.open("x", encoding="utf-8") as file:
    json.dump(record, file, indent=2)
    file.write("\n")
print("RECEIPT:", receipt.relative_to(ROOT))
print("SOURCE_SHA256:", digest)
print(data.decode("utf-8"))
print("STATUS: READ_ONLY_SOURCE_FETCH_PASS")
