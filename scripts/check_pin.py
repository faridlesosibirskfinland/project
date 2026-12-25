"""Network integration check. Run via scripts/log_task.sh pin python scripts/check_pin.py."""
import json, tempfile
from pathlib import Path
import fetch_data
import pinned_crit
db=json.loads((Path(__file__).resolve().parents[1]/'checked/inputs.json').read_text(encoding='utf-8'))
with tempfile.TemporaryDirectory() as work:
    for online in (True,False):
        f,status,mode=fetch_data.resolve('CRIT.zip',db,Path(work),[],online,print)
        if mode!='SHA256' or f.stat().st_size!=pinned_crit.SIZE:
            raise RuntimeError('invalid CRIT')
        print(f.name,status,mode,pinned_crit.SHA)
