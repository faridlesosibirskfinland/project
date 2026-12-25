"""Small public sources used by the automatic downloader. Never replace a live cache."""
import sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/p) for p in ('MAG_REAL/scripts','scripts','checked/scripts')]
import fetch_data
from net_issue1 import Network
from boot import read,need,sha
from real_inputs import FILES
registry=read(root/'checked/inputs.json')
registry["files"].update(FILES)
net=Network(fetch_data,print,False)
fetch_data.connect=net.connect
with tempfile.TemporaryDirectory() as work:
    for name in ['CRIT.zip','ML100.zip',*FILES]:
        f,mode,kind=net.transfer(name,registry,Path(work),[],True,print)
        need(kind=='SHA256' and sha(f)==registry["files"][name]["sha"],'MISMATCH')
        print(name,mode,kind,sha(f),flush=True)
