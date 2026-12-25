"""Inject Stanford timeout and verify a real HTTPS mirror transfer with an empty cache."""
import json,sys,tempfile,urllib.error,hashlib
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/p) for p in ('scripts','MAG_REAL/scripts')]
import fetch_data as f
from net_issue1 import Network
db=json.loads((root/'checked/inputs.json').read_bytes())
net=Network(f,print,False)
def connect(url,start,system):
    if url==f.GO_PRIMARY:raise urllib.error.URLError(TimeoutError('injected'))
    if url!=f.GO_MIRROR:raise ValueError('unexpected source')
    return net.connect(url,start,system)
with tempfile.TemporaryDirectory() as work, patch.object(f,'connect',connect):
    cache=Path(work)
    path,state,kind=net.transfer('GO.gz',db,cache,[],True,print)
    if state!='DOWNLOADED' or kind!='SHA256' or f.verified(path,db['files']['GO.gz'])!='SHA256':
        raise ValueError('download')
    print('GO_MIRROR_VERIFIED',path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
    if net.transfer('GO.gz',db,cache,[],False,print)!=(path,'CACHED','SHA256'):raise ValueError('cache')
