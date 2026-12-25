"""Integration check. Real HTTPS, an injected reset of the primary, no live cache writes."""
from pathlib import Path
import concurrent.futures

import sys
import tempfile
import urllib.error

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root/p) for p in ('MAG_REAL/scripts','scripts','checked/scripts')]
import fetch_data as f
from net_issue1 import Network
from boot import read, need, sha

db = read(root/'checked/inputs.json')
names = [n for n, m in db['files'].items() if m['url'].startswith(f.SNAP) and f.alternate(m)]
need(len(names)==6, 'EXPECTED_SIX')
net = Network(f,print,False)

def reset_primary(url,offset,system):
    if url.startswith(f.SNAP):
        raise urllib.error.URLError(ConnectionResetError(10054, 'test reset'))
    need(url.startswith(f.UCSD),'UNEXPECTED_URL')
    return net.connect(url,offset,system)

def check(name):
    with tempfile.TemporaryDirectory() as work:
        cache=Path(work)
        def progress(n, pos, size):
            if not isinstance(pos,int) or pos==size:
                print(n,pos,size,flush=True)
        meta=f.alternate(db['files'][name])
        path,mode,kind=net.transfer(name,db,cache,[],True,progress)
        need(mode=='DOWNLOADED' and sha(path)==meta['sha'],'BAD_DOWNLOAD')
        need(kind==('GZIP_UCSD_SHA256' if name.endswith('.gz') else 'SHA256'),'BAD_MODE')
        need(net.transfer(name,db,cache,[],False,progress)==(path,'CACHED',kind),'CACHE')
        print(' '.join(('VERIFIED',name,kind,meta['sha'],meta.get('payload_sha',''))).rstrip(),flush=True)

if __name__=='__main__':
    f.connect=reset_primary
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(check,names))
    print('PASS 6 real UCSD downloads and offline rechecks')
