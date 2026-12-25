"""Verify archive evidence from the original controller without executing any candidate code."""
import sys,hashlib,zipfile,csv,io,json,collections
from pathlib import Path
def demand(ok,msg):
    if not ok:raise ValueError(msg)
def verify(path):
    with zipfile.ZipFile(path) as z:
        def table(n):return list(csv.DictReader(io.StringIO(z.read('results/'+n+'.csv').decode('utf-8-sig'))))
        demand(z.testzip() is None,'damaged container')
        names=z.namelist()
        demand(len(names)==len(set(names)),'repeated file')
        hashes={line.split('  ',1)[1]:line.split('  ',1)[0] for line in z.read('SHA256SUMS').decode().splitlines()}
        demand(set(hashes)==set(names)-{'SHA256SUMS'},'manifest keys')
        for k,v in hashes.items():demand(hashlib.sha256(z.read(k)).hexdigest()==v,'wrong sha '+k)
        scope=json.loads(z.read('scope.json'))
        keys={(a['task'],a['dataset'],a['method']) for a in scope['cells']}
        rows=table('cells_538');methods=table('methods_122');stats=json.loads(z.read('results/summary.json'))
        key=lambda r:(r['task'],r['profile'],r['method'])
        demand(len(rows)==len(keys)==538 and keys=={key(r) for r in rows},'scope')
        demand({a['method'] for a in rows}=={a['method'] for a in methods} and len(methods)==122,'methods')
        ok=[r for r in rows if r['state']=='IO_OK']
        demand(len(ok)==stats['io_ok'] and len({r['method'] for r in ok})==stats['methods_real'],'count')
        demand(stats['code_sha256']==hashes['MAG_8H.zip'],'release hash')
        demand(stats['states']==dict(collections.Counter(r['state'] for r in rows)),'status count')
        expected=collections.Counter(r['method'] for r in ok)
        demand(all(expected[r['method']]==int(r['observed']) for r in methods),'method counts')
        log={}
        for name in sorted(k for k in names if k.startswith('progress/')):
            for line in z.read(name).splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('status')=='IO_OK':log.setdefault(key(r),r)
        for r in ok:
            evidence=log[key(r)]
            demand(evidence['output']==r['list_sha256'] and evidence['scores']==r['scores_sha256'] and int(r['queries'])>0 and len(r['sample_sha256'])==64,'evidence')
        demand({key(r) for r in ok}==set(log),'missing record')
        demand({key(r) for r in rows if r['state']!='IO_OK'}=={key(r) for r in table('not_checked')},'residual list')
        return stats
if __name__=='__main__':
    print(json.dumps(verify(sys.argv[1]),ensure_ascii=False))
