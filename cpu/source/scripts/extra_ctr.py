"""DeepCTR public example. Never promoted to the official CR or AV dataset profile."""
import csv,sys,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from probe import cell
def run(path,report):
    with open(path,encoding='utf-8-sig',newline='') as h:
        dat=list(csv.DictReader(h))
    if len(dat)!=200 or len(dat[0])!=40: raise ValueError('unexpected public sample')
    labels=np.array([int(x['label']) for x in dat],float).reshape(10,20)
    if set(labels.flatten())!={0.,1.}:raise ValueError('click data')
    fields=[]
    for h in list(dat[0])[1:]:
        seen={};fields.append([seen.setdefault(x[h],len(seen)) for x in dat])
    d=dict(R=labels,clicks=labels,mask=np.ones_like(labels),fields=np.array(fields).T.reshape(10,20,-1))
    scope=json.loads((Path(__file__).resolve().parents[1]/'scope.json').read_text())
    failures=0
    with open(report,'x',encoding='utf-8') as out:
        for m in scope['groups']['F32']['methods']:
            r=dict(method=m,source='DeepCTR example 200',status='EXAMPLE_ONLY')
            try:r.update(cell('EXAMPLE','X05',m,d))
            except Exception as e:
                failures+=1
                r.update(status='EXAMPLE_ERROR',error=str(e)[:90])
            out.write(json.dumps(r)+'\n');print(m,r['status'],r.get('error',''))
    return 2 if failures else 0
if __name__=='__main__':sys.exit(run(*sys.argv[1:]))
