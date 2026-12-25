"""Offline CPU regression. Only compare cells covered by a reference record."""
import hashlib
import json
import sys
import re
import collections
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe import cell
from learn03 import track_updates

def digest(data):
    return hashlib.sha256(data).hexdigest()

def validate(samples, reference, output):
    scope = json.loads((Path(__file__).resolve().parents[1]/'scope.json').read_text(encoding='utf-8'))
    tracked = {m for g in 'F07 F08 F09 F10 F13'.split() for m in scope['groups'][g]['methods']}
    allowed = {(r['dataset'],r['task'],r['method']) for r in scope['cells']}
    seen = set()
    jobs = collections.defaultdict(list)
    for line in reference.read_text(encoding='utf-8').splitlines():
        rec = json.loads(line)
        key = rec['profile'],rec['task'],rec['method']
        if key in seen or key not in allowed or not re.fullmatch('[A-Z0-9]+',key[0]):
            raise ValueError('bad reference key '+str(key))
        seen.add(key)
        jobs[key[0]].append(rec)
    if len(seen)!=491 or len(jobs)!=34 or len(allowed)!=538:
        raise ValueError('incomplete reference')
    code = digest(b''.join(p.read_bytes() for p in sorted(Path(__file__).resolve().parent.glob('*.py'))))
    stats = collections.Counter()
    with output.open('x',encoding='utf-8') as out:
        for p, rows in jobs.items():
            path = samples/(p+'.npz')
            if not path.is_file():
                stats['missing']+=len(rows)
                print('NO_FILE',p,len(rows),flush=True)
                continue
            sha = digest(path.read_bytes())
            if {r['sample'] for r in rows}!={sha}:
                print('DIFFERENT_INPUT',p,flush=True)
                stats['different_samples']+=1
            with np.load(path,allow_pickle=False) as pack:
                data = dict(pack)
            for ref in rows:
                t,m = ref['task'],ref['method']
                rec = dict(task=t,profile=p,method=m,code=code,sample=sha)
                trace = []
                try:
                    if m in tracked:
                        with track_updates(trace):
                            values = cell(p,t,m,data)
                        target = 0 if m in ('CF+CBF','SwitchHybrid') else 2
                        if len(trace)!=target:
                            raise ValueError('unexpected parameter step count')
                        stats['traced']+=1
                        stats['updates']+=len(trace)
                        rec['updates']=trace
                    else:
                        values = cell(p,t,m,data)
                    rec.update(values,status='CANDIDATE_IO')
                except KeyError as exc:
                    expected = ((t,p,m) in [('R19','RD','KBRD'),('R19','RD','KGSF')] and exc.args==('aligned dialogue entities and knowledge graph',)) or (
                                (t,p)==('X08','KS') and exc.args==('KuaiSim and weights',))
                    rec.update(status='BLOCKED' if expected else 'ERROR',error=str(exc)[:120])
                except Exception as exc:
                    rec.update(status='ERROR',error=type(exc).__name__+' '+str(exc)[:120])
                stats[rec['status']]+=1
                keys = ['status','queries','dimensions','distinct','scores','output','error']
                diff = [k for k in keys if rec.get(k)!=ref.get(k)]
                rec['diff']=diff
                if diff:
                    print('DIFF',p,t,m,','.join(diff),rec.get('error',''),flush=True)
                    stats['different_cells']+=1
                if rec['status']=='CANDIDATE_IO':
                    for k in ('scores','output'):
                        stats['same_'+k]+=int(rec[k]==ref.get(k))
                out.write(json.dumps(rec,ensure_ascii=False)+'\n')
                out.flush()
            print('REPLAY',p,len(rows),flush=True)
    stats['outside_reference']=len(allowed)-len(seen)
    print('COMPARE',json.dumps(dict(stats),sort_keys=True))
    output.with_suffix('.json').open('x',encoding='utf-8').write(json.dumps(dict(stats),indent=2)+'\n')
    if stats['ERROR']:return 1
    if stats['missing'] or stats['different_samples'] or stats['different_cells']:return 2
    if (stats['CANDIDATE_IO'],stats['BLOCKED'],stats['traced'],stats['updates'])!=(486,5,92,166):return 1
    return 0

if __name__=='__main__':
    sys.exit(validate(*(Path(x) for x in sys.argv[1:])))
