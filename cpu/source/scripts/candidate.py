"""Rerun the selected candidate, using locally prepared real inputs only. No scientific runs."""
import sys,os,traceback,datetime,hashlib,json,uuid,time
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import numpy as np
from probe import cell
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
root=src.parent;logdir=root/'logs';logdir.mkdir(exist_ok=True)
tag=sys.argv[1]
if not tag.isdigit():raise ValueError('numeric round')
prefix=logdir/('candidate_'+tag)
if prefix.with_suffix('.log').exists():
    prefix=logdir/('candidate_'+tag+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8])
scope=json.loads((root/'scope.json').read_text())
rc=1
with prefix.with_suffix('.log').open('x') as log, prefix.with_suffix('.jsonl').open('x') as out:
    def emit(msg):print(msg,flush=True);print(msg,file=log,flush=True)
    emit('TASK=CANDIDATE_'+tag+' START='+now())
    count=fail=blocked=0
    try:
        version=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(src.glob('*.py')))).hexdigest()
        for p in scope['dataset_profiles']:
            file=root/'samples'/(p+'.npz')
            if not file.is_file():continue
            with np.load(file,allow_pickle=False) as pack:data=dict(pack)
            dataset=hashlib.sha256(file.read_bytes()).hexdigest()
            for row in scope['cells']:
                if row['dataset']!=p:continue
                t,m=row['task'],row['method']
                rec=dict(task=t,profile=p,method=m,code=version,sample=dataset)
                try:rec.update(cell(p,t,m,data));rec['status']='CANDIDATE_IO';count+=1
                except (KeyError,ImportError,NotImplementedError) as e:
                    rec.update(status='BLOCKED',error=str(e)[:120]);blocked+=1
                except Exception as e:
                    rec.update(status='CANDIDATE_ERROR',error=str(e)[:120]);fail+=1
                    emit('ERROR '+str((p,t,m,type(e).__name__)))
                out.write(json.dumps(rec,ensure_ascii=False)+'\n');out.flush()
        emit('CANDIDATE_IO=%d BLOCKED=%d ERROR=%d'%(count,blocked,fail))
        rc=1 if fail or not count else 2 if blocked or count<len(scope['cells']) else 0
    except Exception:emit(traceback.format_exc())
    finally:emit('END='+now()+' STATUS='+('OK' if rc==0 else 'PARTIAL' if rc==2 else 'ERROR')+' EXIT='+str(rc))
sys.exit(rc)
