"""Check supplemental methods on real registered sources without launching a scientific trial."""
import sys,os,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/p) for p in ('MAG_REAL/scripts','checked/scripts','scripts','MAG_Handoff/app')]
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import real_inputs as addons
from measure import measure
import samples, fetch_data
from boot import read,need,sha
reg=read(root/'checked/inputs.json')
reg['files'].update(addons.FILES)
passed=set()
for profile,(label,names,task,methods) in addons.EXTRA.items():
    try:
        paths=[fetch_data.resolve(n,reg,root/'data/mag_verified_cache',[],False,print)[0] for n in names]
        d=addons.prepare(profile,paths,samples.make('RD',paths[:1]) if profile=='RDG' else None)
        print(profile,'SHAPE',d['mask'].shape,flush=True)
        for m in methods:
            try:
                result=measure(profile,task,m,d)
                print(profile,m,result['split'],result['ms'],flush=True)
                passed.add(m)
            except Exception:
                traceback.print_exc()
    except Exception:
        traceback.print_exc()
need(len(passed)==19,'MISSING_REAL_METHODS')
