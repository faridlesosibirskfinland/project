"""Bounded local controller, only immutable code is executed outside Codex."""
import argparse, csv, contextlib, collections, datetime, fcntl, hashlib, io, json, os, platform
from pathlib import Path
import re, shutil, signal, subprocess, sys, threading, time, traceback, uuid, zipfile, queue
ROOT=Path.cwd()
SRC=Path(__file__).resolve().parent
KIT=SRC.parent
APP=KIT/'MAG_8H.zip'
SCOPE=json.loads((KIT/'scope.json').read_text(encoding='utf8'))
INPUTS=json.loads((KIT/'inputs.json').read_text(encoding='utf8'))
TIERS=json.loads((KIT/'tiers.json').read_text(encoding='utf8'))
CLOCK=lambda:time.clock_gettime(getattr(time,'CLOCK_BOOTTIME',time.CLOCK_MONOTONIC))
STOP=False
CHILD=None
def stamp():return datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(data):return hashlib.sha256(data).hexdigest()
def write(p,b):
    if p.is_symlink():raise ValueError('symlink '+p.name)
    tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('xb') as f:
        f.write(b if isinstance(b,bytes) else b.encode('utf8'));f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def dump(p,v):write(p,json.dumps(v,ensure_ascii=False,indent=2))
def lines(p):
    if p.is_file():
        for l in p.read_text(encoding='utf8').splitlines():
            try:yield json.loads(l)
            except ValueError:print('IGNORED INCOMPLETE RECORD',p.name)
def table(path,items):
    out=io.StringIO(newline='')
    if items:
        w=csv.DictWriter(out,fieldnames=items[0]);w.writeheader();w.writerows(items)
    write(path,out.getvalue().encode('utf-8-sig'))
def safe_event(msg):
    try:v=json.loads(msg)
    except Exception:
        low=msg.lower()
        for w in ('usage limit','rate limit','unauthorized','not logged','sandbox','authentication','permission denied','unknown option','unexpected argument','login','network'):
            if w in low:return 'CODEX_DIAGNOSTIC '+w
        return ''
    kind=v.get('type','')
    if kind=='turn.completed':return 'CODEX_DONE '+str({k:n for k,n in v.get('usage',{}).items() if isinstance(n,int)})
    if kind in ('turn.failed','error'):
        text=str(v).lower()
        reason=next((k for k in ('usage limit','rate limit','authentication','sandbox','approval','model','not logged','quota','login','network','timeout') if k in text),'unclassified')
        return 'CODEX_ERROR '+reason
    if kind=='item.completed':
        item=v.get('item',{});return 'CODEX_STEP '+str(item.get('type',''))[:28]+' '+str(item.get('exit_code',''))[:8]
    return ''
def stop(signum=None,frame=None):
    global STOP
    STOP=True
def left():return min(DEADLINE-time.time(),MAXCLOCK-CLOCK())
def halted():return STOP or (job/'STOP').exists() or left()<=0
def terminate(proc):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try:os.killpg(proc.pid,sig)
        except ProcessLookupError:break
        try:proc.wait(timeout=2)
        except subprocess.TimeoutExpired:pass
    if proc.poll() is None:proc.kill();proc.wait()
class Tee:
    def __init__(self,a,b):self.a=a;self.b=b
    def write(self,text):
        self.b.write(text);self.b.flush()
        try:self.a.write(text);self.a.flush()
        except (BrokenPipeError,OSError):pass
        return len(text)
    def flush(self):self.b.flush()
def launch(label,argv,sec,cwd=ROOT,prompt=None,quiet=False):
    global CHILD
    if halted():return 124,''
    limit=CLOCK()+min(sec,left())
    logfile=Path('logs')/('mag8_'+label+'_'+stamp()+'.log')
    output=[];code=1
    with logfile.open('x',encoding='utf8') as log:
        def emit(s):print(s,file=log,flush=True);print(s,flush=True)
        emit('TASK='+label+' START='+now()+' LOG='+str(logfile))
        try:
            proc=subprocess.Popen([str(s) for s in argv],cwd=cwd,stdin=subprocess.PIPE if prompt else subprocess.DEVNULL,
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True,env=ENV)
            CHILD=proc
            q=queue.Queue()
            def reader():
                try:
                    for raw in proc.stdout:
                        text=raw.decode('utf8','replace').strip()
                        if prompt:text=safe_event(text)
                        else:
                            text=re.sub(r'https?://\S+','[source]',text)[:400]
                        if text:q.put(text)
                finally:q.put(None)
            th=threading.Thread(target=reader,daemon=True);th.start()
            if prompt:
                try:proc.stdin.write(prompt.encode('utf8'));proc.stdin.close()
                except BrokenPipeError:pass
            closed=False
            while not closed or proc.poll() is None:
                if halted() or CLOCK()>=limit:
                    terminate(proc);emit('INTERRUPTED_OR_TIMEOUT');code=124;break
                try:s=q.get(timeout=.3)
                except queue.Empty:continue
                if s is None:closed=True
                else:
                    if not quiet:emit(s)
                    else:print(s,file=log,flush=True)
                    if len(output)<240:output.append(s)
            else:code=proc.wait()
        except (ValueError,OSError) as exc:emit('ERROR '+type(exc).__name__+' '+str(exc)[:120])
        finally:
            if CHILD is not None and CHILD.poll() is None:terminate(CHILD)
            CHILD=None
            emit('END='+now()+' STATUS='+('OK' if code==0 else 'FAILED')+' EXIT='+str(code))
    return code,'\n'.join(output)
def envcheck(p):
    rc,msg=launch('env',[p,'-I',SRC/'env_probe.py'],65)
    if rc==0:
        for l in msg.splitlines():
            if l.startswith('PYREADY='):return json.loads(l.split('=',1)[1])
    return {}
def environment():
    pyenv=base/'cpu_env'
    opts=[]
    for p in (str(pyenv/'bin'/'python'),sys.executable,shutil.which('python3'),'/usr/bin/python3'):
        if not p or not Path(p).exists() or p in [c[1] for c in opts]:continue
        info=envcheck(p)
        if tuple(info.get('ver',[]))<(3,9):continue
        rank=('numpy'in info)*10+('torch'in info)*15+('lightgbm'in info)*3+('pip'in info)
        if rank>=28:return p,info
        opts.append((rank,p,info))
    if halted():return sys.executable,{}
    if not opts:raise RuntimeError('No Python >= 3.9')
    _,p,info=max(opts,key=lambda r:r[0])
    if args.offline:return p,info
    target=pyenv/'bin'/'python'
    if not target.is_file():
        for _,candidate,meta in sorted(opts,key=lambda r:-r[0]):
            if Path(candidate).parent==target.parent:continue
            if pyenv.exists():pyenv=base/('cpu_env_'+stamp());target=pyenv/'bin'/'python'
            if launch('venv',[candidate,'-I','-m','venv','--system-site-packages',str(pyenv)],120)[0]==0:break
        else:return p,info
    test=envcheck(target)
    if not test.get('pip'):return p,info
    cmd=[str(target),'-I','-m','pip','--isolated','--disable-pip-version-check','install','--only-binary=:all:','--no-input','--retries','1','--timeout','45']
    if Path('/etc/ssl/certs/ca-certificates.crt').is_file():cmd+=['--cert','/etc/ssl/certs/ca-certificates.crt']
    if 'numpy' not in test or 'lightgbm' not in test:
        z,_=launch('numeric',cmd+['--index-url','https://pypi.org/simple','numpy>=1.23,<3','lightgbm==4.6.0'],420)
        if z and 'numpy' not in test:launch('numpy',cmd+['--index-url','https://pypi.org/simple','numpy>=1.23,<3'],210)
    if 'torch' not in test:
        version='torch==2.8.0+cpu' if test['ver'][1]<=13 else 'torch>=2.9,<3'
        rc,_=launch('torch',cmd+['--index-url','https://download.pytorch.org/whl/cpu',version],720)
        if rc and test['ver'][1]<=13 and not halted():
            launch('torch_alt',cmd+['--index-url','https://download.pytorch.org/whl/cpu','torch>=2.5,<2.9'],420)
    other=envcheck(target)
    return (str(target),other) if 'numpy' in other else (p,info)
def available(file):
    out=job/'paths'/(file+'.json')
    code,_=launch('input',[PY,'-I',SRC/'download.py',file,cache,local,out,int(args.offline)],330 if not args.offline else 90)
    if code or not out.is_file():return dict(file=file,state='TIMEOUT_OR_FAILED')
    return json.loads(out.read_text())
def load_records():
    found={}
    for file in sorted((job/'progress').glob('*.jsonl')):
        for v in lines(file):
            key=(v['task'],v['profile'],v['method'])
            if key not in found or found[key]['status']!='IO_OK':found[key]=v
    return found
def report(stage):
    index=load_records()
    fixtures=list(lines(job/'unit.jsonl'));examples=list(lines(job/'example.jsonl'))
    by=collections.defaultdict(list);records=[]
    for c in SCOPE['cells']:
        p,m,t=c['dataset'],c['method'],c['task'];r=index.get((t,p,m),{})
        status=r.get('status',reasons.get(p,'PENDING'))
        detail=r.get('error',INPUTS['pending'].get(p,''))
        row=dict(task=t,profile=p,method=m,group=c['group'],level=TIERS[m],state=status,queries=r.get('queries',0),
             unique_scores=r.get('distinct',''),list_sha256=r.get('output',''),scores_sha256=r.get('scores',''),
             sample_sha256=sample_hash.get(p,''),note=detail)
        records.append(row);by[m].append(row)
    ok=[r for r in records if r['state']=='IO_OK']
    if len(records)!=538 or len(by)!=122 or len({(r['task'],r['profile'],r['method']) for r in records})!=538:raise ValueError('incidence mismatch')
    methods=[]
    for m,cells in by.items():
        ready=[r for r in cells if r['state']=='IO_OK']
        unit=any(r['method']==m and r['status']=='UNIT_ONLY' for r in fixtures)
        example=any(r['method']==m and r['status']=='EXAMPLE_ONLY' for r in examples)
        methods.append(dict(method=m,group=cells[0]['group'],level=TIERS[m],observed=len(ready),planned=len(cells),
            real_profiles=' '.join(sorted(set(r['profile'] for r in ready))),unit_check=int(unit),external_example=int(example),
            coverage='ALL_IO' if len(ready)==len(cells) else 'SOME_IO' if ready else 'EXAMPLE_ONLY' if example else 'UNIT_ONLY' if unit else 'NO_SUCCESS'))
    failed_checks=sum(v.get('status')!='UNIT_ONLY' for v in fixtures)+sum(v.get('status')!='EXAMPLE_ONLY' for v in examples)
    stats=dict(auxiliary_failed=failed_checks,run=job.name,stage=stage,started=state['started'],deadline=state['deadline'],updated=now(),seconds_left=max(0,int(left())),
        code_sha256=sha(APP.read_bytes()),python=ENVINFO,platform=platform.system()+' '+platform.machine(),
        profiles_with_io=len({r['profile'] for r in ok}),profiles_listed=41,methods_listed=len(by),
        methods_real=sum(bool(r['observed']) for r in methods),methods_all_cells=sum(r['coverage']=='ALL_IO' for r in methods),
        methods_levels=dict(collections.Counter(r['level'] for r in methods if r['observed'])),
        coverage=dict(collections.Counter(r['coverage'] for r in methods)),method_profile_pairs=len({(r['method'],r['profile']) for r in ok}),
        planned=len(records),io_ok=len(ok),states=dict(collections.Counter(r['state'] for r in records)),rounds=state['rounds'],
        intent='ENGINEERING_ONLY',init='INCOMPLETE')
    table(job/'results'/'cells_538.csv',records);table(job/'results'/'methods_122.csv',methods)
    table(job/'results'/'not_checked.csv',[r for r in records if r['state']!='IO_OK'])
    table(job/'results'/'profiles_41.csv',[dict(profile=p,name=item['label'],planned=sum(r['profile']==p for r in records),
        passed=sum(r['profile']==p for r in ok),state=reasons.get(p,'PENDING'),comment=INPUTS['pending'].get(p,'')) for p,item in SCOPE['dataset_profiles'].items()])
    dump(job/'results'/'summary.json',stats);dump(base/'STATUS.json',stats)
    if sources:dump(job/'results'/'files.json',{k:{a:b for a,b in v.items() if a!='path'} for k,v in sources.items()})
    dump(job/'state.json',state)
    return stats
def archive(stage):
    stats=report(stage)
    final=job/'MAG_RESULT.zip';tmp=job/('packing_'+stamp()+'.zip')
    hashes={}
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:
        def add(f,name):
            if name in hashes or not f.is_file() or f.is_symlink() or f.stat().st_size>8*2**20:return
            b=f.read_bytes();hashes[name]=sha(b);z.writestr(name,b)
        add(APP,'MAG_8H.zip')
        for s in ('README_RU.md','TIERS.md','scope.json','inputs.json','tiers.json'):add(KIT/s,s)
        for f in SRC.glob('*.py'):add(f,'scripts/'+f.name)
        for folder in ('results','progress'):
            for f in (job/folder).iterdir():add(f,folder+'/'+f.name)
        for fname in ('unit.jsonl','example.jsonl','rounds.jsonl','state.json'):add(job/fname,'evidence/'+fname)
        for f in (job/'rounds').glob('*.zip'):add(f,'candidate_rounds/'+f.name)
        for f in (job/'rounds').glob('*.log'):add(f,'candidate_rounds/'+f.name)
        for f in (job/'rounds').glob('*.jsonl'):add(f,'candidate_rounds/'+f.name)
        for f in sorted(Path('logs').glob('mag8_*.log')):
            if f.stat().st_mtime>=state['started']-1 and f.name.startswith('mag8_session_'):add(f,'logs/'+f.name)
        z.writestr('SHA256SUMS',''.join(v+'  '+n+'\n' for n,v in hashes.items()))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or any(sha(z.read(k))!=v for k,v in hashes.items()):raise IOError('archive')
    sys.path.insert(0,str(SRC))
    try:
        from review import verify
        verify(tmp)
    finally:sys.path.pop(0)
    os.replace(tmp,final)
    write(base/'MAG_RESULT.zip',final.read_bytes())
    print('SNAPSHOT',stage,'REAL_METHODS',stats['methods_real'],'/122','CELLS',stats['io_ok'],'/538','ARCHIVE=mag8/MAG_RESULT.zip',flush=True)
    return stats

def baseline():
    controls=job/'results'/'controls.json'
    if not controls.exists():
        rc,_=launch('controls',[PY,'-I',SRC/'checks.py',controls],60)
        if rc and not halted():raise RuntimeError('independent checks failed')
    order=list(INPUTS['profiles'])
    order.sort(key=lambda p:({'ML1':0,'ML20':1,'AB':2,'OR':3,'YC':4,'NY':5,'KA':6,'OB':7,'CD':8,'EP':9,'MB':11,'MS':12}.get(p,10)))
    for p in INPUTS['pending']:reasons[p]='SOURCE_UNCONFIRMED'
    for k in ('unit','example'):
        dest=job/(k+'.jsonl')
        if not dest.is_file() or not (job/(k+'.complete')).exists():
            if dest.exists():dest.rename(dest.with_suffix('.partial_'+stamp()))
            if k=='unit':
                rc,_=launch('contracts',[PY,'-I',SRC/'contracts.py',dest],300)
            else:
                fn='demoCR.txt';sources[fn]=available(fn)
                if 'path' not in sources[fn]:continue
                rc,_=launch('ctr_example',[PY,'-I',SRC/'extra_ctr.py',sources[fn]['path'],dest],180)
            expected='UNIT_ONLY' if k=='unit' else 'EXAMPLE_ONLY'
            checks=list(lines(dest))
            if rc==0 and checks and all(r.get('status')==expected for r in checks):
                write(job/(k+'.complete'),'1')
            else:
                print('AUXILIARY_CHECK_INCOMPLETE', k, 'EXIT', rc)
    for p in order:
        if halted():return
        needed=INPUTS['profiles'][p]
        for name in needed:
            if halted():return
            if name not in sources:sources[name]=available(name)
        if not all('path' in sources[k] for k in needed):
            reasons[p]='INPUT_MISSING';report('INPUT_'+p);continue
        sample=job/'samples'/(p+'.npz');verified=sample.with_suffix('.sha256')
        if not (sample.is_file() and verified.is_file() and sha(sample.read_bytes())==verified.read_text()):
            rc,_=launch('prepare_'+p,[PY,'-I',SRC/'samples.py',p,sample]+[sources[k]['path'] for k in needed],210)
            if rc or not sample.is_file():reasons[p]='PREPARE_FAILED';report('ERROR_'+p);continue
            write(verified,sha(sample.read_bytes()))
        sample_hash[p]=verified.read_text()
        seen=load_records()
        todo=[(r['task'],r['method']) for r in SCOPE['cells'] if r['dataset']==p and seen.get((r['task'],p,r['method']),{}).get('status')!='IO_OK']
        if todo:
            tasks=job/'paths'/(p+'_tasks.json');dump(tasks,todo)
            result=job/'progress'/(stamp()+'_'+p+'.jsonl')
            rc,_=launch('probe_'+p,[PY,'-I',SRC/'probe.py',p,sample,tasks,result],420)
            reasons[p]='LOADED' if not rc else 'INTERRUPTED'
        else:reasons[p]='LOADED'
        stats=report('PROBED_'+p)
        print('PROGRESS',p,stats['methods_real'],'/122',stats['io_ok'],'/538')
        if p in ('ML1','AB','KA','EP','GO','MS'):archive('CHECKPOINT_'+p)

def snapshot(dev):
    files={}
    for path in sorted((dev/'scripts').rglob('*.py')):
        if path.is_symlink() or dev.resolve() not in path.resolve().parents or path.stat().st_size>500000:continue
        if sum(map(len,files.values()))>3*1024**2:break
        files[str(path.relative_to(dev))]=path.read_bytes()
    return files

def improve():
    program=shutil.which('codex')
    if not program:
        print('CODEX_UNAVAILABLE local Python checks retained');return
    rc,ver=launch('cli',[program,'--version'],15)
    if rc:return
    rc,cli=launch('options',[program,'-a','never','exec','--sandbox','workspace-write','--skip-git-repo-check','--ephemeral','--json','--help'],20,quiet=True)
    if rc or '--skip-git-repo-check' not in cli:print('CLI flags unavailable');return
    dev=job/'candidate'
    dev.mkdir(exist_ok=True)
    if not (dev/'scripts').exists():
        (dev/'scripts').mkdir()
        for f in SRC.glob('*.py'):
            if f.name not in ('run.py','download.py'):shutil.copyfile(f,dev/'scripts'/f.name)
        for f in ('scope.json','tiers.json','TIERS.md','GUIDE.md'):shutil.copyfile(KIT/f,dev/f)
        for n in ('AGENTS.md','PROJECT_CONTEXT.md','CURRENT_STATE.md','TODO.md','README_PROJECT_HISTORY.md','ECC/CHATGPT_ADAPTER.md','ECC/PROFILES.md'):
            source=ROOT/n
            if source.is_file() and not source.is_symlink() and source.stat().st_size<=100000:
                target=dev/n;target.parent.mkdir(exist_ok=True);shutil.copyfile(source,target)
    (dev/'samples').mkdir(exist_ok=True)
    for f in (job/'samples').glob('*.npz'):
        if f.stem in sample_hash and not (dev/'samples'/f.name).exists():shutil.copyfile(f,dev/'samples'/f.name)
    (dev/'results').mkdir(exist_ok=True)
    for f in (job/'results').glob('*'):
        target=dev/'results'/f.name
        if not os.path.lexists(target):shutil.copyfile(f,target)
    stages=json.loads((KIT/'rounds.json').read_text())
    if not (dev/'logs').exists():(dev/'logs').mkdir()
    unchanged=0;bad=0
    for j in range(state['rounds'],min(len(stages),args.rounds)):
        if left()<140 or halted():break
        number='%02d'%(j+1)
        before=snapshot(dev)
        budget=min(2300,int(left()-65))
        prompt=(KIT/'PROMPT_RU.md').read_text(encoding='utf8')+'\n\nТекущее задание '+number+'\n'+stages[j]+'\n'
        prompt+='Интерпретатор '+str(PY)+' . Выполни проверку командой '+__import__('shlex').quote(str(PY))+' -I scripts/candidate.py '+number+'. Максимум на этот раунд '+str(budget)+' с. Заверши на 90 секунд раньше.'
        print('AUTORESEARCH',number,'MAX_SECONDS',budget,stages[j][:95])
        rc,msg=launch('codex_'+number,[program,'-a','never','exec','--sandbox','workspace-write','--skip-git-repo-check','--ephemeral','--json','-c','model_reasoning_effort="medium"','-'],budget,cwd=dev,prompt=prompt)
        after=snapshot(dev);changed=sorted(k for k in set(after)|set(before) if after.get(k)!=before.get(k))
        log=dev/'logs'/('candidate_'+number+'.log');out=dev/'logs'/('candidate_'+number+'.jsonl')
        confirmed=False
        for e in [log,out]:
            if e.is_file() and not e.is_symlink() and e.stat().st_size<=2**20 and dev.resolve() in e.resolve().parents:
                shutil.copyfile(e,job/'rounds'/e.name)
        if (job/'rounds'/out.name).exists():
            confirmed=any(r.get('status')=='CANDIDATE_IO' for r in lines(job/'rounds'/out.name))
        valid_snapshot=False
        tested=job/'rounds'/out.name
        if tested.exists():
            try:
                trial=list(lines(tested))
                hashcode=sha(b''.join(after[k] for k in sorted(after) if k.count('/')==1))
                valid_keys={(r['task'],r['dataset'],r['method']) for r in SCOPE['cells'] if r['dataset'] in sample_hash}
                keys={(r['task'],r['profile'],r['method']) for r in trial}
                valid_snapshot=(confirmed and valid_keys==keys and len(keys)==len(trial)
                    and all(r.get('code')==hashcode and r.get('sample')==sample_hash[r['profile']] for r in trial)
                    and all(r.get('status') in ('BLOCKED','CANDIDATE_IO') for r in trial)
                    and after.get('scripts/candidate.py')==(SRC/'candidate.py').read_bytes())
            except (TypeError,KeyError,ValueError):valid_snapshot=False
        snap=job/'rounds'/('changes_'+number+'.zip')
        if changed and not snap.exists():
            with zipfile.ZipFile(snap,'x',zipfile.ZIP_DEFLATED) as z:
                for n,b in after.items():z.writestr(n,b)
                z.writestr('REVIEW_REQUIRED.txt','Candidate only. Verify code and tests before integration. No automatic promotion.')
        record=dict(timestamp=now(),round=number,code=rc,change=changed,task=stages[j],has_candidate_output=confirmed,consistent_records=valid_snapshot,review='REQUIRED')
        with (job/'rounds.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        state['rounds']=j+1
        archive('CODEX_'+number)
        unchanged=unchanged+1 if not changed else 0
        bad=bad+1 if rc!=0 else 0
        if bad>=2 or unchanged>=2 or any(w in msg for w in ['usage limit','rate limit','unauthorized','not logged','authentication','quota','permission denied']):
            print('CODEX_STOP: CLI limit, repeated errors or no code progress. See logs.');break
def main():
    global PY,ENVINFO,job,state,DEADLINE,MAXCLOCK,base,cache,local,ENV,reasons,sample_hash,sources,args
    parser=argparse.ArgumentParser(description='MAG: only engineering runs, never research metrics.')
    parser.add_argument('--offline',action='store_true',help='No downloads, installations or Codex.')
    parser.add_argument('--no-codex',action='store_true')
    parser.add_argument('--new',action='store_true',help='Explicitly create a new bounded session.')
    parser.add_argument('--rounds',type=int,default=10,choices=range(11))
    parser.add_argument('--minutes',type=int,choices=range(1,481),default=480,metavar='1..480')
    parser.add_argument('--cache',type=Path,default=Path('data/mag_verified_cache'))
    args=parser.parse_args(sys.argv[2:])
    args.no_codex=True
    started=float(sys.argv[1])
    os.umask(0o077)
    ENV=dict(os.environ)
    if Path('/etc/ssl/certs/ca-certificates.crt').is_file():
        ENV.setdefault('SSL_CERT_FILE','/etc/ssl/certs/ca-certificates.crt')
    ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',PIP_NO_INPUT='1')
    base=ROOT/'mag8'
    local=base/'cache';cache=args.cache.resolve()
    if local.is_symlink():raise ValueError('unexpected cache symlink')
    local.mkdir(exist_ok=True);entry=base/'active.json'
    if args.new or not entry.exists():
        job=base/('session_'+stamp());job.mkdir()
        state=dict(started=started,deadline=started+min(args.minutes*60,28800),release=sha(APP.read_bytes()),rounds=0)
        dump(job/'state.json',state);dump(entry,dict(name=job.name))
    else:
        n=json.loads(entry.read_text())['name']
        if not re.fullmatch('session_[0-9_]+[0-9a-f]{8}',n):raise ValueError('session id')
        job=base/n
        if job.is_symlink():raise ValueError('unexpected session symlink')
        state=json.loads((job/'state.json').read_text())
        if state['release']!=sha(APP.read_bytes()):raise ValueError('Different version. Use --new to preserve the previous run.')
        if state.get('done') and (job/'MAG_RESULT.zip').is_file() and (job/'archive.sha256').is_file() and sha((job/'MAG_RESULT.zip').read_bytes())==(job/'archive.sha256').read_text():
            if not (base/'MAG_RESULT.zip').is_file() or sha((base/'MAG_RESULT.zip').read_bytes())!=(job/'archive.sha256').read_text():write(base/'MAG_RESULT.zip',(job/'MAG_RESULT.zip').read_bytes())
            print('ALREADY_FINISHED mag8/MAG_RESULT.zip');return state['code']
        if (job/'STOP').exists():(job/'STOP').rename(job/('STOP_'+stamp()))
    reserve=min(150,args.minutes*5)
    DEADLINE=min(state['deadline'],started+args.minutes*60)-reserve
    MAXCLOCK=CLOCK()+max(0,DEADLINE-time.time())
    print('WORK',job.relative_to(ROOT),'LIMIT',datetime.datetime.fromtimestamp(state['deadline']).astimezone().isoformat(),'RESERVE',reserve)
    for n in ['paths','progress','samples','rounds','results']:(job/n).mkdir(exist_ok=True)
    reasons={};sources={};sample_hash={};ENVINFO={}
    if (job/'results'/'profiles_41.csv').exists():
        for r in csv.DictReader((job/'results'/'profiles_41.csv').read_text(encoding='utf-8-sig').splitlines()):reasons[r['profile']]=r['state']
    if (job/'results'/'cells_538.csv').exists():
        for r in csv.DictReader((job/'results'/'cells_538.csv').read_text(encoding='utf-8-sig').splitlines()):
            if r['sample_sha256']:sample_hash[r['profile']]=r['sample_sha256']
    archive('START')
    if halted():print('Budget exhausted');archive('TIME_LIMIT');return 2
    inhibit=None
    if shutil.which('systemd-inhibit') and Path('/run/dbus/system_bus_socket').exists():
        try:
            inhibit=subprocess.Popen(['systemd-inhibit','--what=sleep:idle','--mode=block','--why=MAG bounded technical check','sleep',str(max(1,int(left())))],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
            time.sleep(.25);print('SLEEP_INHIBIT_REQUEST',inhibit.poll() is None)
        except OSError:print('Use mains power and keep lid open.')
    code=1
    try:
        PY,ENVINFO=environment()
        if halted():
            archive('STOPPED' if STOP else 'TIME_LIMIT')
            return 130 if STOP else 2
        if 'numpy' not in ENVINFO:raise RuntimeError('No usable NumPy. See env, numeric and venv logs.')
        print('INTERPRETER',PY,'VERSIONS',ENVINFO)
        baseline()
        archive('BASELINE')
        if not (args.offline or args.no_codex or not args.rounds or halted()):
            try:improve()
            except Exception:
                print('CODEX_STAGE_FAILED. Baseline retained.')
                traceback.print_exc()
        paused=STOP or (job/'STOP').exists()
        stage='STOPPED' if paused else 'TIME_LIMIT' if halted() else 'FINISHED'
        summary=report(stage)
        code=130 if paused else 0 if summary['io_ok']==538 and not summary['auxiliary_failed'] else 2
        state['done']=not paused;state['code']=code
        stats=archive(stage)
        write(job/'archive.sha256',sha((job/'MAG_RESULT.zip').read_bytes()))
        print(json.dumps(stats,ensure_ascii=False))
        return code
    except Exception:
        archive('ERROR');raise
    finally:
        if inhibit and inhibit.poll() is None:terminate(inhibit)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGHUP,stop)
    lock=Path('mag8/lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit('Already running. Check mag8/STATUS.json')
    logfile=Path('logs')/('mag8_session_'+stamp()+'.log')
    with logfile.open('x',encoding='utf8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        print('TASK=MAG8 START='+now(),'LOG='+str(logfile))
        rc=1
        try:rc=main()
        except Exception:traceback.print_exc()
        finally:print('END='+now(),'STATUS='+{0:'OK',2:'PARTIAL',130:'STOPPED'}.get(rc,'ERROR'),'EXIT='+str(rc))
        sys.exit(rc)
