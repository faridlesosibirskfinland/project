"""One-command MAG data staging. No installs, science runs, user credentials or promotions."""
import argparse
import concurrent.futures
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import traceback
import uuid
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(ROOT/'MAG_Handoff/app'))
from mag_lock import lock_nowait
from fetch_data import resolve,filehash,why,require,Invalid,Suspended

def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def tag():return datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
def load(path,checksum):
    b=(ROOT/path).read_bytes()
    require(hashlib.sha256(b).hexdigest()==checksum,'DAMAGED_'+path)
    return json.loads(b)

def atomic_json(path,value):
    temp=path.with_name('.'+path.name+'.'+tag())
    with temp.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    # Windows readers can hold the destination without FILE_SHARE_DELETE.
    import time
    for attempt in range(9):
        try:
            os.replace(temp,path)
            return
        except PermissionError:
            if os.name!='nt' or attempt==8:raise
            time.sleep(.025*(attempt+1))

def extra_info(p):
    base=ROOT/'data/manual'/p
    if not base.is_dir() or base.is_symlink():return 'MISSING',{}
    files={f.name:f for f in base.iterdir() if f.name!='SHA256SUMS' and not f.name.startswith('.')
           and f.is_file() and not f.is_symlink()}
    if not files:return 'MISSING',{}
    hashes={}
    for name,file in files.items():
        if file.stat().st_size==0:return 'EMPTY_FILE',{}
        with file.open('rb') as f:
            if f.read(500).lstrip().lower().startswith((b'<!doctype html',b'<html')):return 'HTML_NOT_DATA',{}
            f.seek(0)
            hashes[name]=filehash(f)
    manifest=base/'SHA256SUMS'
    if not manifest.is_file() or manifest.is_symlink():return 'UNPINNED',hashes
    if manifest.stat().st_size>4*1024**2:return 'INVALID_MANIFEST',hashes
    rows=manifest.read_text(encoding='utf-8-sig').splitlines()
    expected={s[66:]:s[:64].lower() for s in rows if re.fullmatch(r'[0-9a-fA-F]{64} [ *].+',s)}
    if len(expected)!=len(rows) or expected!=hashes:return 'DIGEST_MISMATCH',hashes
    return 'HASH_OK_REVIEW_REQUIRED',hashes

class Manager:
    def __init__(self,args,emit,label):
        self.transfer=resolve
        netpath=ROOT/'MAG_REAL/scripts'
        if not args.offline and (netpath/'net_issue1.py').is_file():
            sys.path.insert(0,str(netpath))
            import fetch_data
            from net_issue1 import Network
            network=Network(fetch_data,emit,False)
            fetch_data.connect=network.connect
            self.transfer=network.transfer
        self.label=label
        self.emit=emit
        self.args=args
        self.db=load('checked/inputs.json','41a09fa5a83f3debf197d8bdeb55da3c73e67a8ed987d113a0885f010af3dbd2')
        self.spec=load('checked/scope.json','370725f8f1aff533059bd266c85c6953fb65583f3a76e9edcb67755e8a765868')
        self.arrays=load('audit/npz_arrays.json','4164164261e364d701a1dce9d66db83076329cc2ae3ebfcbbb7024057b1c33de')
        require(set(self.db['profiles'])==set(self.arrays),'DATA_ARRAY_COVERAGE')
        require(set(self.db['profiles'])|set(self.db['pending'])==set(self.spec['dataset_profiles']),'PROFILE_COVERAGE')
        self.data=ROOT/'data'
        self.cache=self.data/'mag_verified_cache'
        self.samples=self.data/'samples'
        for folder in (self.data,self.cache,self.samples,self.data/'manual',ROOT/'reports'):
            require(not folder.is_symlink(),'INVALID_DATA_DIR')
            folder.mkdir(exist_ok=True)
        self.out=ROOT/'reports'/label
        self.out.mkdir()
        self.status=ROOT/'reports/data_status.json'
        self.local=list(args.cache)
        parent=ROOT.parent
        for home in (ROOT,parent):
            if home==ROOT or (home/'PROJECT_CONTEXT.md').is_file() or (home/'AGENTS.md').is_file():
                if home!=ROOT:self.local.append(home/'data/mag_verified_cache')
                self.local.append(home/'mag8/cache')
        self.lock=threading.Lock()
        self.records={}
        self.extra={}
        self.prepared={}
        self.active={}
        self.probe=None
        self.runtime_missing=[pkg for pkg in ('numpy','scipy','torch','lightgbm') if importlib.util.find_spec(pkg) is None]
        self.tasks={}
        for row in self.spec['cells']:
            self.tasks.setdefault(row['dataset'],[]).append(row)
        with (ROOT/'reports/inputs_needed.csv').open(encoding='utf-8-sig') as f:
            self.actions={r['profile']:r['action'] for r in csv.DictReader(f)}
        self.links=json.loads((ROOT/'scripts/manual_sources.json').read_text(encoding='utf-8'))
    def state(self,phase):
        rows=[]
        for p,meta in self.spec['dataset_profiles'].items():
            files=self.db['profiles'].get(p,[])
            incomplete=[n for n in files if not self.records.get(n,{}).get('verified')]
            covered=bool(files) and not incomplete
            profile='NEEDS_SOURCE' if not files else 'FILES_OK' if covered else 'INCOMPLETE'
            if covered and p in ('KS','RD'):profile='NEEDS_COMPONENT'
            supported=sum(int(covered and c['task']!='X08' and c['method'] not in ('KBRD','KGSF')) for c in self.tasks[p])
            rows.append(dict(profile=p,label=meta['label'],state=profile,files_ok=covered,
                required=len(files),missing=', '.join(incomplete),cells=len(self.tasks[p]),supported=supported,
                sample=self.prepared.get(p,'—'),action=self.actions.get(p,''),source=self.links.get(p,''),
                extra=self.extra.get(p,{}).get('status','')))
        return dict(run=self.label,time=now(),phase=phase,online=not self.args.offline,profiles=rows,
            files=list(self.records.values()),active=dict(self.active),verified=sum(int(r['verified']) for r in self.records.values()),
            copied=sum(int(r['state']=='IMPORTED') for r in self.records.values()),
            fetched=sum(int(r['state']=='DOWNLOADED') for r in self.records.values()),
            planned_files=len(self.db['files']),planned_profiles=len(rows),base_profiles=sum(r['files_ok'] for r in rows),
            prepared=sum(r['sample']=='ARRAYS_OK' for r in rows),supported=sum(r['supported'] for r in rows),
            probe=self.probe,runtime_missing=self.runtime_missing,science='NOT_EVALUATED',init='INCOMPLETE')
    def publish(self,phase='FILES'):
        state=self.state(phase)
        atomic_json(self.status,state)
        return state
    def progress(self,name,current,maximum):
        with self.lock:
            self.active[name]=[current,maximum]
            self.emit('TRANSFER',name,current,maximum)
            self.publish()
    def obtain(self,n):
        rec=dict(name=n,verified=False,bytes=self.db['files'][n]['size'])
        try:
            path,state,scheme=self.transfer(n,self.db,self.cache,self.local,not self.args.offline,self.progress)
            rec.update(state=state,verified=True,scheme=scheme,saved=path.name,bytes=path.stat().st_size)
        except Suspended:
            self.emit('TRANSFER_STOPPED',n)
            raise
        except Exception as e:
            rec.update(state='FAILED',error=why(e))
        with self.lock:
            self.records[n]=rec
            self.active.pop(n,None)
            self.emit('FILE',n,rec['state'],rec.get('error',rec.get('scheme','-')))
            self.publish()
    def process(self,cmd,timeout=None):
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
        expired=threading.Event()
        def kill():
            expired.set()
            p.kill()
        timer=threading.Timer(timeout,kill) if timeout else None
        if timer:timer.start()
        try:
            for line in p.stdout:
                self.emit(line.rstrip().replace(str(ROOT)+os.sep,'').replace(str(Path.home())+os.sep,'~/'))
            return p.wait() if not expired.is_set() else 124
        finally:
            if timer:timer.cancel()
            if p.poll() is None:p.kill();p.wait()
    def prepare(self):
        try:
            import numpy
            sys.path.insert(0,str(ROOT/'checked/scripts'))
            from arrays import fingerprints
            self.emit('NUMPY',numpy.__version__)
        except ImportError:
            self.emit('NO_NUMPY','files were checked, samples skipped')
            return
        for p,names in self.db['profiles'].items():
            if not all(self.records[n]['verified'] for n in names):continue
            f=self.samples/(p+'.npz')
            self.emit('PREPARE',p)
            try:
                require(not f.is_symlink(),'BAD_SAMPLE_PATH')
                if f.is_file() and fingerprints(self.samples,[p])[p]==self.arrays[p]:
                    state='ARRAYS_OK'
                    self.emit('REUSE',p)
                else:
                    # Only publish a new file after validating every array.
                    tmp=self.out/'work'
                    tmp.mkdir(exist_ok=True)
                    new=tmp/f.name
                    args=[sys.executable,'-I','-B','-u','-X','utf8',ROOT/'checked/scripts/samples.py',p,new]
                    args.extend(self.cache/self.records[k]['saved'] for k in names)
                    rc=self.process(args,timeout=420)
                    require(rc==0,'PREPARE_EXIT_'+str(rc))
                    require(fingerprints(tmp,[p])[p]==self.arrays[p],'ARRAY_MISMATCH')
                    if f.exists():f.rename(self.samples/(p+'.old_'+self.label))
                    os.replace(new,f)
                    state='ARRAYS_OK'
            except Exception as e:state=why(e)
            self.prepared[p]=state
            self.emit('PROFILE',p,state)
            self.publish('PREPARE')
    def run(self):
        if self.runtime_missing:self.emit('PROBE_DEPENDENCIES_MISSING',*self.runtime_missing)
        self.publish()
        names=sorted(self.db['files'],key=lambda x:-self.db['files'][x]['size'])
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(self.obtain,names))
        for p in self.actions:
            status,hashes=extra_info(p)
            self.extra[p]=dict(status=status,sha256=hashes)
            self.emit('SUPPLEMENT',p,status)
        atomic_json(self.out/'manual.json',self.extra)
        if not self.args.files_only:self.prepare()
        status=self.state('SUMMARY')
        issues=any(not r['verified'] for r in self.records.values()) or any(v!='ARRAYS_OK' for v in self.prepared.values())
        issues|=any(r['status'] in ('DIGEST_MISMATCH','EMPTY_FILE','HTML_NOT_DATA','INVALID_MANIFEST') for r in self.extra.values())
        if self.args.probe:
            if len(self.prepared)==len(self.db['profiles']) and not issues and not self.runtime_missing:
                self.publish('PROBE')
                test=ROOT/'evidence/MAG_PROGRAMMER_CHECKED.zip'
                require(hashlib.sha256(test.read_bytes()).hexdigest()=='39754fd65841548b91635753dac45225a77db2bcd86d222794351d3428544ce5','BROKEN_CHECKED_ZIP')
                import zipfile
                with zipfile.ZipFile(test) as z:
                    for f in (ROOT/'checked/scripts').glob('*.py'):
                        matches=[n for n in z.namelist() if n=='checked/scripts/'+f.name]
                        require(len(matches)==1 and z.read(matches[0])==f.read_bytes(),'ARCHIVED_PROBE_DIFFERS_'+f.name)
                if os.name=='nt':test=ROOT/'scripts/checked_utf8.py'
                self.probe=self.process([sys.executable,'-I','-B','-u','-X','utf8',test,'--samples',self.samples,'--example',self.cache/'demoCR.txt'])
                issues|=self.probe not in (0,2)
            else:
                self.emit('PROBE_SKIPPED','validated inputs and all CPU dependencies required')
                self.probe='SKIPPED'
        phase='ERROR' if issues and not self.args.offline else 'PARTIAL'
        if issues and self.args.offline:
            fatal=any(r.get('error','NO_LOCAL_FILE')!='NO_LOCAL_FILE' for r in self.records.values())
            fatal|=any(v!='ARRAYS_OK' for v in self.prepared.values()) or self.probe not in (None,0,2,'SKIPPED')
            fatal|=any(r['status'] in ('DIGEST_MISMATCH','EMPTY_FILE','HTML_NOT_DATA','INVALID_MANIFEST') for r in self.extra.values())
            if fatal:phase='ERROR'
        if not issues and status['verified']==len(names) and self.probe in (None,0):
            phase='REGISTRY_OK'
        state=self.publish(phase)
        atomic_json(self.out/'status.json',state)
        for key in ('profiles','files'):
            values=state[key]
            with (self.out/(key+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=sorted({k for r in values for k in r}))
                w.writeheader();w.writerows(values)
        self.emit('VERIFIED',state['verified'],'/',len(names),'DOWNLOADED',state['fetched'],'IMPORTED',state['copied'],
                  'BASE_INPUTS',state['base_profiles'],'/41','ARRAYS_OK',state['prepared'],'SUPPORTED_KEYS',state['supported'],'/538')
        self.emit('REPORT='+self.out.relative_to(ROOT).as_posix()+'/status.json')
        # This exit code covers the file operation, never scientific readiness.
        return {'ERROR':1,'REGISTRY_OK':0,'PARTIAL':2}[phase]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--cache',type=Path,action='append',default=[])
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--files-only',action='store_true')
    group.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    label='mag_data_'+tag()
    (ROOT/'logs').mkdir(exist_ok=True)
    file=ROOT/'logs'/(label+'.log')
    rc=1
    with file.open('x',encoding='utf-8') as log:
        def emit(*values):
            print(*values,flush=True)
            print(*values,file=log,flush=True)
        emit('TASK=MAG_DATA START='+now(),'LOG='+file.relative_to(ROOT).as_posix(),'PYTHON='+sys.version.split()[0])
        lock=(ROOT/'logs/.mag_data.lock').open('a+b')
        m=None
        try:
            lock_nowait(lock)
            m=Manager(args,emit,label)
            rc=m.run()
        except BlockingIOError:emit('BUSY')
        except KeyboardInterrupt:
            rc=130
            if m:m.publish('INTERRUPTED')
        except Exception:
            emit(traceback.format_exc().replace(str(ROOT)+os.sep,'').replace(str(Path.home())+os.sep,'~/'))
            if m:m.publish('ERROR')
        finally:
            emit('END='+now(),'STATUS='+{0:'REGISTRY_OK',1:'ERROR',2:'PARTIAL',130:'INTERRUPTED'}.get(rc,'UNKNOWN'),'SCOPE=PARTIAL SCIENCE=NOT_EVALUATED','EXIT='+str(rc))
            lock.close()
    return rc

if __name__=='__main__':sys.exit(main())
