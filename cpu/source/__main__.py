"""One-command MAG technical session for a local Linux workstation."""
import sys,os,zipfile,hashlib,datetime,shutil,time,signal,subprocess,uuid,traceback
from pathlib import Path
os.umask(0o077)
start=time.time()
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
root=Path.cwd()
if sys.version_info<(3,9) or sys.platform!='linux':sys.exit('Linux + Python 3.9 or newer required.')
if any((root/s).is_symlink() for s in ('logs','scripts','mag8','data')):sys.exit('Unexpected symlink in project folders')
for s in ('logs','scripts','mag8'):(root/s).mkdir(exist_ok=True)
tag=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
log=Path('logs')/('mag8_launcher_'+tag+'.log')
with log.open('x',encoding='utf-8') as out:
    def say(*values):
        print(*values,flush=True);print(*values,file=out,flush=True)
    say('TASK=MAG8_LAUNCH START='+now(),'LOG='+str(log))
    rc=1
    try:
        path=Path(sys.argv[0]).resolve()
        src=path.read_bytes()
        sha=lambda b:hashlib.sha256(b).hexdigest()
        home=Path('scripts')/('mag8_'+sha(src)[:12])
        if home.is_symlink():raise ValueError('installation symlink')
        home.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:raise ValueError('damaged ZIP')
            for n in z.namelist():
                if n.startswith('/') or '..' in Path(n).parts:raise ValueError('ZIP path')
                dst=home/n;dst.parent.mkdir(exist_ok=True,parents=True)
                if dst.is_symlink() or home.resolve() not in dst.resolve().parents:raise ValueError('unsafe path')
                if not dst.exists():
                    with dst.open('xb') as f:f.write(z.read(n))
                if dst.read_bytes()!=z.read(n):raise ValueError('local changes in '+n)
        app=home/'MAG_8H.zip'
        if not app.exists():
            with app.open('xb') as f:f.write(src)
        if app.is_symlink() or app.read_bytes()!=src:raise ValueError('local bundle mismatch')
        say('VERIFIED',str(home),sha(src))
        args=sys.argv[1:]
        if '--fetch' in args:
            args.remove('--fetch')
        else:
            args.append('--offline')
        cmd=[sys.executable,'-I',str(home/'scripts'/'run.py'),str(start),'--no-codex',*args]
        rc=subprocess.call(cmd,stdin=subprocess.DEVNULL)
    except KeyboardInterrupt:rc=130
    except Exception:
        traceback.print_exc(file=out);traceback.print_exc()
    finally:say('END='+now(),'STATUS='+{0:'OK',2:'PARTIAL',130:'STOPPED'}.get(rc,'ERROR'),'EXIT='+str(rc))
    sys.exit(rc)
