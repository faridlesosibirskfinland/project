"""Portable launcher for an unpacked MAG release. No network activity at startup."""
import contextlib
import datetime
import hashlib
import os
from pathlib import Path, PurePosixPath
import runpy
import subprocess
import sys
import threading
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'MAG_Handoff'
GUARD = threading.RLock()


def clock():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log
    def write(self, text):
        with GUARD:
            try:
                self.stream.write(text)
                self.stream.flush()
            except (OSError, UnicodeError):
                pass
            safe = text.replace(str(ROOT) + os.sep, '').replace(str(Path.home()) + os.sep, '~/')
            self.log.write(safe)
            self.log.flush()
        return len(text)
    def flush(self):
        with GUARD:
            self.log.flush()
    def __getattr__(self, name):
        return getattr(self.stream, name)


def verify(full=False):
    import sqlite3
    import ssl
    import zipfile
    if sys.version_info < (3, 9):
        raise RuntimeError('Python 3.9+ required')
    print('PYTHON',sys.version.split()[0], 'OS',sys.platform,'SQLITE',sqlite3.sqlite_version,
          'UTF8',sys.flags.utf8_mode,'RUNTIME','embedded' if Path(sys.executable).parent==ROOT/'runtime' else 'external')
    if not (ROOT/'SHA256SUMS').is_file():
        raise RuntimeError('Extract the full MAG_WINDOWS.zip into a new local folder first.')
    files = (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    checked = 0
    for line in files:
        name = line[66:]
        if not full and not name.startswith(('MAG_Handoff/app/', 'MAG_Handoff/web/', 'scripts/', 'runtime/')):
            continue
        rel = PurePosixPath(name)
        if not name or ':' in name or '\\' in name or rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe file name in SHA256SUMS')
        f = ROOT / name
        if not f.is_file() or f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=line[:64]:
            if full:
                raise ValueError('Missing or changed file: ' + name)
            if not f.is_file():
                raise FileNotFoundError('Extract all files. Missing: ' + name)
            print('LOCAL_CHANGE',name)
        checked += 1
    if not checked:
        raise ValueError('Empty SHA256SUMS')
    print('FILES_CHECKED',checked,'SCOPE','release' if full else 'startup')


def child(script, args):
    cmd=[sys.executable,'-I','-X','utf8','-B','-u',str(script),*args]
    with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          encoding='utf-8',errors='replace') as p:
        try:
            for line in p.stdout:
                print(line,end='')
            return p.wait()
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()


def main():
    os.chdir(ROOT)
    if os.name!='nt':
        os.umask(0o077)
    args = sys.argv[1:]
    mode = {'--check':'check','--data':'data'}.get(args[0] if args else '', 'web')
    label = 'mag_windows_'+mode+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]+'.log'
    directory=ROOT/'logs'
    try:
        directory.mkdir(exist_ok=True)
        log=(directory/label).open('x',encoding='utf-8')
    except OSError:
        import tempfile
        directory=Path(tempfile.gettempdir())
        log=(directory/label).open('x',encoding='utf-8')
    display=directory/label if directory!=ROOT/'logs' else Path('logs')/label
    rc=1
    with log, contextlib.redirect_stdout(Tee(sys.stdout,log)), contextlib.redirect_stderr(Tee(sys.stderr,log)):
        print('TASK=MAG_'+mode.upper(),'START='+clock(),'LOG='+str(display))
        try:
            if directory!=ROOT/'logs':
                raise PermissionError('Cannot write logs. Extract to a writable local folder.')
            sys.path.insert(0,str(ROOT/'scripts'))
            from repair_checkout import normalize
            normalize(ROOT)
            verify(mode=='check')
            if mode=='check':
                rc=child(ROOT/'scripts/verify_field.py',[])
                if rc==0:rc=child(ROOT/'scripts/check_portable.py',[])
                if rc==0:rc=child(APP/'tests/verify.py',args[1:])
            elif mode=='data':
                rc=child(ROOT/'scripts/mag_data.py',args[1:])
            else:
                print('Keep this window open. Press Ctrl+C here to stop the server.')
                if not any(x=='--port' or x.startswith('--port=') for x in args):
                    args=['--port','0',*args]
                entry=ROOT/'MAG_REAL/scripts'/('boot.py' if os.name=='nt' else 'webapp.py')
                sys.argv=[str(entry),*args]
                runpy.run_path(sys.argv[0],run_name='__main__')
                rc=0
        except KeyboardInterrupt:
            rc=130
        except SystemExit as exc:
            rc=exc.code if isinstance(exc.code,int) else 1
        except Exception:
            traceback.print_exc()
        finally:
            state={0:'PASS',3:'BUSY',130:'INTERRUPTED'}.get(rc,'PARTIAL' if rc==2 and mode=='data' else 'ERROR')
            print('END='+clock(),'STATUS='+state,'EXIT='+str(rc))
            if rc:print('SEND_LOG='+str(display))
    return rc

if __name__=='__main__':
    sys.exit(main())
