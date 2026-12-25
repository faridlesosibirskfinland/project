"""Portable launcher for an unpacked MAG project. No execution of experiments on startup."""
from datetime import datetime
import hashlib
import os
from pathlib import Path,PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
import traceback
import uuid
import zipfile

def check(ok,why):
    if not ok: raise ValueError(why)
def digest(b):
    return hashlib.sha256(b).hexdigest()

def unpack(file,where,emit,only):
    with zipfile.ZipFile(file) as z:
        names=z.namelist()
        check(len(names)==len(set(names)) and sum(f.file_size for f in z.infolist())<80*1024**2,'Invalid archive')
        manifest=z.read('SHA256SUMS')
        lines=manifest.decode('utf-8').splitlines()
        expected={r[66:]:r[:64] for r in lines}
        check(len(lines)==len(names)-1==len(expected) and set(names)==set(expected)|{'SHA256SUMS'},'Incorrect file inventory')
        for n,h in expected.items():
            p=PurePosixPath(n)
            check(str(p)==n and not p.is_absolute() and ':' not in n and '..' not in p.parts and '\\' not in n and not stat.S_ISLNK(z.getinfo(n).external_attr>>16),'Unsafe path')
            check(digest(z.read(n))==h,'Checksum error '+n)
        emit('ARCHIVE_OK',len(expected),'FILES')
        if only:return
        if where.exists():
            check(where.is_dir() and not where.is_symlink(),'Invalid target')
            for n in names:
                path=where/n
                check(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(where.resolve()),'Missing or unsafe file '+n)
                check(path.read_bytes()==z.read(n),'Сохранена локальная версия '+n+'. Запустите распакованную копию через START_MAG.cmd (Windows) или bash scripts/start_mag.sh (Linux) или используйте другую пустую папку.')
            emit('REUSED',where.name)
            return
        temp=Path(tempfile.mkdtemp(prefix='.mag_install_',dir=where.parent))
        try:
            for n in names:
                path=temp/n
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as f:f.write(z.read(n))
                if n.endswith('.sh'):path.chmod(0o700)
            check(not os.path.lexists(where),'Папка появилась во время установки')
            temp.rename(where)
            emit('PREPARED',where.name)
        finally:
            if temp.exists():shutil.rmtree(temp)

def main():
    os.umask(0o077)
    file=Path(sys.argv[0]).resolve()
    root=Path.cwd()
    dest=root/('MAG_WINDOWS' if os.name=='nt' else 'MAG_READY')
    logs=root/'logs'
    logs.mkdir(exist_ok=True)
    tag=datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
    log=logs/('mag_ready_'+tag+'.log')
    now=lambda:datetime.now().astimezone().isoformat(timespec='seconds')
    args=sys.argv[1:]
    check_only=args==['--check-archive']
    rc=1
    with log.open('x',encoding='utf-8') as fp:
        def emit(*values):
            print(*values,flush=True)
            print(*values,file=fp,flush=True)
        try:
            emit('TASK=MAG_READY START='+now(),'LOG='+log.relative_to(root).as_posix())
            check(sys.version_info>=(3,9),'Python 3.9+ required')
            unpack(file,dest,emit,check_only)
            if not check_only:
                data=args[:1]==['--data']
                cmd=['bash','scripts/get_datasets.sh' if data else 'scripts/start_mag.sh']+(args[1:] if data else args)
                if os.name=='nt':cmd=[sys.executable,'-I','-B','-u','-X','utf8','scripts/start_mag.py']+args
                emit('WORKDIR='+dest.name,'MODE='+('DATA' if data else 'WEB'))
            rc=0
        except Exception:
            emit(traceback.format_exc().replace(str(root)+'/',''))
        finally:emit('END='+now(),'STATUS='+('PASS' if not rc else 'ERROR'),'EXIT='+str(rc))
    if rc or check_only:return rc
    os.chdir(dest)
    os.environ.setdefault('MAG_PYTHON',sys.executable)
    if os.name=='nt':return subprocess.call(cmd)
    os.execvp(cmd[0],cmd)

if __name__=='__main__':sys.exit(main())
