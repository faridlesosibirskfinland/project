"""Repair old autocrlf worktrees. Never rewrite a content edit or an unregistered file."""
from pathlib import Path, PurePosixPath
import hashlib, os, stat, subprocess, tempfile

ROOT=Path(__file__).resolve().parents[1]
def refresh_stat(root,repaired):
    # Old Git caches CRLF byte counts. Reinsert only the same stage-zero
    # entries whose object id already matches the fully checked, restored bytes.
    if not repaired or not (root/'.git').exists():
        return
    def git(*args,body=None):
        return subprocess.run(['git',*args],cwd=root,input=body,stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,timeout=30,check=True).stdout
    try:
        if git('diff','--cached','--name-only','-z'):
            return
        if Path(os.fsdecode(git('rev-parse','--show-toplevel').strip())).resolve()!=root:
            return
        same=[]
        for entry in git('ls-files','--stage','-z').split(b'\0'):
            if not entry:
                continue
            meta,path=entry.split(b'\t',1)
            mode,oid,stage=meta.split()
            if stage!=b'0' or path not in repaired or mode not in (b'100644',b'100755'):
                continue
            data=(root/path.decode('utf-8')).read_bytes()
            obj=b'blob '+str(len(data)).encode()+b'\0'+data
            if hashlib.new('sha256' if len(oid)==64 else 'sha1',obj).hexdigest().encode()==oid:
                same.append(entry+b'\0')
        if same:
            git('update-index','-z','--index-info',body=b''.join(same))
            print('GIT_STAT_REFRESH',len(same))
    except (OSError,ValueError,subprocess.SubprocessError) as e:
        print('GIT_STAT_SKIP',type(e).__name__)

def normalize(root=ROOT):
    manifest=root/'SHA256SUMS'
    repaired=set()
    for line in manifest.read_text(encoding='utf-8').splitlines():
        name=PurePosixPath(line[66:])
        if (not name.parts or name.is_absolute() or '..' in name.parts or
                ':' in str(name) or '\\' in str(name) or name.parts[0] in ('data','.git')):
            raise ValueError('Unexpected release path')
        f=root/name
        if not f.is_file() or f.is_symlink() or f.resolve()!=f:
            continue
        data=f.read_bytes()
        expected=line[:64]
        if hashlib.sha256(data).hexdigest()==expected or b'\x00' in data:
            continue
        lf=data.replace(b'\r\n',b'\n')
        new=next((v for v in (lf,lf.replace(b'\n',b'\r\n')) if hashlib.sha256(v).hexdigest()==expected),None)
        if new is None:
            continue
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=f.parent,prefix='.mag-eol-',delete=False) as t:
                tmp=Path(t.name)
                t.write(new)
                t.flush()
                os.fsync(t.fileno())
            tmp.chmod(stat.S_IMODE(f.stat().st_mode))
            if f.is_symlink() or f.read_bytes()!=data or hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:
                raise RuntimeError('Concurrent edit '+str(name))
            os.replace(tmp,f)
            repaired.add(str(name).encode())
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    count=len(repaired)
    refresh_stat(root,repaired)
    print('LINE_ENDINGS_RESTORED',count,flush=True)
    return count

if __name__=='__main__':
    normalize()
