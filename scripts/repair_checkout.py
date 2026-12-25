"""Repair old autocrlf worktrees. Never rewrite a content edit or an unregistered file."""
from pathlib import Path, PurePosixPath
import hashlib, os, stat, tempfile

ROOT=Path(__file__).resolve().parents[1]
def normalize(root=ROOT):
    manifest=root/'SHA256SUMS'
    count=0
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
            count+=1
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    print('LINE_ENDINGS_RESTORED',count,flush=True)
    return count

if __name__=='__main__':
    normalize()
