"""Offline Windows/Unix portability tests. Run via CHECK_MAG.cmd in the release root."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'MAG_Handoff/app'))
import fetch_data
from mag_lock import lock_nowait
from checked_utf8 import Utf8Children

with tempfile.TemporaryDirectory(prefix='MAG ') as tmp:
    work = Path(tmp)/'Проверка с пробелами'
    for name in ('scripts/fetch_data.py','scripts/mag_data.py','scripts/manual_sources.json',
                 'MAG_Handoff/app/mag_lock.py','checked/scope.json','checked/inputs.json',
                 'audit/npz_arrays.json','reports/inputs_needed.csv'):
        (work/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/name,work/name)
    (work/'logs').mkdir()
    command = [sys.executable,'-I','-X','utf8','-B',str(work/'scripts/mag_data.py'),'--files-only','--offline']
    def run():
        return subprocess.run(command,cwd=work,capture_output=True,encoding='utf-8',timeout=50)
    with (work/'logs/.mag_data.lock').open('a+b') as handle:
        lock_nowait(handle)
        busy=run()
        assert busy.returncode==1 and 'BUSY' in busy.stdout,(busy.stdout,busy.stderr)
    status=run()
    assert status.returncode==2 and 'STATUS=PARTIAL' in status.stdout,(status.stdout,status.stderr)
    info=json.loads((work/'reports/data_status.json').read_text(encoding='utf-8'))
    assert not info['online'] and info['verified']==0 and info['phase']=='PARTIAL'
    assert len(info['files'])==39 and len(info['profiles'])==41
    assert all(f['error']=='NO_LOCAL_FILE' for f in info['files'])
    print('PASS offline registry, 39 files, 41 profiles, data lock, Unicode path')
    cache=work/'data/mag_verified_cache'
    parts=cache/'.partial'
    parts.mkdir()
    content='проверка'.encode('utf-8')
    source=work/'fixture.bin'
    source.write_bytes(content)
    meta=dict(size=len(content),sha=hashlib.sha256(content).hexdigest())
    db={'files':{source.name:meta},'repack':{}}
    target,state,_=fetch_data.resolve(source.name,db,cache,[work],False,None)
    assert target.read_bytes()==content and state=='IMPORTED' and source.is_file()
    (parts/'finished.part').write_bytes(content)
    assert fetch_data.fetch('finished',meta,cache,parts,None).read_bytes()==content
    (parts/'finished.part').write_bytes(content)
    try:fetch_data.fetch('finished',meta,cache,parts,None)
    except fetch_data.Invalid as ex:assert str(ex)=='TARGET_EXISTS'
    else:raise AssertionError('overwriting allowed')
    print('PASS independent import, completed partial file and no overwrite')
    with Utf8Children.Popen([sys.executable,'-I','-B','-c','import sys;print(sys.flags.utf8_mode)'],
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as child:
        data,_=child.communicate(timeout=10)
        assert not child.returncode and data.strip()==b'1'
    print('PASS UTF-8 child interpreter')
