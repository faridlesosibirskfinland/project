"""MAG. Offline technical replay on preserved inputs. Run python3 -I MAG_PROGRAMMER_CHECKED.zip."""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
import uuid
import zipfile
from pathlib import Path,PurePosixPath

def sha(b):
    return hashlib.sha256(b).hexdigest()

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def ensure(ok, text):
    if not ok:
        raise ValueError(text)

def verify(file, dest, mode, emit):
    with zipfile.ZipFile(file) as z:
        names=z.namelist()
        ensure(len(set(names))==len(names),'duplicate names')
        ensure(sum(e.file_size for e in z.infolist())<64*1024**2,'unexpected package size')
        lines=z.read('SHA256SUMS').decode('utf-8').splitlines()
        manifest={line[66:]:line[:64] for line in lines}
        ensure(set(names)==set(manifest)|{'SHA256SUMS'} and len(manifest)==len(lines)==len(names)-1,'manifest mismatch')
        for n,d in manifest.items():
            p=PurePosixPath(n)
            ensure(str(p)==n and not p.is_absolute() and '..' not in p.parts and '\\' not in n,'invalid path')
            ensure(sha(z.read(n))==d,'bad checksum '+n)
        for n in manifest:
            if re.fullmatch(r'checked/scripts/[a-z0-9_]+\.py',n) or n in ('checked/scope.json','checked/tiers.json'):
                dst=dest/Path(n).relative_to('checked')
                dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open('xb') as f:f.write(z.read(n))
        source='review/rounds/candidate_02.jsonl' if mode=='owner' else 'audit/replay_02.jsonl'
        (dest/'reference.jsonl').write_bytes(z.read(source))
        (dest/'arrays.json').write_bytes(z.read('audit/npz_arrays.json'))
        emit('VERIFIED',len(manifest),'REFERENCE',mode,sha(z.read(source)))

def run(args, script_dir, report, emit):
    ensure(sys.version_info>=(3,9),'Python >=3.9 required')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false')
    def child(name,*argv,allowed=(0,)):
        t=time.monotonic()
        emit('TASK='+name,'START='+now())
        cmd=[sys.executable,'-I','-B','-u',str(script_dir/'scripts'/(name+'.py'))]+[str(p) for p in argv]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              env=env,cwd=script_dir,encoding='utf-8',errors='replace') as p:
            try:
                for s in p.stdout:emit(s.rstrip())
                code=p.wait()
            except BaseException:
                p.kill()
                p.wait()
                raise
        emit('TASK='+name,'END='+now(),'EXIT='+str(code),'SECONDS=%.2f'%(time.monotonic()-t))
        ensure(code in allowed,'task failed '+name)
        return code
    def validate_lines(name,count,state):
        rows=[json.loads(line) for line in (report/name).read_text(encoding='utf-8').splitlines()]
        ensure(len({(r.get('task'),r['method']) for r in rows})==len(rows)==count,'record count '+name)
        ensure(all(r['status']==state for r in rows),'non-success '+name)
    child('env_probe')
    child('test_all')
    child('checks',report/'control.json')
    ensure(len(set(json.loads((report/'control.json').read_text())))==16,'controls incomplete')
    child('contracts',report/'units.jsonl')
    validate_lines('units.jsonl',51,'UNIT_ONLY')
    paths=[args.example] if args.example else [Path('mag8/cache/demoCR.txt'),Path('data/mag_verified_cache/demoCR.txt')]
    example=next((x for x in paths if x.is_file() and x.stat().st_size==52518
                  and sha(x.read_bytes())=='08b84f12a22438fb534e989a5e4fa245726b2bda001983556bc2aea2f094f724'),None)
    if example is None:
        emit('EXAMPLE_SKIPPED missing or unverified demoCR.txt')
    else:
        child('extra_ctr',example.resolve(),report/'example.jsonl')
        validate_lines('example.jsonl',9,'EXAMPLE_ONLY')
    base=Path('mag8/session_20261224_172846_88551712')
    paths=[args.samples] if args.samples else [base/'samples',base/'candidate/samples']
    samples=next((p for p in paths if p.is_dir() and any(p.glob('*.npz'))),None)
    if samples is None:
        emit('NO_PREPARED_INPUTS use --samples PATH_TO_SAMPLES')
        return 2
    child('arrays',samples.resolve(),script_dir/'arrays.json',report/'arrays.json')
    code=child('replay',samples.resolve(),script_dir/'reference.jsonl',report/'cells.jsonl',allowed=(0,2))
    def methods(name,status):
        if not (report/name).exists():return set()
        return {r['method'] for r in map(json.loads,(report/name).read_text(encoding='utf-8').splitlines()) if r['status']==status}
    real=methods('cells.jsonl','CANDIDATE_IO')
    example_only=methods('example.jsonl','EXAMPLE_ONLY')-real
    artificial=methods('units.jsonl','UNIT_ONLY')-real-example_only
    registry={r['method'] for r in json.loads((script_dir/'scope.json').read_text(encoding='utf-8'))['cells']}
    missing=registry-real-example_only-artificial
    ensure(real|example_only|artificial <= registry,'unregistered methods')
    with (report/'methods.json').open('x',encoding='utf-8') as handle:
        json.dump(dict(real=sorted(real),example_only=sorted(example_only),unit_only=sorted(artificial),missing=sorted(missing)),handle,ensure_ascii=False,indent=2)
    emit('METHODS','REAL_FRAGMENT',len(real),'EXAMPLE_ONLY',len(example_only),'UNIT_ONLY',len(artificial),'MISSING',len(missing))
    return 2 if not example or missing else code

def main():
    parser=argparse.ArgumentParser(description='Offline check. No downloads, Codex or scientific runs.')
    parser.add_argument('--samples',type=Path)
    parser.add_argument('--example',type=Path)
    parser.add_argument('--reference',choices=('owner','review'),default='owner')
    parser.add_argument('--check-archive',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    file=Path(sys.argv[0]).resolve()
    root=Path.cwd()
    tag=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
    log_dir=root/'logs'
    log_dir.mkdir(exist_ok=True)
    label='mag_checked_'+tag
    log=log_dir/(label+'.log')
    work=root/'scripts'/label
    report=log_dir/label
    code=1
    with log.open('x',encoding='utf-8') as fp:
        def emit(*values):
            msg=' '.join(map(str,values)).replace(str(root)+'/','').replace(str(Path.home())+'/','~/')
            print(msg,flush=True)
            print(msg,file=fp,flush=True)
        try:
            emit('TASK=MAG_CHECKED','START='+now(),'LOG='+str(log.relative_to(root)),'MODE=ENGINEERING_ONLY')
            ensure(zipfile.is_zipfile(file),'Run the ZIP directly with python3 -I')
            emit('PACKAGE_SHA256',sha(file.read_bytes()),'PYTHON',sys.version.split()[0])
            work.mkdir(parents=True)
            report.mkdir()
            verify(file,work,args.reference,emit)
            code=0 if args.check_archive else run(args,work,report,emit)
        except KeyboardInterrupt:
            code=130
            emit('INTERRUPTED')
        except Exception:
            code=1
            emit(traceback.format_exc())
        emit('END='+now(),'STATUS='+({0:'ARCHIVE_OK' if args.check_archive else 'REGRESSION_OK',2:'PARTIAL',130:'INTERRUPTED'}.get(code,'FAILED')),
             'EXIT='+str(code),'SCIENCE=NOT_EVALUATED INIT=INCOMPLETE')
    out=log_dir/(label+'.zip')
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
        for path in [log]+sorted(report.glob('*.json*')):
            z.write(path,path.name)
    print('SEND_FILE='+str(out.relative_to(root)),flush=True)
    return code

if __name__=='__main__':
    sys.exit(main())
