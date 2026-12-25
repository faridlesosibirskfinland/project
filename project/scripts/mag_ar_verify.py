import ast, hashlib, sys, traceback, uuid, contextlib
from pathlib import Path
from datetime import datetime
def now():
    return datetime.now().astimezone()
class Stream:
    def __init__(self,out,log):
        self.out,self.log=out,log
    def write(self,s):
        for f in (self.out,self.log):
            f.write(s)
            f.flush()
        return len(s)
    def flush(self):
        self.log.flush()
def check(ok,what):
    if not ok:
        raise ValueError(what)
def verify():
    src=Path('scripts/mag_ar_init.py').read_bytes()
    check(src==(Path.home()/'Downloads/mag_ar_init.py').read_bytes(),'copy')
    values={}
    for node in ast.parse(src).body:
        if isinstance(node,ast.Assign):
            if node.targets[0].id=='TEXT':
                for i,key in enumerate(node.value.keys):
                    if isinstance(key,ast.Name):
                        node.value.keys[i]=ast.Constant(values[key.id])
            values[node.targets[0].id]=ast.literal_eval(node.value)
    path=Path('logs/mag_ar_init_20261224_144148_a046a7686a05.log')
    lines=path.read_text().splitlines()
    print(path,lines[0],lines[-2],lines[-1])
    check(lines[-1].endswith('STATUS=PASS EXIT=0') and len(lines)==12,'journal')
    for name,section in values['TEXT'].items():
        data=Path(name).read_bytes()
        suffix=('\n\n'+values['MARK']+'\n'+section+'\n').encode()
        check(data.endswith(suffix) and data.count(values['MARK'].encode())==1,name)
        for tag,b,tail in [('BEFORE',data[:-len(suffix)],''),('APPENDED',data,' PREFIX=PASS')]:
            check(f'{tag} {name} {len(b)} {hashlib.sha256(b).hexdigest()}{tail}' in lines,name)
        print(name,section.splitlines()[0],'PASS prefix, suffix, SHA-256')
    print('Ориентир для сверки источника GitHub karpathy/autoresearch 228791fb499afffb54b46200aca536f79142f117. Идентичность master не проверена.')
    print('Обзор AR-INIT: M03 бюджет и правило отбора, M04 изоляция теста и восстановление, M05 закрытая оценка, M06 раздельная отчётность. Предложения не утверждены.')
p=Path('logs')/f'mag_ar_verify_{now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex}.log'
with p.open('x') as log,contextlib.redirect_stdout(Stream(sys.stdout,log)),contextlib.redirect_stderr(Stream(sys.stderr,log)):
    print(now(),p,'Проверка AR-INIT и журнала')
    rc=1
    try:
        verify()
        rc=0
    except BaseException:
        traceback.print_exc()
    finally:
        print(now(),'PASS' if not rc else 'FAIL','EXIT',rc)
sys.exit(rc)
