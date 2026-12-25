"""Black-box test of the Python HTTP API, using a fresh temporary database."""
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
import re
import sqlite3
import contextlib
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
import example
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

def boot():
    global url,token,proc,drain
    proc=subprocess.Popen([sys.executable,'-I','-X','utf8','-B','-u',str(ROOT/'app/server.py'),'--no-browser','--watch-stdin',
                           '--port','0','--state',str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=sys.stderr,encoding="utf-8")
    for x in proc.stdout:
        if x.startswith('MAG_URL='):
            url=x.strip().split('=',1)[1]
            break
    else: raise RuntimeError('No startup message')
    drain=threading.Thread(target=proc.stdout.read,daemon=True)
    drain.start()
    page=urllib.request.urlopen(url,timeout=5).read().decode()
    token=re.search('name="mag" content="(.*?)"',page)[1]
    for f in ('style.css','app.js','datasets.js'):
        assert urllib.request.urlopen(url+f,timeout=5).read()==(ROOT/'web'/f).read_bytes()

def halt(crash=False):
    if proc.poll() is None:
        if crash: proc.kill()
        else:
            proc.stdin.write("stop\n")
            proc.stdin.flush()
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    finally:
        drain.join(timeout=5)
        proc.stdout.close()
        proc.stdin.close()
    if not crash: assert proc.returncode==0,proc.returncode

def call(action='status',p=None,expected=200,bad=False):
    req=urllib.request.Request(url+'api/'+action,None if p is None else json.dumps(p).encode(),
                              headers={'Content-Type':'application/json','Origin':url[:-1],'X-Mag':'bad' if bad else token})
    try:
        with urllib.request.urlopen(req,timeout=25) as r:
            assert r.status==expected
            return r.read() if action.startswith('export') else json.load(r)
    except urllib.error.HTTPError as e:
        assert e.code==expected,(e.code,action,e.read())
        return None

def wait(test):
    deadline=time.monotonic()+80
    while time.monotonic()<deadline:
        snap=call()
        if test(snap): return snap
        time.sleep(.025)
    raise RuntimeError('State timeout: '+str(snap['run']))

def fingerprints():
    with contextlib.closing(sqlite3.connect(path/'demo.sqlite3')) as db:
        return db.execute('SELECT idx,sha FROM batches ORDER BY idx').fetchall()

def check_raw(zip_file,rows):
    """Rebuild quality and timing statistics directly from individual lists."""
    data={}
    keys=set()
    targets={}
    for r in csv.DictReader(io.StringIO(zip_file.read('per_query.csv').decode())):
        key=r['step'],r['profile']
        assert (*key,r['method']) not in keys
        keys.add((*key,r['method']))
        actual=json.loads(r['top_ids'])
        truth=set(json.loads(r['relevant_ids']))
        assert targets.setdefault(key,truth)==truth
        assert len(actual)==len(set(actual))==int(r['k'])
        places=[actual.index(x)+1 for x in truth if x in actual]
        dcg=math.fsum(1/math.log2(1+p) for p in places)
        ideal=math.fsum(1/math.log2(1+p) for p in range(1,min(len(truth),len(actual))+1))
        obs=(dcg/ideal,len(places)/len(truth),int(bool(places)),int(r['latency_ns']))
        data.setdefault((r['step'],r['method']),[]).append(obs)
    assert len(data)==len(rows)
    for r in rows:
        cols=list(zip(*data[(r['step'],r['method'])]))
        assert len(cols[0])==int(r['queries'])==128
        for field,col in zip(('ndcg','recall','hr'),cols):
            assert abs(float(r[field])-statistics.mean(col))<1e-12
        for p in [50,95]:
            expected=sorted(cols[3])[(p*len(cols[3])-1)//100]/10**6
            assert float(r['p%d_ms'%p])==expected
    print('PASS independent user-level quality and latency recalculation')

def test():
    assert example.metrics([1,2],[1,2])==(1.,1.,1)
    assert example.metrics([4,3],[1,2])==(0.,0.,0)
    assert abs(example.metrics([7,3],[3])[0]-1/__import__('math').log2(3))<1e-12
    print('PASS reference ranking metrics')
    conf=dict(seed=42,k=10,repeats=5)
    assert not call()['history']
    assert call('datasets')['available']
    call('datasets',{'action':'unsupported'},409)
    other=subprocess.run([sys.executable,'-I','-X','utf8','-B',str(ROOT/'app/server.py'),
        '--no-browser','--watch-stdin','--port','0','--state',str(path)],input=b'stop',capture_output=True,timeout=20)
    assert other.returncode==3 and b'BUSY:' in other.stdout,(other.returncode,other.stderr)
    print('PASS data API and single server lock')
    call('start',conf,403,bad=True)
    call('start',dict(**conf,scientific=True),409)
    call('start',{**conf,'repeats':-1},409)
    print('PASS forbidden inputs')
    rid=call('start',conf)
    call('start',conf,409)
    wait(lambda d:d['run']['done']>=1)
    for act,state in [('pause','PAUSED'),('stop','STOPPED'),('pause','PAUSED')]:
        call(act,rid)
        saved=wait(lambda d:d['run']['state']==state)
        n=saved['run']['done']
        assert 0<n<15
        partial=zipfile.ZipFile(io.BytesIO(call('export?id='+rid['id'])))
        assert partial.read('report.html').count(b'<article>')==3
        assert json.loads(partial.read('run.json'))['state']==state
        assert n==call()['run']['done']
        call('resume',rid)
        wait(lambda d:d['run']['done']>n)
        print('PASS',act,state,'resume at',n)
    wait(lambda d:d['events'][0]['event']=='BEGIN_STEP')
    halt(crash=True)
    before=fingerprints()
    boot()
    assert call()['run']['state']=='INTERRUPTED'
    assert len(before)==call()['run']['done']
    print('PASS process killed and recovered',len(before))
    call('resume',rid)
    s=wait(lambda d:d['run']['state']=='DONE')
    after=fingerprints()
    assert before==after[:len(before)] and len(after)==15 and [i for i,h in after]==list(range(15))
    assert all(len(g)==6 and all(m['n']==5 for m in g.values()) for g in s['groups'])
    print('PASS committed steps unchanged, all 15 unique')
    call('resume',rid,409)
    content=call('export?id='+rid['id'])
    z=zipfile.ZipFile(io.BytesIO(content))
    assert z.testzip() is None
    ET.fromstring(z.read('heatmap.svg'))
    assert json.loads(z.read('run.json'))['config']['scientific'] is False
    metrics=list(csv.DictReader(io.StringIO(z.read('metrics.csv').decode())))
    assert len(metrics)==90
    check_raw(z,metrics)
    report=z.read('report.html').decode()
    assert report.count('<article>')==3 and report.count(rid['id'])==3
    assert all(name in report for name in example.SCENARIOS)
    assert len(list(csv.DictReader(io.StringIO(z.read('paired.csv').decode()))))==18
    assert len(z.read('per_query.csv').splitlines())==15*128*6+1
    for i in [0,len(before),14]:
        ref=example.trial(i,conf)
        for rec in ref['summary']:
            stored=next(r for r in metrics if int(r['step'])==i+1 and r['method']==rec['method'])
            for k in ['ndcg','recall','hr']:
                assert rec[k]==float(stored[k])
    print('PASS exports, 90 rows, 11520 individual lists, 18 comparisons, SVG, reproducibility')
    if sys.argv[1:]==['--sample']:
        (ROOT/'sample').mkdir(exist_ok=True)
        name=ROOT/'sample'/('MAG_DEMO_'+rid['id']+'.zip')
        with name.open('xb') as sample:
            sample.write(content)
        print('SYNTHETIC',name.relative_to(ROOT))
    rid2=call('start',conf)
    wait(lambda d:d['run']['done']>0)
    halt()
    boot()
    assert call()['run']['state']=='STOPPED' and len(call()['history'])==2
    assert call('status?id='+rid['id'])['run']['state']=='DONE'
    print('PASS clean server shutdown, history and independent run identifiers')
    with contextlib.closing(sqlite3.connect(path/'demo.sqlite3')) as db:
        db.execute("UPDATE batches SET sha='invalid' WHERE run=? AND idx=0",(rid2['id'],))
        db.commit()
    call('resume',rid2,409)
    call('export?id='+rid2['id'],expected=409)
    assert call()['run']['state']=='STOPPED'
    assert call('export?id='+rid['id'])[:2]==b'PK'
    print('PASS corrupt step rejected on resume and export, prior run still available')

with tempfile.TemporaryDirectory() as td:
    path=Path(td)
    boot()
    try: test()
    finally: halt()
