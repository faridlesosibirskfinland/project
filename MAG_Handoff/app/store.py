"""One local scheduler. SQLite is the source of truth. No commands from clients."""
import contextlib
import datetime as dt
from mag_lock import lock_nowait
import hashlib
import json
import os
import platform
from pathlib import Path
import secrets
import sqlite3
import sys
import threading
import time
import traceback
import zlib
import example

OPEN = ('RUNNING','PAUSING','STOPPING')
HASH = hashlib.sha256(Path(example.__file__).read_bytes()+Path(__file__).read_bytes()+
                      sys.version.encode()).hexdigest()

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')

def dumps(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True)

class Rejected(Exception):
    pass

class Store:
    def __init__(self, path):
        path.mkdir(exist_ok=True,parents=True)
        self.lock = (path/'server.lock').open('a+b')
        try:
            lock_nowait(self.lock)
        except BlockingIOError:
            self.lock.close()
            raise
        self.db = path/'demo.sqlite3'
        self.closing = threading.Event()
        self.wake = threading.Event()
        with contextlib.closing(sqlite3.connect(self.db)) as db:
            db.executescript("""
              PRAGMA journal_mode=WAL;
              PRAGMA synchronous=FULL;
              CREATE TABLE IF NOT EXISTS runs(
                id TEXT PRIMARY KEY, created TEXT, state TEXT, config TEXT,
                engine TEXT, total INTEGER, done INTEGER DEFAULT 0, error TEXT);
              CREATE TABLE IF NOT EXISTS batches(
                run TEXT, idx INTEGER, finished TEXT, summary TEXT,
                raw BLOB, sha TEXT, PRIMARY KEY(run,idx), FOREIGN KEY(run) REFERENCES runs(id));
              CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, run TEXT,
                 when_utc TEXT, event TEXT, idx INTEGER, detail TEXT);
            """)
        with self.tx() as db:
            for r in db.execute("SELECT * FROM runs WHERE state IN ('RUNNING','PAUSING','STOPPING')").fetchall():
                self.state(db,r,'INTERRUPTED','server restarted, manual resume required')
        self.thread = threading.Thread(target=self.worker,name='mag-demonstrator')
        self.thread.start()

    @contextlib.contextmanager
    def tx(self,write=True):
        db = sqlite3.connect(self.db,timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def event(self,db,rid,name,index,detail=''):
        db.execute("INSERT INTO events(run,when_utc,event,idx,detail) VALUES(?,?,?,?,?)",
                   (rid,now(),name,index,detail))
        print(now(),rid,name,index,detail,flush=True)

    def state(self,db,r,status,info=''):
        db.execute('UPDATE runs SET state=?,error=? WHERE id=?',(status,info if status=='ERROR' else None,r['id']))
        self.event(db,r['id'],status,r['done'],info)

    def act(self,action,p):
        if not isinstance(p,dict): raise Rejected('Некорректный запрос')
        with self.tx() as db:
            if self.closing.is_set() or not self.thread.is_alive():
                raise Rejected('Исполнитель остановлен. Перезапустите сервер.')
            active = db.execute("SELECT id FROM runs WHERE state IN ('RUNNING','PAUSING','STOPPING')").fetchone()
            if action=='start':
                if set(p)!=set(('seed','k','repeats')) or any(type(x) is not int for x in p.values()):
                    raise Rejected('Разрешена только контрольная серия')
                if not (1<=p['seed']<=999999 and p['k'] in (5,10,20) and 1<=p['repeats']<=1000):
                    raise Rejected('Проверьте параметры')
                if active: raise Rejected('Уже есть активная серия')
                rid = secrets.token_hex(8)
                config = dict(**p,mode='SYNTHETIC',scientific=False,methods=example.METHODS,
                              scenarios=example.SCENARIOS,profiles=example.N,items=example.M,
                              known=example.H,targets=example.T,python=platform.python_version(),
                              platform=platform.system()+' '+platform.machine())
                db.execute("INSERT INTO runs(id,created,state,config,engine,total) VALUES(?,?,'RUNNING',?,?,?)",
                           (rid,now(),dumps(config),HASH,p['repeats']*len(example.SCENARIOS)))
                self.event(db,rid,'START',0)
            else:
                if set(p)!={'id'} or not isinstance(p['id'],str): raise Rejected('Требуется ID')
                rid=p['id']
                r=db.execute("SELECT * FROM runs WHERE id=?",(rid,)).fetchone()
                if not r: raise Rejected('Серия отсутствует')
                if action=='resume':
                    if active or r['state'] not in ('PAUSED','INTERRUPTED','STOPPED','ERROR'):
                        raise Rejected('Продолжение невозможно в текущем состоянии')
                    if r['engine']!=HASH: raise Rejected('Изменилась версия вычислителя или Python')
                    seen=0
                    for row in db.execute("SELECT idx,summary,raw,sha FROM batches WHERE run=? ORDER BY idx",(rid,)):
                        if row['idx']!=seen or hashlib.sha256(row['summary'].encode()+row['raw']).hexdigest()!=row['sha']:
                            raise Rejected('Нарушена целостность контрольной точки')
                        seen+=1
                    if seen!=r['done']: raise Rejected('Счётчик шагов не совпадает с базой')
                    self.state(db,r,'RUNNING','resume')
                elif action in ('pause','stop') and r['state']=='RUNNING':
                    self.state(db,r,'PAUSING' if action=='pause' else 'STOPPING')
                else: raise Rejected('Команда неприменима')
        self.wake.set()
        return dict(id=rid)

    def worker(self):
        while not self.closing.is_set():
            with self.tx() as db:
                r=db.execute("SELECT * FROM runs WHERE state IN ('RUNNING','PAUSING','STOPPING')").fetchone()
                if r:
                    if r['state']!='RUNNING':
                        self.state(db,r,'PAUSED' if r['state']=='PAUSING' else 'STOPPED')
                        continue
                    rid,idx=r['id'],r['done']
                    self.event(db,rid,'BEGIN_STEP',idx)
            if not r:
                self.wake.wait(1.5)
                self.wake.clear()
                continue
            try:
                begin=time.monotonic()
                result=example.trial(idx,json.loads(r['config']))
                raw=zlib.compress(dumps(result.pop('raw')).encode(),3)
                result['wall_s']=time.monotonic()-begin
                summary=dumps(result)
                sha=hashlib.sha256(summary.encode()+raw).hexdigest()
                with self.tx() as db:
                    r=db.execute('SELECT * FROM runs WHERE id=?',(rid,)).fetchone()
                    if r['done']!=idx or r['state'] not in OPEN: raise RuntimeError('invalid step state')
                    status={'PAUSING':'PAUSED','STOPPING':'STOPPED'}.get(r['state'],'RUNNING')
                    if idx+1==r['total']: status='DONE'
                    db.execute('INSERT INTO batches VALUES(?,?,?,?,?,?)',(rid,idx,now(),summary,raw,sha))
                    db.execute("UPDATE runs SET done=?,state=? WHERE id=?",(idx+1,status,rid))
                    self.event(db,rid,'COMMIT_STEP',idx,sha)
                    if status!='RUNNING': self.event(db,rid,status,idx+1)
            except Exception as e:
                traceback.print_exc()
                with self.tx() as db:
                    self.state(db,r,'ERROR',type(e).__name__)
        with self.tx() as db:
            for row in db.execute("SELECT * FROM runs WHERE state IN ('RUNNING','PAUSING','STOPPING')").fetchall():
                self.state(db,row,'STOPPED','shutdown')

    def snapshot(self,rid=None):
        with self.tx(False) as db:
            runs=[dict(row) for row in db.execute("SELECT id,state,done,total,created FROM runs ORDER BY rowid DESC")]
            if not rid:
                rid=next((x['id'] for x in runs if x['state'] in OPEN),runs[0]['id'] if runs else None)
            r=db.execute('SELECT * FROM runs WHERE id=?',(rid,)).fetchone()
            if not r: return dict(history=runs,run=None)
            run=dict(r);run['config']=json.loads(run['config'])
            events=[dict(z) for z in db.execute("SELECT * FROM events WHERE run=? ORDER BY seq DESC LIMIT 10",(rid,))]
            rows=db.execute("SELECT summary FROM batches WHERE run=? ORDER BY idx",(rid,))
            groups=[{} for _ in example.SCENARIOS]
            seconds=0
            for row in rows:
                x=json.loads(row[0]);seconds+=x['wall_s']
                g=groups[x['scenario']]
                for summary in x['summary']:
                    item=g.setdefault(summary['method'],dict(n=0))
                    item['n']+=1
                    for k,v in summary.items():
                        if k!='method': item[k]=item.get(k,0)+v
            for g in groups:
                for m,item in g.items():
                    n=item['n']
                    for key in item:
                        if key not in ('n','queries'): item[key]/=n
            return dict(history=runs,run=run,events=events,groups=groups,seconds=seconds)

    def close(self):
        self.closing.set()
        self.wake.set()
        self.thread.join()
        self.lock.close()
