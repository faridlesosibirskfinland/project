"""Local allowlist. No user-supplied path, shell or URL enters a command."""
import json
from pathlib import Path
import subprocess
import sys
import importlib.util
import threading
import os
from mag_lock import lock_nowait

HOME=Path(__file__).resolve().parents[2]
ACTIONS={'fetch':[], 'offline':['--offline']}

class Jobs:
    def __init__(self):
        self.guard=threading.Lock()
        self.process=None
        self.last=None
        self.missing=[p for p in ('numpy','scipy','torch','lightgbm') if importlib.util.find_spec(p) is None]
        self.entry=HOME/'scripts/mag_data.py'

    def busy(self):
        if self.process is not None:
            code=self.process.poll()
            if code is None:return True
            self.last=code
            self.process=None
        lock=HOME/'logs/.mag_data.lock'
        if lock.is_file():
            with lock.open('a+b') as f:
                try:lock_nowait(f)
                except BlockingIOError:return True
        return False

    def snapshot(self):
        with self.guard:
            busy=self.busy()
            file=HOME/'reports/data_status.json'
            report={}
            try:
                if file.is_file():
                    candidate=json.loads(file.read_text(encoding='utf-8'))
                    for row in candidate.get('files',[]):
                        if not row.get('verified'):
                            continue
                        name=row['saved']
                        f=HOME/'data/mag_verified_cache'/name
                        if Path(name).name!=name or f.is_symlink() or not f.is_file() or (
                            row.get('scheme') in ('SHA256','GZIP_UCSD_SHA256') and f.stat().st_size!=row['bytes']):
                            raise ValueError('stale cache')
                    for row in candidate.get('profiles',[]):
                        if row.get('sample')=='ARRAYS_OK' and not (HOME/'data/samples'/(row['profile']+'.npz')).is_file():
                            raise ValueError('stale sample')
                    report=candidate
            except (OSError,ValueError,TypeError,KeyError,AttributeError):
                report={'stale':True}
            return dict(running=busy,last=self.last,available=self.entry.is_file(),info=report,
                        missing=self.missing,python=sys.version.split()[0])

    def start(self,payload):
        if not isinstance(payload,dict) or set(payload)!={'action'} or not isinstance(payload['action'],str):
            raise ValueError('bad arguments')
        action=payload['action']
        if action not in ACTIONS or not self.entry.is_file():raise ValueError('unknown action')
        with self.guard:
            if self.busy():raise ValueError('busy')
            self.last=None
            cmd=[sys.executable,'-I','-B','-u','-X','utf8',str(self.entry)]+ACTIONS[action]
            # The worker owns its own log. It can finish even if the web server exits.
            self.process=subprocess.Popen(cmd,cwd=HOME,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                stderr=None,start_new_session=os.name!='nt',close_fds=True,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
            return {'accepted':action}
