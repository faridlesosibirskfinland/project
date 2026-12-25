"""Transactional migration checks. Uses a throwaway SQLite database and no network."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys
import threading
import unittest

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/p) for p in ('MAG_REAL/scripts','checked/scripts','scripts','MAG_Handoff/app')]
from queue_real import Real, Rejected, js, digest, compatible_release

class Idle:
    @staticmethod
    def snapshot():
        return dict(running=False)

class Migration(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.r=Real(root,Path(tmp.name),Idle(),dict(test='1'))
        t=patch.object(threading.Thread,'start',return_value=None)
        t.start()
        self.addCleanup(t.stop)
        self.id=self.r.act(dict(action='start',online=True,doh=False))['id']
        self.old=dict(self.r.version,code='603e02217f86a2c33a1dd50fd424118ae5521366ed5b3660038477c42cbebcf5')
        self.original=digest(self.old)
        self.result=js(dict(ms=2.5))
        with self.r.db() as db:
            db.execute("UPDATE series SET status='STOPPED',env=?,signature=?",(js(self.old),self.original))
            db.execute("UPDATE cells SET status='OK',result=?,checksum=?,input='test',tries=1 WHERE num=1",
                       (self.result,digest([self.id,1,'test',self.result])))
            db.execute("UPDATE cells SET status='BLOCKED',tries=1 WHERE num=2")

    def resume(self):
        return self.r.act(dict(action='resume',id=self.id,online=False,doh=False))

    def test_allowed_once_only(self):
        self.assertEqual(self.resume()['id'],self.id)
        with self.r.db() as db:
            db.execute("UPDATE series SET status='INTERRUPTED'")
        self.assertEqual(self.r.act(dict(action='resume',id=self.id))['id'],self.id)
        x=self.r.snapshot(self.id,True)
        self.assertEqual(x['cells'][0]['ms'],2.5)
        self.assertEqual(x['cells'][0]['tries'],1)
        self.assertEqual(x['cells'][1]['status'],'WAIT')
        self.assertEqual(len([v for v in x['events'] if v['what']=='TRANSPORT_UPGRADE']),1)
        self.assertEqual(x['run']['signature'],self.r.sig)

    def test_transaction_rejects_changes(self):
        for sql in ("UPDATE cells SET checksum='damaged' WHERE num=1",
                    "UPDATE cells SET tier='other' WHERE num=1",
                    "UPDATE cells SET task='other' WHERE num=1",
                    "DELETE FROM cells WHERE num=1",
                    "UPDATE series SET signature='unknown'",
                    "UPDATE series SET env='{}'"):
            with self.subTest(sql=sql):
                with self.r.db() as db:
                    db.execute(sql)
                with self.assertRaises(Rejected):self.resume()
                with self.r.db() as db:
                    self.assertEqual(db.execute('SELECT status FROM series').fetchone()[0],'STOPPED')
                    self.assertEqual(db.execute('SELECT status FROM cells WHERE num=2').fetchone()[0],'BLOCKED')
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE what='TRANSPORT_UPGRADE'").fetchone()[0],0)
                self.doCleanups()
                self.setUp()

    def test_unknown_build_environment_or_scope(self):
        old={'env':js(self.old),'signature':self.original}
        for key in ('python','platform','machine','scope','code','versions','engine'):
            with self.subTest(key=key):
                self.assertFalse(compatible_release(old,{**self.r.version,key:'changed'}))

if __name__=='__main__':unittest.main(verbosity=2)
