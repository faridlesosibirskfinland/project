"""Offline regression tests of the network transport and cooperative stop."""
import hashlib
import io
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/s) for s in ('scripts','MAG_REAL/scripts','MAG_Handoff/app')]
import fetch_data as f
import mag_data

class Reply(io.BytesIO):
    def __init__(self,data,start,total):
        super().__init__(data)
        self.status=206 if start else 200
        self.headers={'Content-Length':str(len(data)),'Content-Range':f'bytes {start}-{total-1}/{total}'}

class Downloads(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache=Path(tmp.name)
        self.name='AB.csv'
        self.payload=b'abc123'*900000
        self.meta=dict(size=len(self.payload),sha=hashlib.sha256(self.payload).hexdigest(),
                       url=f.SNAP+'ratings_Beauty.csv')
        self.db=dict(files={self.name:self.meta},repack={})
        self.parts=self.cache/'.partial'
        self.parts.mkdir()
        self.part=f.partial(self.parts,self.name,self.meta)
        self.calls=[]
        self.events=[]

    def request(self,url,offset,system):
        self.calls.append((url,offset))
        if url.startswith(f.SNAP):
            raise urllib.error.URLError(ConnectionResetError(10054,'test reset'))
        self.assertEqual(url,f.UCSD+'ratings_Beauty.csv')
        return Reply(self.payload[offset:],offset,len(self.payload))

    def resolve(self,online=True,hook=None):
        with patch.object(f,'connect',self.request),patch.object(f.time,'sleep'):
            return f.resolve(self.name,self.db,self.cache,[],online,hook or (lambda *a: self.events.append(a)))

    def test_reset_resumes_same_bytes(self):
        self.part.write_bytes(self.payload[:1001])
        result=self.resolve()
        self.assertEqual(result[0].read_bytes(),self.payload)
        self.assertEqual([x[1] for x in self.calls],[1001,1001])
        self.assertEqual(self.resolve(False)[1],'CACHED')
        self.assertEqual(len(self.calls),2)

    def test_pause_no_false_error_and_continue(self):
        def stop(n,pos,size):
            if isinstance(pos,int) and pos>=4*f.CHUNK:
                raise f.Suspended()
        m=object.__new__(mag_data.Manager)
        m.db=self.db
        m.emit=lambda *a:self.events.append(a)
        m.records={}
        m.args=type('Args',(),{'offline':False})
        m.local=[]
        m.cache=self.cache
        m.transfer=lambda *a:self.resolve(hook=stop)
        with self.assertRaises(f.Suspended):
            m.obtain(self.name)
        self.assertEqual(m.records,{})
        self.assertEqual(self.events,[('TRANSFER_STOPPED',self.name)])
        self.assertEqual(self.part.stat().st_size,4*f.CHUNK)
        self.assertEqual(self.resolve()[0].read_bytes(),self.payload)
        self.assertEqual(self.calls[-1][1],4*f.CHUNK)

    def test_reject_bad_range(self):
        self.part.write_bytes(self.payload[:100])
        with patch.object(f,'response',return_value=Reply(self.payload[99:],99,len(self.payload))):
            with self.assertRaisesRegex(f.Invalid,'INVALID_RANGE'):
                f.fetch(self.name,self.meta,self.cache,self.parts,None)
        self.assertEqual(self.part.stat().st_size,100)

    def test_conflict_and_offline(self):
        with self.assertRaisesRegex(f.Invalid,'NO_LOCAL_FILE'):self.resolve(False)
        target=self.cache/self.name
        target.write_bytes(b'keep')
        with self.assertRaisesRegex(f.Invalid,'CACHE_CONFLICT'):self.resolve()
        self.assertEqual(target.read_bytes(),b'keep')
        self.assertFalse(self.calls)

    def test_no_corrupt_publish(self):
        self.payload=b'x'*len(self.payload)
        with self.assertRaisesRegex(f.Invalid,'DIGEST_MISMATCH'):self.resolve()
        self.assertFalse((self.cache/self.name).exists())

    def test_separate_gzip_offsets(self):
        import json
        meta=json.loads((root/'checked/inputs.json').read_text(encoding='utf8'))['files']['AB_meta.gz']
        self.assertNotEqual(f.partial(self.parts,'AB_meta.gz',meta),f.partial(self.parts,'AB_meta.gz',f.alternate(meta)))
        with self.assertRaises(f.Suspended):
            self.resolve(hook=lambda *a: (_ for _ in ()).throw(f.Suspended()))
        self.assertFalse(self.calls)

if __name__=='__main__':unittest.main(verbosity=2)
