"""Artificial contract tests only. Run with python3 -I scripts/test_specialized.py."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import inputs, cell
from core import scoring, original


def events(rows, times=None, b=24):
    seq = np.array(rows, dtype=int)
    clock = np.array(times, dtype=float) if times is not None else np.broadcast_to(
        np.arange(seq.shape[1], dtype=float), seq.shape).copy()
    freq = np.zeros((len(seq), b))
    last = np.zeros_like(freq)
    for u, row in enumerate(seq):
        for i, t in zip(row, clock[u]):
            if i >= 0:
                freq[u, i] += 1
                last[u, i] = t
    mask = (freq > 0).astype(float)
    return dict(seq=seq, clock=clock, mask=mask, freq=freq, last=last, R=5*mask,
                response=np.zeros_like(mask), coords=np.arange(2*b).reshape(b, 2)*.01,
                U=np.eye(2)[np.arange(len(rows))%2], V=np.eye(b), text=np.eye(b))


def score(task, name, data):
    d, x, _, _ = inputs('EX', task, data)
    return scoring(name, d, x, task)


class Contracts(unittest.TestCase):
    def same(self, a, b):
        self.assertTrue(np.array_equal(a, b))

    def invariant(self, task, a, b):
        left, right = inputs('EX', task, a), inputs('EX', task, b)
        self.assertEqual(left[0].keys(), right[0].keys())
        for key in left[0]:
            with self.subTest(field=key):
                self.same(left[0][key], right[0][key])
        for x, y in zip(left[1:], right[1:]):
            self.same(x, y)

    def test_tied_suffix_repeat_and_padding(self):
        a = events([[1,2,1,3], [3,2,4,1], [-1,-1,0,1]],
                   [[1,2,3,3], [1,2,3,4], [0,0,1,1]])
        for t in ('R07','R08','R12'):
            d, x, pool, active = inputs('EX', t, a)
            self.same(active, [True,True,False])
            self.same(d['seq'][0,-2:], [1,2])
            self.same(d['clock'][0,-2:], [1,2])
            self.assertTrue(pool.all() and x[0,1] and not x[0,3])
            self.assertEqual(d['last'][0,1], 1)
            self.assertEqual(d['freq'][0,1], 1)
        self.same(a['seq'][0], [1,2,1,3])

    def test_hidden_change(self):
        a = events([[0,1,2,3],[2,1,0,0],[1,2,3,4]])
        b = events([[0,1,2,9],[2,1,0,7],[1,2,3,8]])
        b['clock'][:,-1] += 100000
        for t in ('R07','R08','R12'):
            with self.subTest(task=t):
                self.invariant(t, a, b)
        for t, names in [('R07','Markov-1 FPMC GRU4Rec Caser SASRec BERT4Rec RepeatNet'),
                         ('R08','TIGER P5'), ('R12','GeoPop ContextPop STAN')]:
            for name in names.split():
                with self.subTest(method=name):
                    self.same(score(t,name,a), score(t,name,b))

    def test_bad_sequence(self):
        for ids, times in [([1,-1,2],[1,2,3]), ([1,2,3],[1,3,2]),
                           ([1,24,2],[1,2,3]), ([1,2,3],[1,np.nan,3]),
                           ([-2,1,2],[0,1,2])]:
            a = events([[0,1,2],[3,4,5]])
            a['seq'][0], a['clock'][0] = ids, times
            with self.assertRaises(ValueError):
                inputs('EX','R07',a)

    def test_session_split(self):
        a = events([[0,1,2,3],[1,0,2,3],[0,1,4,4],[1,0,5,5]])
        b = events([[0,1,2,9],[1,0,2,8],[0,1,4,4],[1,0,5,5]])
        self.invariant('R09',a,b)
        d,x,pool,active = inputs('EX','R09',a)
        self.same(active,[True,True,False,False])
        self.assertTrue(pool.all())
        self.same(score('R09','MostPopular',a)[0], x[2:].sum(0))
        for name in 'ItemKNN Markov-1 SKNN V-SKNN NARM SR-GNN GRU4Rec SASRec'.split():
            with self.subTest(method=name):
                self.same(score('R09',name,a),score('R09',name,b))
                c = events([[0,1,2,3],[6,7,8,9],[0,1,4,4],[1,0,5,5]])
                self.same(score('R09',name,a)[0],score('R09',name,c)[0])

    def test_baskets(self):
        a = events([[1,2,3],[2,1,3]])
        o = a['orders'] = np.zeros((2,12,24))
        o[:,-3,1] = o[:,-2,2] = o[:,-1,[1,3]] = 1
        b = dict(a, orders=o.copy())
        b['orders'][:,-1,1] = 0
        b['orders'][:,-1,0] = 1
        self.invariant('R10',a,b)
        self.invariant('R11',a,b)
        self.same(score('R10','LastBasket',a),o[:,-2])
        self.same(score('R10','PersonalFreq',a),o[:,:-1].sum(1))
        d,x,pool,active = inputs('EX','R11',a)
        self.assertTrue(active.all() and not pool[:,3].any() and pool[:,1].all())
        self.assertFalse(x[:,3].any())
        self.assertEqual(score('R11','CoVisit',a).sum(),0)

    def test_cold(self):
        a = events([[i,16+i%2,18+i%3] for i in range(10)])
        b = events([[i+1,16+i%2,18+i%3] for i in range(10)])
        self.invariant('R06',a,b)
        b = events([[12,15,20]]*4 + a['seq'][4:].tolist())
        self.invariant('R05',a,b)
        _,x,pool,_ = inputs('EX','R05',a)
        self.same(pool[0],x.sum(0)>0)
        self.assertFalse(score('R06','MostPopular',a)[:,:16].any())

    def test_chat(self):
        a = events([[1,2,3,4]]*10, [[1,2,2,3]]*10)
        a['response'][:,2:4] = 1
        b = events([[1,5,6,7]]*8+[[1,2,3,4]]*2, [[1,2,2,3]]*10)
        b['response'][:8,5:7] = b['response'][8:,2:4] = 1
        self.invariant('R19',a,b)
        d,x,_,active = inputs('RD','R19',a)
        self.assertTrue(active[:8].all() and not d['response'][:8].any())
        self.assertTrue((x.sum(1)==1).all())
        self.assertGreater(score('R19','MentionKNN',a)[0,2],0)
        a['response'][0,1] = 1
        self.assertFalse(inputs('RD','R19',a)[3][0])
        for name in ('KBRD','KGSF'):
            with self.assertRaises(KeyError):
                cell('RD','R19',name,a)

    def test_rerank(self):
        a = events([[0,1,2],[1,3,4],[3,5,6]], b=115)
        b = events([[0,1,7],[1,3,8],[3,5,9]], b=115)
        self.invariant('R21',a,b)
        d,x,pool,_ = inputs('EX','R21',a)
        for u, row in enumerate(original(x)):
            expected = [i for i in np.argsort(-row,kind='stable') if not d['mask'][u,i]][:100]
            self.same(np.flatnonzero(pool[u]), sorted(expected))
            for name in ('OriginalOrder','MMR','LongTail-xQuAD'):
                top = np.argsort(-score('R21',name,a)[u],kind='stable')[:10]
                self.assertTrue(set(top)<=set(expected))
                if name=='OriginalOrder':
                    self.same(top, expected[:10])


if __name__ == '__main__':
    unittest.main(verbosity=2)
