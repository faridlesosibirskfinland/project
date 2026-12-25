import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from contracts import fixture,for_task
from probe import cell,inputs,scoring
from learn03 import track_updates, snapshot, record_step

class Repairs(unittest.TestCase):
    def test_bad_order_still_fails(self):
        d=for_task('R11',fixture())
        d['orders'][0,4,:]=0
        with self.assertRaises(ValueError):
            cell('FIXTURE','R11','CoVisit',d)
    def test_undated_dialogue_still_fails(self):
        d=for_task('R19',fixture())
        del d['clock']
        with self.assertRaises(KeyError):
            cell('FIXTURE','R19','MentionKNN',d)
    def test_hidden_reply_not_in_word_context(self):
        a=for_task('R19',fixture())
        b=for_task('R19',fixture())
        b['seq'][:8,2]+=8
        b['response'][:8]=np.roll(b['response'][:8],8,axis=1)
        for u in range(8):
            b['mask'][u]=0
            b['mask'][u,b['seq'][u]]=1
        b['freq']=b['mask'].copy()
        b['word_context']=np.ones((12,9))
        x,y=[inputs('FIXTURE','R19',val) for val in (a,b)]
        self.assertTrue(np.array_equal(x[0]['word_context'],y[0]['word_context']))
        self.assertTrue(x[3].sum()==8)
        self.assertFalse(x[0]['response'][:8].any())
        for method in ('KBRD','KGSF'):
            self.assertTrue(np.array_equal(scoring(method,x[0],x[1],'R19'),scoring(method,y[0],y[1],'R19')))
    def test_unaligned_graph_not_fabricated(self):
        d=for_task('R19',fixture())
        del d['item_words']
        with self.assertRaises(KeyError):
            cell('FIXTURE','R19','KGSF',d)
    def test_no_update_rejected(self):
        value=[torch.ones(2)]
        with track_updates([]), self.assertRaises(ValueError):
            record_step(value,snapshot(value))
        self.assertIsNone(snapshot(value))
    def test_update_observation_does_not_change_results(self):
        d=fixture()
        s=scoring('MultiVAE',d,d['mask'],'R01')
        trace=[]
        with track_updates(trace):
            r=scoring('MultiVAE',d,d['mask'],'R01')
        self.assertTrue(np.array_equal(s,r))
        self.assertEqual(len(trace),2)
        self.assertTrue(all(v>0 for _,v in trace))
if __name__=='__main__':
    unittest.main(verbosity=2)
