"""Small artificial adversarial examples. No sample files or evaluation metrics."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_specialized import events, score
from probe import inputs
from core import scoring
from sequence import views, causal_mask


class Signals(unittest.TestCase):
    def assert_signal(self, values, popularity):
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(np.ptp(values), 1e-10)
        self.assertFalse(np.allclose(values, popularity))

    def test_prefix_order_and_padding(self):
        rows = [[0,1,2,8],[2,1,3,7],[1,2,4,0],[1,0,2,9]]
        a = events(rows)
        b = events([[0,2,1,8]] + rows[1:])
        padded = events([[-1,-1]+row for row in rows], [[999,-77,0,1,2,3]]*4)
        for t, methods in [
            ('R07','FPMC GRU4Rec Caser SASRec BERT4Rec RepeatNet Markov-1'),
            ('R08','TIGER P5'),
            ('R09','NARM SR-GNN'),
            ('R12','GeoPop STAN')]:
            pop = score(t,'MostPopular',a)[0]
            self.assertTrue(np.array_equal(pop,score(t,'MostPopular',b)[0]))
            for name in methods.split():
                with self.subTest(method=name):
                    out = score(t,name,a)[0]
                    self.assert_signal(out,pop)
                    self.assertTrue(np.array_equal(out,score(t,name,padded)[0]))
                    self.assertGreater(np.max(np.abs(out-score(t,name,b)[0])),1e-10)

    def test_session_neighbour_symmetry(self):
        rows = [[0,1,2,8],[2,1,3,7],[1,2,4,0],[1,0,2,9]]
        swapped = [[0,2,1,8]] + rows[1:]
        def result(name, data):
            return score('R09',name,events(data))[0]
        # Both neighbours contain both swapped items. Their dot products tie.
        self.assertTrue(np.allclose(result('V-SKNN',rows),result('V-SKNN',swapped)))
        rows[2] = swapped[2] = [1,5,4,0]
        for method in ('SKNN','V-SKNN'):
            self.assert_signal(result(method,rows),result('MostPopular',rows))
        self.assertTrue(np.allclose(result('SKNN',rows),result('SKNN',swapped)))
        # Shared IDs 0 and 1 carry weights (1,2), then (1,3).
        self.assertAlmostEqual(result('V-SKNN',rows)[4],3/np.sqrt(56))
        self.assertAlmostEqual(result('V-SKNN',swapped)[4],4/np.sqrt(56))

    def test_training_time_group_mask(self):
        rows = [[0,2,1,3,4],[1,1,2,0,3]]
        times = [[1,2,2,3,3],[0,1,2,3,4]]
        a = events(rows,times)
        b = events([[0,1,2,4,3],rows[1]],times)
        d,x,_,_ = inputs('EX','R07',a)
        batches, labels = views(d,x.shape[1])
        self.assertEqual(labels[0].nonzero().flatten().tolist(),[1,2])
        self.assertEqual(labels[0,1].item(),.5)
        self.assertEqual(batches[1][1][0].sum().item(),1)
        self.assertEqual(batches[0][1][0].sum().item(),3)
        mask = causal_mask(batches[0][1])[0]
        self.assertTrue(mask[-1,:-3].all() and not mask[-1,-3:].any())
        self.assertTrue(mask[-3,-2:].all() and not mask.all(1).any())
        for name in ('Markov-1','SASRec','GRU4Rec','BERT4Rec'):
            self.assertTrue(np.array_equal(score('R07',name,a),score('R07',name,b)))
        # No known transition before the hidden group. Do not fit on the query.
        with self.assertRaises(ValueError):
            score('R07','GRU4Rec',events([[0,1],[1,0]]))

    def test_markov_repeat_and_no_successor(self):
        data = events([[0,1,0,9],[0,2,0,9],[1,2,3,9]])
        s = score('R07','Markov-1',data)
        self.assertTrue(np.allclose(s[0,:4],[0,.5,.5,0]))
        self.assertFalse(s[2].any())  # no outgoing edge, no popularity fill
        tied = events([[0,1,2,9],[1,2,0,9]], [[0,1,1,2],[0,0,1,2]])
        self.assertTrue(np.allclose(score('R07','Markov-1',tied)[:,:3],
                                    [[1,0,0],[0,.5,.5]]))

    def test_context_time(self):
        a = events([[0,1,2],[2,3,4]], [[1,2,30000],[1,20000,30000]])
        self.assertTrue(np.array_equal(score('R12','ContextPop',a)[:,:5],
                                       [[1,1,1,0,0],[0,0,0,1,0]]))
        b = events([[0,1,2],[2,3,4]], [[1,2,90000],[1,20000,90000]])
        self.assertTrue(np.array_equal(score('R12','GeoPop',a),score('R12','GeoPop',b)))

    def test_cold_signals_and_negative_sampling(self):
        a = events([[i,16+i%2,18+i%2] for i in range(10)])
        a['V'] = np.eye(2)[np.arange(24)%2]
        for task, names in [('R05','CohortPop DemoFM LightFM'),
                            ('R06','GenreCos LightFM SwitchHybrid Two-Tower')]:
            _,_,pool,_ = inputs('EX',task,a)
            pop = score(task,'MostPopular',a)
            for name in names.split():
                with self.subTest(method=name,task=task):
                    result = score(task,name,a)
                    self.assert_signal(result[0,pool[0]],pop[0,pool[0]])
                    self.assertFalse(np.allclose(result[0,pool[0]],result[1,pool[0]]))
                    if task=='R06':
                        changed = dict(a,V=a['V'].copy())
                        changed['V'][:16] = changed['V'][:16,::-1]
                        after = score(task,name,changed)
                        self.assertTrue(np.array_equal(result[:,16:],after[:,16:]))
                        self.assertFalse(np.allclose(result[:,:16],after[:,:16]))

    def test_basket_signal(self):
        a = events([[1,2,3]]*6)
        o = a['orders'] = np.zeros((6,12,24))
        o[:,-3,6] = 1
        o[:3,-2,1:3] = 1
        o[3:,-2,3:5] = 1
        o[:,-1,[0,2]] = 1
        for t, methods in [('R10','PersonalFreq LastBasket ItemKNN TIFU-KNN DREAM'),
                           ('R11','CoVisit Apriori-Lift ItemKNN')]:
            pop = score(t,'MostPopular',a)[0]
            for name in methods.split():
                with self.subTest(method=name,task=t):
                    out = score(t,name,a)[0]
                    self.assert_signal(out,pop)
                    if t=='R11':
                        self.assertEqual(np.argmax(out),1)
                        self.assertEqual(out[2],0)
        self.assertEqual(score('R11','CoVisit',a)[0,1],3)
        self.assertEqual(score('R11','Apriori-Lift',a)[0,1],4)
        with self.assertRaises(ValueError):
            inputs('EX','R10',dict(a,orders=o[:,::-1]))

    def test_chat_ambiguity_and_neighbours(self):
        a = events([[1,2,3]]*8+[[1,4,5],[0,6,7]])
        a['response'][:8,2] = a['response'][8,4] = a['response'][9,6] = 1
        out = score('R19','MentionKNN',a)[0]
        self.assert_signal(out,score('R19','MostPopular',a)[0])
        self.assertEqual(out[4],1)
        self.assertEqual(out[6],0)
        a['seq'][0] = [1,2,2]
        a['freq'][0,2:4] = [2,0]
        a['freq'][1,1] += 1
        d,x,_,active = inputs('EX','R19',a)
        self.assertFalse(active[:2].any() or x[:2].any())
        self.assertNotIn('kg',d)
        self.assertNotIn('word_context',d)

    def test_rerank_objectives(self):
        # Equal ItemKNN scores, first two share genre, first is in the head.
        x = np.zeros((6,12))
        x[0,11] = 1
        x[1:,0] = 1
        x[1:,1] = 1
        v = np.eye(12)
        v[1] = v[0]
        d = dict(mask=x,V=v)
        def top(name):
            s = scoring(name,d,x,'R21')[0]
            self.assert_signal(s,x.sum(0))
            return np.argsort(-s,kind='stable')[:2].tolist()
        self.assertEqual(top('OriginalOrder'),[0,1])
        self.assertEqual(top('MMR'),[0,2])
        # Head share 2/3. Halving it leaves the second head item tied.
        self.assertEqual(top('LongTail-xQuAD'),[0,1])
        # One prior item in each group gives equal initial shares.
        x[0,10] = 1
        x[5,:2] = 0
        x[5,11] = 1
        x[1:5,6:10] = np.eye(4)
        self.assertEqual(top('LongTail-xQuAD'),[0,2])


if __name__ == '__main__':
    unittest.main(verbosity=2)
