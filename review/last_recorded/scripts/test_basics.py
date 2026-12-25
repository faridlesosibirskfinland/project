"""F01–F06 synthetic contract tests. Run with python3 -I scripts/test_basics.py."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from core import cluster_labels, scoring

METHODS = (
    'Random', 'MostPopular', 'RecentPop', 'UserKNN', 'ItemKNN', 'ItemKNN-BM25',
    'AsymKNN', 'KMeans-Pop', 'KMeans-UserKNN', 'P3α', 'RP3β', 'SLIM', 'EASE',
    'iALS', 'BPR-MF', 'PureSVD',
)


def score(method, x, **data):
    return scoring(method, data, x, 'R01')


def clustered():
    # Five separated groups. One common item also links different groups.
    x = np.zeros((20, 26))
    x[:, 0] = 1
    for g in range(5):
        x[4*g:4*g+4, 1+3*g:4+3*g] = 1
        x[4*g+1:4*g+3, 16+2*g] = 1
        x[4*g+3, 17+2*g] = 1
    return x


class BasicMethods(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1., 1, 0, 0], [1., 0, 1, 0], [1., 0, 0, 0]])
        self.times = np.array([[1, 5, 99, 99], [2, 99, 4, 99], [3, 99, 99, 99]])

    def close(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9,
                                   equal_nan=False)

    def test_scope(self):
        groups = json.loads((ROOT / 'scope.json').read_text())['groups']
        expected = [m for i in range(1, 7) for m in groups[f'F{i:02}']['methods']]
        self.assertCountEqual(METHODS, expected)

    def test_controls(self):
        x = self.x
        self.close(score('MostPopular', x), [[3, 1, 1, 0]] * 3)
        self.close(score('RecentPop', x, last=self.times), [[0, 1, 0, 0]] * 3)
        sample = score('Random', x)
        self.close(sample[0, :3], [.7739560485559633, .4388784397520523, .8585979199113825])
        self.assertTrue(((sample >= 0) & (sample < 1)).all())
        self.close(sample, score('Random', x))

    def test_neighbors(self):
        x = self.x
        a, b = 1 / np.sqrt(2), 1 / np.sqrt(3)
        self.close(score('UserKNN', x), [[.5+a, 0, .5, 0], [.5+a, .5, 0, 0], [2*a, a, a, 0]])
        # Item profiles have lengths 3, 1, 1, 0. BM25 item scaling
        # cancels under cosine. User IDF differs for the last user.
        u, v = np.log(5/2.5), np.log(5/1.5)
        for method, forward, reverse in [
            ('ItemKNN', b, b),
            ('ItemKNN-BM25', u / np.sqrt(2*u*u+v*v), u / np.sqrt(2*u*u+v*v)),
            ('AsymKNN', 3**(-.3), 3**(-.7)),
        ]:
            with self.subTest(method=method):
                self.close(score(method, x), [[reverse, forward, forward, 0]]*2 +
                           [[0, forward, forward, 0]])

    def test_duplicate_seeds(self):
        # All five equally spaced seeds initially point to the same vector.
        ids = np.array([0,1,1,2,0,2,3,3,0,4,4,1,0,2,3,4,0])
        x = np.column_stack((np.ones(len(ids)), np.eye(5)[ids]))
        same = ids[:, None] == ids
        z = cluster_labels(x)
        np.testing.assert_array_equal(z[:, None] == z, same)
        for method in ('KMeans-Pop', 'KMeans-UserKNN'):
            self.close(score(method, x), (same.astype(float) - np.eye(len(x))) @ x)
        self.assertEqual(len(np.unique(cluster_labels(np.ones((3, 2))))), 1)

    def test_last_centroid_update(self):
        # This synthetic case moves a point across a boundary at update six.
        x = np.random.default_rng(459).integers(0, 2, (32, 8))
        z = cluster_labels(x)
        self.close(z, cluster_labels(x.astype(float)))
        centers = np.stack([x[z == j].mean(0) for j in range(5)])
        distances = np.linalg.norm(x[:, None] - centers, axis=-1)
        self.close(distances[np.arange(len(x)), z], distances.min(1))

    def test_cluster_scores(self):
        x = clustered()
        counts = score('KMeans-Pop', x)
        local = score('KMeans-UserKNN', x)
        for i, row in enumerate(x):
            peers = [j for j in range(len(x)) if j != i and j//4 == i//4]
            self.close(counts[i], sum(x[j] for j in peers))
            weights = [np.dot(row, x[j]) / np.sqrt(row.sum()*x[j].sum()) for j in peers]
            self.close(local[i], sum(w*x[j] for w, j in zip(weights, peers)))
        self.assertFalse(np.allclose(local, score('UserKNN', x)))
        self.assertFalse(np.allclose(local, counts))

    def test_neighbor_limit(self):
        x = np.ones((16, 1))
        for method in ('UserKNN', 'KMeans-UserKNN'):
            self.close(score(method, x), np.full_like(x, 12))
        self.close(score('KMeans-Pop', x), np.full_like(x, 15))

    def test_walks(self):
        f, r = (1/6)**.8, (1/2)**.8
        for method, reverse in [('P3α', r), ('RP3β', r / 3**.45)]:
            self.close(score(method, self.x), [[reverse, f, f, 0]]*2 + [[0, f, f, 0]])

    def test_linear(self):
        x = self.x
        # Predicting column 0 from two orthogonal unit columns.
        self.close(score('EASE', x)[:, 0], [1/16, 1/16, 0])
        # Each of these two SLIM coefficients follows a scalar recurrence.
        step = 1 / 5.2
        w = (.9 / 1.1) * (1 - (1 - step*1.1)**22)
        self.close(score('SLIM', x)[:, 0], [w, w, 0])
        for method in ('SLIM', 'EASE'):
            self.close(score(method, np.eye(4)), np.zeros((4, 4)))

    def test_ials_augmented_least_squares(self):
        def fit(matrix, factors):
            out = []
            for row in matrix:
                scale = np.sqrt(1 + 12*row)
                design = np.vstack((scale[:, None]*factors, np.sqrt(.12)*np.eye(6)))
                target = np.r_[scale*row, np.zeros(6)]
                out.append(np.linalg.lstsq(design, target, rcond=None)[0])
            return np.array(out)
        items = np.random.default_rng(72).normal(size=(4, 6)) * .1
        for _ in range(3):
            users = fit(self.x, items)
            items = fit(self.x.T, users)
        self.close(score('iALS', self.x), users @ items.T)

    def test_bpr_one_triple(self):
        # The single possible triple is updated twice. Check the gradient
        # independently with central differences of regularized log likelihood.
        def objective(theta):
            u, pos, neg = theta.reshape(3, 8)
            return -np.logaddexp(0, u @ (neg-pos)) - .005 * (theta @ theta)
        theta = np.random.default_rng(42).normal(0, .1, 24)
        for _ in range(2):
            grad = [(objective(theta+h)-objective(theta-h))/2e-5 for h in 1e-5*np.eye(24)]
            theta += .04 * np.array(grad)
        u, pos, neg = theta.reshape(3, 8)
        self.close(score('BPR-MF', np.array([[1., 0.]])), [[u@pos, u@neg]])
        for x in (np.ones((2, 3)), np.zeros((2, 3))):
            with self.assertRaisesRegex(ValueError, 'no BPR triples'):
                score('BPR-MF', x)

    def test_svd(self):
        # Seven orthogonal columns, with distinct squared norms from 1 to 7.
        x = np.repeat(np.eye(7), np.arange(1, 8), axis=0)
        expected = x.copy()
        expected[:, 0] = 0
        self.close(score('PureSVD', x), expected)

    def test_control_inputs(self):
        x = self.x
        self.close(score('Random', x), score('Random', 1-x))
        self.assertEqual(score('Random', x[:, :-1]).shape, (3, 3))
        self.close(score('MostPopular', x)[0]-score('MostPopular', x[:-1])[0], x[-1])
        times = self.times.copy()
        times[0, 1], times[1, 2] = 4, 5
        self.close(score('RecentPop', x, last=times), [[0, 0, 1, 0]] * 3)
        for method in ('Random', 'RecentPop'):
            result = score(method, x, last=self.times)
            self.assertGreater(np.ptp(result), 1e-8)
            self.assertFalse(np.allclose(result, score('MostPopular', x)))

    def test_input_effect(self):
        # Change co-occurrences while preserving every user and item count.
        x = clustered()
        modified = x.copy()
        modified[[3, 7], 17:20] = x[[7, 3], 17:20]
        for axis in (0, 1):
            self.close(modified.sum(axis), x.sum(axis))
        eligible = (x == 0) & (modified == 0)
        pop = score('MostPopular', x)
        self.close(pop, score('MostPopular', modified))
        for method in METHODS[3:]:
            with self.subTest(method=method):
                a, b = score(method, x), score(method, modified)
                self.assertEqual(a.shape, x.shape)
                self.assertEqual(b.shape, x.shape)
                self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
                self.assertGreater(np.ptp(a[eligible]), 1e-8)
                self.assertFalse(np.allclose(a[eligible], pop[eligible]))
                self.assertGreater(np.max(np.abs(a[eligible]-b[eligible])), 1e-8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
