import unittest

import numpy as np
from sklearn.metrics import cohen_kappa_score

from stream_scm.combiners import MeanCombiner, preprocess_supports
from stream_scm.quality import accuracy, get_quality_measure, kappa
from tests.reference import kappa as reference_kappa
from tests.reference import mean_combine


class QualityTest(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.true = rng.integers(3, size=200)
        self.pred = np.where(rng.random(200) < 0.7, self.true, rng.integers(3, size=200))
        self.cm = np.zeros((3, 3))
        np.add.at(self.cm, (self.pred, self.true), 1)

    def test_accuracy(self):
        self.assertAlmostEqual(accuracy(self.cm), np.mean(self.pred == self.true))
        self.assertEqual(accuracy(np.zeros((3, 3))), 0.0)

    def test_kappa(self):
        expected = 0.5 * (cohen_kappa_score(self.true, self.pred) + 1)
        self.assertAlmostEqual(kappa(self.cm), expected)
        self.assertAlmostEqual(kappa(self.cm), reference_kappa(self.cm))

    def test_stacked(self):
        stack = np.stack([self.cm, self.cm.T, np.eye(3) + 1e-6])
        np.testing.assert_allclose(kappa(stack), [reference_kappa(c) for c in stack])
        np.testing.assert_allclose(accuracy(stack), [accuracy(c) for c in stack])

    def test_lookup(self):
        self.assertIs(get_quality_measure("kappa"), kappa)
        self.assertIs(get_quality_measure(accuracy), accuracy)
        with self.assertRaises(ValueError):
            get_quality_measure("f1")


class CombinerTest(unittest.TestCase):

    def test_matches_reference(self):
        rng = np.random.default_rng(1)
        supports = rng.random((4, 30, 3))
        supports[0] /= supports[0].sum(axis=-1, keepdims=True)  # probabilities -> softmax
        supports[1] *= 5                                        # counts -> normalised
        supports[2, :5] = 0                                     # no vote
        weights = np.array([0.1, 0.4, 0.3, 0.2])
        got = MeanCombiner().combine(supports, weights)
        want = np.array([mean_combine(list(supports[:, i]), list(weights)) for i in range(30)])
        np.testing.assert_allclose(got, want, rtol=1e-12)

    def test_zero_weights(self):
        np.testing.assert_array_equal(MeanCombiner().combine(np.ones((2, 3, 2)), [0.0, 0.0]),
                                      np.zeros((3, 2)))

    def test_no_softmax(self):
        p = np.array([[[0.2, 0.8]]])
        np.testing.assert_allclose(preprocess_supports(p, softmax_low_sums=False), p)
        soft = preprocess_supports(p)
        np.testing.assert_allclose(soft, np.exp(p) / np.exp(p).sum(axis=-1, keepdims=True))


if __name__ == "__main__":
    unittest.main()
