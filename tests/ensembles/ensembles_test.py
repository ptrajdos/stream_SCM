import unittest

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import SGDClassifier

from stream_scm import (
    OnlineAccuracyUpdatedEnsemble,
    OnlineQualityUpdatedEnsemble,
    OnlineQualityUpdatedEnsembleWithSampling,
)
from tests.reference import RefOAUE, RefOQUE

try:
    import strlearn
except ImportError:  # pragma: no cover
    strlearn = None


def drifting_stream(n=700, n_classes=3, seed=0):
    """Two concepts glued together, with string labels to test encoding."""
    half = n // 2
    X1, y1 = make_classification(n_samples=half, n_features=6, n_informative=4,
                                 n_classes=n_classes, random_state=seed)
    X2, y2 = make_classification(n_samples=n - half, n_features=6, n_informative=4,
                                 n_classes=n_classes, random_state=seed + 1)
    labels = np.array(["a", "b", "c", "d"])[:n_classes]
    return np.vstack([X1, X2]), labels[np.concatenate([y1, y2])], labels


def chunks(n, size):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def normalize(p):
    s = p.sum()
    return p / s if s > 0 else np.full_like(p, 1.0 / p.shape[0])


ALL = (
    OnlineAccuracyUpdatedEnsemble,
    OnlineQualityUpdatedEnsemble,
    OnlineQualityUpdatedEnsembleWithSampling,
)


class ReferenceEquivalenceTest(unittest.TestCase):
    """With batch_size=1 the vectorised code must equal the per-instance port."""

    def run_against(self, clf, ref, X, y, chunk_size, predict_first):
        for sl in chunks(len(y), chunk_size):
            if predict_first and hasattr(clf, "classes_"):
                got = clf.predict_proba(X[sl])
                want = np.array([normalize(ref.proba(x)) for x in X[sl]])
                np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
            clf.partial_fit(X[sl], y[sl], classes=ref.classes)
            for x, t in zip(X[sl], y[sl]):
                ref.train(x, t)

    def test_oaue(self):
        X, y, classes = drifting_stream()
        for linear in (False, True):
            for predict_first in (True, False):
                with self.subTest(linear=linear, predict_first=predict_first):
                    clf = OnlineAccuracyUpdatedEnsemble(n_estimators=3, window_size=50,
                                                        linear=linear, batch_size=1)
                    ref = RefOAUE(classes, n_members=3, w=50, linear=linear)
                    self.run_against(clf, ref, X, y, 37, predict_first)
                    np.testing.assert_allclose(clf.weights_, [w[0] for w in ref.weights], rtol=1e-9)
                    self.assertEqual(clf.mse_r_, ref.mse_r)

    def test_oque(self):
        X, y, classes = drifting_stream()
        for predict_first in (True, False):
            with self.subTest(predict_first=predict_first):
                clf = OnlineQualityUpdatedEnsemble(n_estimators=3, window_size=40, batch_size=1)
                ref = RefOQUE(classes, n_members=3, w=40)
                self.run_against(clf, ref, X, y, 33, predict_first)
                np.testing.assert_allclose(clf.weights_, ref.weights, rtol=1e-9)
                self.assertEqual(len(clf.ensemble_), ref.active)

    def test_oque_sampling(self):
        X, y, classes = drifting_stream()
        clf = OnlineQualityUpdatedEnsembleWithSampling(
            n_estimators=3, window_size=40, batch_size=1, random_state=np.random.default_rng(5))
        ref = RefOQUE(classes, n_members=3, w=40, sampling=True, rng=np.random.default_rng(5))
        self.run_against(clf, ref, X, y, 33, True)
        np.testing.assert_allclose(clf.weights_, ref.weights, rtol=1e-9)


class BehaviourTest(unittest.TestCase):

    def test_all_batch_sizes_learn(self):
        X, y, classes = drifting_stream(n=1200)
        for cls in ALL:
            for batch_size in (1, 16, None):
                with self.subTest(cls=cls.__name__, batch_size=batch_size):
                    clf = cls(window_size=60, batch_size=batch_size)
                    correct = total = 0
                    for sl in chunks(len(y), 100):
                        if hasattr(clf, "classes_"):
                            proba = clf.predict_proba(X[sl])
                            np.testing.assert_allclose(proba.sum(axis=1), 1.0)
                            correct += np.sum(clf.predict(X[sl]) == y[sl])
                            total += sl.stop - sl.start
                        clf.partial_fit(X[sl], y[sl], classes)
                    self.assertGreater(correct / total, 0.5)
                    self.assertEqual(clf.n_seen_, len(y))
                    self.assertTrue(set(clf.predict(X[:50])) <= set(classes))

    def test_cache_does_not_change_results(self):
        X, y, classes = drifting_stream()
        for cls in ALL:
            for batch_size in (1, None):
                with self.subTest(cls=cls.__name__, batch_size=batch_size):
                    kwargs = dict(window_size=45, batch_size=batch_size)
                    if cls is OnlineQualityUpdatedEnsembleWithSampling:
                        kwargs["random_state"] = 3
                    a, b = cls(**kwargs), cls(**kwargs)
                    for sl in chunks(len(y), 50):
                        if hasattr(a, "classes_"):
                            a.predict(X[sl])
                            b.predict(X[sl] + 1.0)  # different chunk: cache unused
                        a.partial_fit(X[sl], y[sl], classes)
                        b.partial_fit(X[sl], y[sl], classes)
                    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))

    def test_fit_resets(self):
        X, y, classes = drifting_stream()
        for cls in ALL:
            with self.subTest(cls=cls.__name__):
                clf = cls(window_size=50, batch_size=None)
                clf.partial_fit(X[:300], y[:300], classes)
                clf.fit(X[300:350], y[300:350])
                self.assertEqual(clf.n_seen_, 50)

    def test_errors(self):
        X, y, classes = drifting_stream(n=200)
        for cls in ALL:
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(NotFittedError):
                    cls().predict(X)
                clf = cls(window_size=50).partial_fit(X[:100], y[:100], classes)
                with self.assertRaises(ValueError):
                    clf.predict(X[:, :3])
                with self.assertRaises(ValueError):
                    clf.partial_fit(X[:10], np.array(["z"] * 10))
                with self.assertRaises(ValueError):
                    cls(window_size=0).partial_fit(X, y)

    def test_other_base_estimator_and_clone(self):
        X, y, classes = drifting_stream(n=600)
        for cls in ALL:
            with self.subTest(cls=cls.__name__):
                clf = cls(base_estimator=SGDClassifier(loss="log_loss", random_state=0),
                          window_size=50, batch_size=None)
                clf2 = clone(clf)
                for sl in chunks(len(y), 100):
                    clf2.partial_fit(X[sl], y[sl], classes)
                self.assertEqual(clf2.predict_proba(X[:5]).shape, (5, len(classes)))
                self.assertFalse(hasattr(clf, "classes_"))

    def test_oque_accuracy_measure(self):
        X, y, classes = drifting_stream(n=600)
        clf = OnlineQualityUpdatedEnsemble(quality_measure="accuracy", window_size=50, batch_size=None)
        clf.partial_fit(X, y, classes)
        self.assertAlmostEqual(clf.weights_.sum(), 1.0)
        with self.assertRaises(ValueError):
            OnlineQualityUpdatedEnsemble(quality_measure="nope").partial_fit(X, y)


@unittest.skipIf(strlearn is None, "stream-learn is not installed")
class StreamLearnTest(unittest.TestCase):

    def stream(self):
        return strlearn.streams.StreamGenerator(n_chunks=12, chunk_size=200, n_classes=3,
                                                n_informative=5, n_drifts=1, random_state=7)

    def test_test_then_train(self):
        clfs = [cls(window_size=100, batch_size=None) for cls in ALL]
        evaluator = strlearn.evaluators.TestThenTrain()
        evaluator.process(self.stream(), clfs)
        self.assertEqual(evaluator.scores.shape[:2], (3, 11))
        self.assertTrue((evaluator.scores.mean(axis=1)[:, 0] > 0.5).all())

    def test_prequential(self):
        clfs = [cls(window_size=100, batch_size=None) for cls in ALL]
        evaluator = strlearn.evaluators.Prequential()
        evaluator.process(self.stream(), clfs, interval=50)
        self.assertTrue(np.isfinite(evaluator.scores).all())


if __name__ == "__main__":
    unittest.main()
