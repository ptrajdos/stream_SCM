"""Shared machinery for the online ensembles.

The original (MOA) algorithms process a stream one instance at a time: every
member predicts the instance, statistics are updated, the ensemble structure may
change on a window boundary, and only then are the members trained on it.

stream-learn hands the classifier whole chunks.  To stay fast, a chunk is cut
into *segments*: runs of consecutive instances that never cross a window
boundary (a boundary instance is always the last instance of its segment).
Within a segment every member predicts all instances at once, all bookkeeping is
vectorised with numpy, and every member is trained with a single
``partial_fit`` call.

``batch_size`` caps the segment length.  With ``batch_size=1`` the result is the
exact per-instance algorithm.  Larger values (or ``None``: whole segments) let a
member predict an instance with the model it had at the start of the segment,
which trades a small deviation from the per-instance algorithm for far fewer
calls to the base estimator.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class _Member:
    """A base estimator and the number of instances it has learned."""

    __slots__ = ("estimator", "n_seen")

    def __init__(self, estimator):
        self.estimator = estimator
        self.n_seen = 0

    def fit(self, X, y, classes):
        if X.shape[0] == 0:
            return
        self.estimator.partial_fit(X, y, classes=classes)
        self.n_seen += X.shape[0]

    def proba(self, X, classes):
        """Class supports in the column order of ``classes``.

        An estimator that has not been trained yet returns all zeros, like an
        untrained MOA classifier returns an empty vote.
        """
        n_classes = classes.shape[0]
        if self.n_seen == 0:
            return np.zeros((X.shape[0], n_classes))
        # A member that has seen few instances may produce NaN (e.g. GaussianNB
        # with zero variance); like stream-learn, treat that as no support.
        with np.errstate(all="ignore"):
            proba = self.estimator.predict_proba(X)
        if not np.isfinite(proba).all():
            proba = np.nan_to_num(proba, nan=0.0, posinf=0.0, neginf=0.0)
        est_classes = getattr(self.estimator, "classes_", None)
        if est_classes is None:
            if proba.shape[1] != n_classes:
                raise ValueError("The base estimator has no classes_ to map its output.")
            return proba
        if np.array_equal(est_classes, classes):
            return proba
        out = np.zeros((X.shape[0], n_classes))
        out[:, np.searchsorted(classes, est_classes)] = proba
        return out


def normalize_rows(supports):
    """Turn supports into probabilities; rows without support become uniform."""
    sums = supports.sum(axis=1, keepdims=True)
    positive = sums[:, 0] > 0
    out = np.full_like(supports, 1.0 / supports.shape[1], dtype=float)
    out[positive] = supports[positive] / sums[positive]
    return out


class OnlineChunkEnsemble(ClassifierMixin, BaseEstimator):
    """Base class: chunk segmentation, label encoding and the member-votes cache.

    Subclasses set the parameters below in ``__init__`` and implement
    ``_init_state``, ``_next_boundary``, ``_process_segment`` and
    ``predict_proba``.
    """

    base_estimator = None
    n_estimators = 10
    window_size = 500
    batch_size = 1

    def _init_state(self):
        raise NotImplementedError

    def _next_boundary(self, P):
        """Global index of the first instance at or after ``P`` that ends a segment."""
        raise NotImplementedError

    def _process_segment(self, X, y, y_idx, cache):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def _make_member(self):
        base = GaussianNB() if self.base_estimator is None else self.base_estimator
        return _Member(clone(base))

    # ------------------------------------------------------------------ API
    def fit(self, X, y, classes=None):
        """Forget everything and learn from ``X, y`` as one stream chunk."""
        self._reset()
        return self.partial_fit(X, y, classes)

    def partial_fit(self, X, y, classes=None):
        """Learn from one stream chunk, instance order preserved."""
        X, y = check_X_y(X, y)
        if not hasattr(self, "classes_"):
            self._check_params()
            self.classes_ = np.unique(y if classes is None else classes)
            self.n_features_in_ = X.shape[1]
            self.n_seen_ = 0
            self._votes_cache = None
            self._init_state()
        else:
            if X.shape[1] != self.n_features_in_:
                raise ValueError(
                    "X has %d features, but the ensemble was trained with %d."
                    % (X.shape[1], self.n_features_in_)
                )
            if classes is not None and not np.array_equal(np.unique(classes), self.classes_):
                raise ValueError("classes differ from those of the first partial_fit call.")

        y_idx = np.searchsorted(self.classes_, y)
        y_idx[y_idx == self.classes_.shape[0]] = 0
        if not np.array_equal(self.classes_[y_idx], y):
            raise ValueError("y contains labels that are not in classes.")

        cache = self._take_cache(X)
        n = X.shape[0]
        start = 0
        while start < n:
            P = self.n_seen_
            length = min(n - start, self._next_boundary(P) - P + 1)
            if self.batch_size is not None:
                length = min(length, self.batch_size)
            stop = start + length
            self._process_segment(
                X[start:stop],
                y[start:stop],
                y_idx[start:stop],
                self._slice_cache(cache, length) if start == 0 else None,
            )
            self.n_seen_ += length
            start = stop
        return self

    def predict(self, X):
        """Predict class labels."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    # -------------------------------------------------------------- helpers
    def _check_params(self):
        if int(self.n_estimators) < 1:
            raise ValueError("n_estimators must be >= 1.")
        if int(self.window_size) < 1:
            raise ValueError("window_size must be >= 1.")
        if self.batch_size is not None and int(self.batch_size) < 1:
            raise ValueError("batch_size must be None or >= 1.")

    def _reset(self):
        for attr in ("classes_", "n_features_in_", "n_seen_", "_votes_cache"):
            if hasattr(self, attr):
                delattr(self, attr)

    def _validate_X(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features, but the ensemble was trained with %d."
                % (X.shape[1], self.n_features_in_)
            )
        return X

    def _votes(self, members, X):
        """Supports of ``members`` for ``X``: array (n_members, n_samples, n_classes)."""
        if not members:
            return np.zeros((0, X.shape[0], self.classes_.shape[0]))
        return np.stack([m.proba(X, self.classes_) for m in members])

    # Member votes from the last prediction are reused when training on the
    # same chunk (test-then-train), so members do not predict it twice.  The
    # cache is valid only for an equal chunk and is dropped by any training.
    def _store_cache(self, X, payload):
        self._votes_cache = (np.array(X, copy=True), payload)

    def _take_cache(self, X):
        cache, self._votes_cache = getattr(self, "_votes_cache", None), None
        if cache is None:
            return None
        X_cached, payload = cache
        if X_cached.shape != X.shape or not np.array_equal(X_cached, X):
            return None
        return payload

    @staticmethod
    def _slice_cache(payload, length):
        if payload is None:
            return None
        return {k: (None if v is None else v[..., :length, :]) for k, v in payload.items()}
