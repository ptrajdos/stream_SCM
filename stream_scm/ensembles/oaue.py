"""Online Accuracy Updated Ensemble (OAUE)."""

import numpy as np

from ._base import OnlineChunkEnsemble, normalize_rows

#: ``Double.MIN_VALUE`` in Java: the smallest positive double.
_JAVA_MIN_VALUE = np.nextafter(0.0, 1.0)


class OnlineAccuracyUpdatedEnsemble(OnlineChunkEnsemble):
    """Online Accuracy Updated Ensemble.

    Brzezinski, D., Stefanowski, J.: "Combining block-based and online methods
    in learning ensembles from concept drifting data streams", Information
    Sciences 265 (2014).  Port of ``OnlineAccuracyUpdatedEnsembleS`` /
    ``OnlineAccuracyUpdatedEnsembleSNoTree`` from StreamLearningPT (MOA).

    A candidate classifier learns from every window of ``window_size``
    instances.  At the end of the window it joins the ensemble, or replaces
    the member with the lowest weight if the ensemble is full and the candidate
    weighs more.  Member weights follow each member's mean squared error over
    the last ``window_size`` instances, against the error of a random
    classifier (MSEr) on the current class distribution.

    Parameters
    ----------
    base_estimator : estimator with ``partial_fit``, default=None
        Template for members; ``GaussianNB()`` when None.  Cloned for every
        new candidate.
    n_estimators : int, default=10
        Maximum number of ensemble members.
    window_size : int, default=500
        Window used to create candidates and to evaluate members.
    linear : bool, default=False
        Use the linear weighting function ``max(MSEr - MSE_i, tiny)`` instead
        of ``1 / (MSEr + MSE_i + tiny)``.
    batch_size : int or None, default=1
        Longest run of instances processed with fixed member models.
        ``1`` is the exact per-instance algorithm; larger values or ``None``
        are much faster.  See :mod:`stream_scm.ensembles._base`.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    ensemble_ : list
        Members; ``ensemble_[i].estimator`` is the fitted base estimator.
    weights_ : ndarray of shape (n_members,)
    mse_r_ : float
        MSE of a random classifier on the current window.
    n_seen_ : int
        Number of instances learned so far.

    Notes
    -----
    The MOA version caps the memory of Hoeffding-tree members; there is no
    such cap here (``...SNoTree`` behaviour).  If ``MSEr`` is 0 when a
    candidate joins, its weight is infinite (as in Java); prediction then uses
    the infinitely-weighted members only, with equal weights.
    """

    def __init__(self, base_estimator=None, n_estimators=10, window_size=500,
                 linear=False, batch_size=1):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.window_size = window_size
        self.linear = linear
        self.batch_size = batch_size

    def _init_state(self):
        w = int(self.window_size)
        self.ensemble_ = []
        self.weights_ = np.zeros(0)
        self.mse_r_ = 0.0
        self._birthday = np.zeros(0, dtype=np.int64)
        self._square_errors = np.zeros((0, w))
        self._mse = np.zeros(0)
        self._label_window = np.zeros(w, dtype=np.intp)
        self._class_counts = np.zeros(self.classes_.shape[0], dtype=np.int64)
        self._candidate = self._make_member()

    def _next_boundary(self, P):
        # The instance at global index g ends a window when (g + 1) % w == 0.
        w = int(self.window_size)
        return P + (w - 1 - P % w)

    def _member_weights(self, mse):
        with np.errstate(divide="ignore", over="ignore"):
            if self.linear:
                return np.maximum(self.mse_r_ - mse, _JAVA_MIN_VALUE)
            return 1.0 / (self.mse_r_ + mse + _JAVA_MIN_VALUE)

    def _candidate_weight(self):
        with np.errstate(divide="ignore", over="ignore"):
            if self.linear:
                return max(self.mse_r_, _JAVA_MIN_VALUE)
            return float(1.0 / (np.float64(self.mse_r_) + _JAVA_MIN_VALUE))

    def _process_segment(self, X, y, y_idx, cache):
        w = int(self.window_size)
        P = self.n_seen_
        L = y_idx.shape[0]
        steps = np.arange(L)

        # Class distribution of the last w labels (L <= w, positions distinct).
        positions = (P + steps) % w
        dropped = self._label_window[positions][P + steps >= w]
        n_classes = self.classes_.shape[0]
        self._class_counts += np.bincount(y_idx, minlength=n_classes)
        self._class_counts -= np.bincount(dropped, minlength=n_classes)
        self._label_window[positions] = y_idx
        p_c = self._class_counts / w
        self.mse_r_ = float(np.sum(p_c * (1.0 - p_c) ** 2))

        m = len(self.ensemble_)
        if m:
            votes = cache["members"] if cache is not None else self._votes(self.ensemble_, X)
            vote_sums = votes.sum(axis=2)
            true_votes = votes[:, steps, y_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                f = 1.0 - true_votes / vote_sums
            errors = np.where(vote_sums > 0, f * f, 1.0)
            # Each member keeps its last w squared errors in a ring buffer.
            ages = (P + 1 + steps)[None, :] - self._birthday[:, None]
            self._square_errors[np.arange(m)[:, None], ages % w] = errors
            self._mse = self._square_errors.sum(axis=1) / np.minimum(ages[:, -1], w)
            self.weights_ = self._member_weights(self._mse)

        if (P + L) % w == 0:
            self._end_window(P + L)
            for member in self.ensemble_:
                member.fit(X, y, self.classes_)
        else:
            self._candidate.fit(X, y, self.classes_)
            for member in self.ensemble_:
                member.fit(X, y, self.classes_)

    def _end_window(self, birthday):
        """Add the candidate (or let it replace the poorest member)."""
        weight = self._candidate_weight()
        w = int(self.window_size)
        if len(self.ensemble_) < int(self.n_estimators):
            self.ensemble_.append(self._candidate)
            self.weights_ = np.append(self.weights_, weight)
            self._birthday = np.append(self._birthday, birthday)
            self._square_errors = np.vstack([self._square_errors, np.zeros((1, w))])
            self._mse = np.append(self._mse, 0.0)
        else:
            poorest = int(np.argmin(self.weights_))
            if self.weights_[poorest] < weight:
                self.ensemble_[poorest] = self._candidate
                self.weights_[poorest] = weight
                self._birthday[poorest] = birthday
                self._square_errors[poorest] = 0.0
                self._mse[poorest] = 0.0
        self._candidate = self._make_member()

    def predict_proba(self, X):
        """Weighted vote of the members, normalised to probabilities."""
        X = self._validate_X(X)
        m = len(self.ensemble_)
        if m == 0:
            return np.full((X.shape[0], self.classes_.shape[0]), 1.0 / self.classes_.shape[0])
        votes = self._votes(self.ensemble_, X)
        self._store_cache(X, {"members": votes})

        weights = self.weights_
        if np.isinf(weights).any():
            weights = np.isinf(weights).astype(float)
        sums = votes.sum(axis=2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = np.where(sums > 0, votes / sums, 0.0)
        scale = np.where(weights > 0, weights, 0.0) / (m + 1.0)
        return normalize_rows(np.tensordot(scale, normalized, axes=1))
