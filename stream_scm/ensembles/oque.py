"""Online Quality Updated Ensemble (OQUE) and its sampling variant."""

import numpy as np
from sklearn.utils import check_random_state

from .._constants import WEKA_EPS
from ..combiners import MeanCombiner
from ..quality import get_quality_measure
from ._base import OnlineChunkEnsemble, normalize_rows


class OnlineQualityUpdatedEnsemble(OnlineChunkEnsemble):
    """Online Quality Updated Ensemble.

    Port of ``OnlineQualityUpdatedEnsemble`` from StreamLearningPT (MOA).

    A candidate classifier learns from every instance.  Each member, and the
    candidate, keeps a confusion matrix of its predictions over the current
    window.  When a window of ``window_size`` instances ends, the candidate
    joins the ensemble while there is room; afterwards it replaces the member
    with the lowest quality if its own quality is higher.  Member weights are
    the qualities above ``quality_threshold``, normalised.  The confusion
    matrices then restart.

    Parameters
    ----------
    base_estimator : estimator with ``partial_fit``, default=None
        Template for members; ``GaussianNB()`` when None.
    n_estimators : int, default=11
        Maximum number of ensemble members.
    window_size : int, default=100
        Length of the window between ensemble updates.
    quality_measure : {"kappa", "accuracy"} or callable, default="kappa"
        Quality of a confusion matrix (see :mod:`stream_scm.quality`).  A
        callable takes an array ``(..., C, C)`` indexed
        ``[predicted, true]`` and returns one value per matrix.
    quality_threshold : float, default=0.5
        Members with quality at or below it get weight 0.
    combiner : object with ``combine(supports, weights)``, default=None
        Combines member supports; :class:`~stream_scm.combiners.MeanCombiner`
        when None.
    batch_size : int or None, default=1
        Longest run of instances processed with fixed member models.
        ``1`` is the exact per-instance algorithm; larger values or ``None``
        are much faster.  See :mod:`stream_scm.ensembles._base`.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    ensemble_ : list
        Active members; ``ensemble_[i].estimator`` is the fitted estimator.
    weights_ : ndarray of shape (n_estimators,)
        Weights of the member slots; the first ``len(ensemble_)`` are used.
    n_seen_ : int
        Number of instances learned so far.
    """

    def __init__(self, base_estimator=None, n_estimators=11, window_size=100,
                 quality_measure="kappa", quality_threshold=0.5, combiner=None,
                 batch_size=1):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.window_size = window_size
        self.quality_measure = quality_measure
        self.quality_threshold = quality_threshold
        self.combiner = combiner
        self.batch_size = batch_size

    # ---------------------------------------------------------------- state
    def _check_params(self):
        super()._check_params()
        get_quality_measure(self.quality_measure)
        if not 0.0 <= float(self.quality_threshold) <= 1.0:
            raise ValueError("quality_threshold must be in [0, 1].")

    def _init_state(self):
        n = int(self.n_estimators)
        n_classes = self.classes_.shape[0]
        self._measure = get_quality_measure(self.quality_measure)
        self._combiner = MeanCombiner() if self.combiner is None else self.combiner
        self.ensemble_ = []
        self.weights_ = np.full(n, 1.0 / n)
        self._confusion = np.full((n, n_classes, n_classes), WEKA_EPS)
        self._candidate = self._make_member()
        self._candidate_confusion = np.full((n_classes, n_classes), WEKA_EPS)

    def _next_boundary(self, P):
        # The ensemble is updated before learning instance g when g > 0 and
        # g % w == 0, so that instance ends its segment.
        w = int(self.window_size)
        if P > 0 and P % w == 0:
            return P
        return (P // w + 1) * w

    # ------------------------------------------------------------- learning
    @staticmethod
    def _add_predictions(confusion, votes, y_idx):
        """Count argmax predictions; votes summing to 0 are not counted."""
        counted = np.abs(votes.sum(axis=-1)) >= WEKA_EPS
        predicted = np.argmax(votes, axis=-1)
        if votes.ndim == 2:
            np.add.at(confusion, (predicted[counted], y_idx[counted]), 1.0)
        else:
            member, sample = np.nonzero(counted)
            np.add.at(confusion, (member, predicted[member, sample], y_idx[sample]), 1.0)

    def _process_segment(self, X, y, y_idx, cache):
        L = y_idx.shape[0]
        m = len(self.ensemble_)
        members_before = list(self.ensemble_)
        old_candidate = self._candidate

        if m:
            votes = cache["members"] if cache is not None and cache["members"] is not None \
                else self._votes(members_before, X)
            self._add_predictions(self._confusion[:m], votes, y_idx)
        if cache is not None and cache["candidate"] is not None:
            candidate_votes = cache["candidate"]
        else:
            candidate_votes = old_candidate.proba(X, self.classes_)
        self._add_predictions(self._candidate_confusion, candidate_votes, y_idx)

        last = self.n_seen_ + L - 1
        boundary = last > 0 and last % int(self.window_size) == 0
        if boundary:
            self._end_window()

        self._train(X, y, members_before, old_candidate, boundary)

    def _end_window(self):
        m = len(self.ensemble_)
        n_classes = self.classes_.shape[0]
        if m < int(self.n_estimators):
            self.ensemble_.append(self._candidate)
            self._confusion[m] = self._candidate_confusion
            self._candidate = self._make_member()
            self._candidate_confusion = np.empty((n_classes, n_classes))
        else:
            qualities = self._measure(self._confusion)
            poorest = int(np.argmin(qualities))
            if qualities[poorest] < self._measure(self._candidate_confusion):
                self.ensemble_[poorest] = self._candidate
                self._confusion[poorest] = self._candidate_confusion
                self._candidate = self._make_member()
                self._candidate_confusion = np.empty((n_classes, n_classes))
        self._update_weights()
        self._confusion[: len(self.ensemble_)] = WEKA_EPS
        self._candidate_confusion[...] = WEKA_EPS

    def _update_weights(self):
        n = int(self.n_estimators)
        m = len(self.ensemble_)
        qualities = np.zeros(n)
        qualities[:m] = self._measure(self._confusion[:m])
        weights = np.zeros(n)
        weights[:m] = np.where(qualities[:m] > self.quality_threshold, qualities[:m], 0.0)
        if weights.sum() > WEKA_EPS:
            weights /= weights.sum()
        elif qualities.sum() > WEKA_EPS:
            weights = qualities / qualities.sum()
        else:
            weights = np.full(n, 1.0 / n)
        self.weights_ = weights

    def _train(self, X, y, members_before, old_candidate, boundary):
        """Every member and a surviving candidate learn the whole segment;
        a candidate created at the boundary learns only the boundary instance."""
        for member in self.ensemble_:
            member.fit(X, y, self.classes_)
        if self._candidate is old_candidate:
            self._candidate.fit(X, y, self.classes_)
        else:
            self._candidate.fit(X[-1:], y[-1:], self.classes_)

    # ----------------------------------------------------------- prediction
    def predict_proba(self, X):
        """Combined supports of the active members (the candidate's before
        any member exists), normalised to probabilities."""
        X = self._validate_X(X)
        m = len(self.ensemble_)
        if m == 0:
            votes = self._candidate.proba(X, self.classes_)
            self._store_cache(X, {"members": None, "candidate": votes})
            return normalize_rows(votes)
        votes = self._votes(self.ensemble_, X)
        self._store_cache(X, {"members": votes, "candidate": None})
        return normalize_rows(self._combiner.combine(votes, self.weights_[:m]))


class OnlineQualityUpdatedEnsembleWithSampling(OnlineQualityUpdatedEnsemble):
    """OQUE in which each instance trains one randomly chosen member.

    Port of ``OnlineQualityUpdatedEnsembleWithSampling`` from StreamLearningPT.
    With one member, it learns each instance with probability 1/2; with more,
    one member drawn uniformly learns it.  The candidate learns every instance.

    Parameters are those of :class:`OnlineQualityUpdatedEnsemble`, plus

    random_state : int, RandomState, Generator or None, default=None
        Seed of the member sampling.
    """

    def __init__(self, base_estimator=None, n_estimators=11, window_size=100,
                 quality_measure="kappa", quality_threshold=0.5, combiner=None,
                 batch_size=1, random_state=None):
        super().__init__(
            base_estimator=base_estimator, n_estimators=n_estimators,
            window_size=window_size, quality_measure=quality_measure,
            quality_threshold=quality_threshold, combiner=combiner,
            batch_size=batch_size,
        )
        self.random_state = random_state

    def _init_state(self):
        super()._init_state()
        if isinstance(self.random_state, np.random.Generator):
            self._rng = self.random_state
        else:
            seed = check_random_state(self.random_state).randint(np.iinfo(np.int32).max)
            self._rng = np.random.default_rng(seed)

    def _draw(self, n_members, n_rows):
        """Index of the member learning each row; -1 for none."""
        if n_members == 0 or n_rows == 0:
            return np.full(n_rows, -1)
        if n_members == 1:
            return np.where(self._rng.random(n_rows) < 0.5, 0, -1)
        return self._rng.integers(n_members, size=n_rows)

    def _train(self, X, y, members_before, old_candidate, boundary):
        L = X.shape[0]
        n_before = L - 1 if boundary else L
        masks = {}

        def assign(members, rows, chosen):
            for k, member in enumerate(members):
                hit = rows[chosen == k]
                if hit.size:
                    mask = masks.setdefault(id(member), (member, np.zeros(L, dtype=bool)))[1]
                    mask[hit] = True

        rows = np.arange(n_before)
        assign(members_before, rows, self._draw(len(members_before), n_before))
        if boundary:
            assign(self.ensemble_, np.array([L - 1]), self._draw(len(self.ensemble_), 1))

        # The candidate learns everything it saw while being the candidate.
        candidate_rows = masks.setdefault(id(old_candidate), (old_candidate, np.zeros(L, dtype=bool)))[1]
        if self._candidate is old_candidate:
            candidate_rows[:] = True
        else:
            candidate_rows[:n_before] = True
            self._candidate.fit(X[-1:], y[-1:], self.classes_)

        alive = {id(member) for member in self.ensemble_}
        alive.add(id(self._candidate))
        for key, (member, mask) in masks.items():
            if key in alive and mask.any():
                member.fit(X[mask], y[mask], self.classes_)
