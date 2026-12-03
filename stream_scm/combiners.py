"""Combiners of ensemble member supports.

A combiner has one method, ``combine(supports, weights)``, where ``supports`` is
an array ``(n_members, n_samples, n_classes)`` and ``weights`` has shape
``(n_members,)``.  It returns combined supports ``(n_samples, n_classes)``.
"""

import numpy as np

from ._constants import WEKA_EPS


def preprocess_supports(supports, softmax_low_sums=True):
    """Bring every member's supports for a sample to a common scale.

    Port of ``GeneralCombiner.preprocessRawPredictions`` (StreamLearningPT):
    a support vector summing to 0 is kept as is; one summing to more than 1 is
    normalised to sum to 1; one summing to at most 1 goes through softmax.
    To make that choice deterministic for probability vectors, whose sums are 1
    only up to rounding, sums within ``1e-6`` of 1 count as "at most 1".
    With ``softmax_low_sums=False`` those vectors are normalised instead.
    """
    supports = np.asarray(supports, dtype=float)
    sums = supports.sum(axis=-1, keepdims=True)
    nonzero = np.abs(sums) >= WEKA_EPS
    out = supports.copy()
    if softmax_low_sums:
        soft = nonzero & (sums <= 1.0 + WEKA_EPS)
        scale = nonzero & ~soft
        if soft.any():
            shifted = np.exp(supports - supports.max(axis=-1, keepdims=True))
            shifted /= shifted.sum(axis=-1, keepdims=True)
            out = np.where(soft, shifted, out)
    else:
        scale = nonzero
    if scale.any():
        out = np.where(scale, supports / np.where(scale, sums, 1.0), out)
    return out


class MeanCombiner:
    """Weighted mean of preprocessed supports, normalised to sum to 1.

    Port of ``GeneralCombiner`` (StreamLearningPT) wrapping Weka's
    ``MeanCombiner`` (WekaEnsembleSystems), the default combiner of
    ``OnlineQualityUpdatedEnsemble``.  Returns zeros when the weights sum to 0.

    Parameters
    ----------
    softmax_low_sums : bool, default=True
        See :func:`preprocess_supports`.
    """

    def __init__(self, softmax_low_sums=True):
        self.softmax_low_sums = softmax_low_sums

    def combine(self, supports, weights):
        supports = preprocess_supports(supports, self.softmax_low_sums)
        weights = np.asarray(weights, dtype=float)
        weight_sum = weights.sum()
        if abs(weight_sum) < WEKA_EPS:
            return np.zeros(supports.shape[1:])
        combined = np.tensordot(weights, supports, axes=1) / weight_sum
        sums = combined.sum(axis=1, keepdims=True)
        nonzero = np.abs(sums) >= WEKA_EPS
        return np.where(nonzero, combined / np.where(nonzero, sums, 1.0), combined)

    def __repr__(self):
        return "MeanCombiner(softmax_low_sums=%r)" % (self.softmax_low_sums,)
