"""Quality measures computed from confusion matrices.

A confusion matrix is indexed ``[predicted_class, true_class]``.  Every measure
accepts a single matrix ``(C, C)`` or a stack ``(..., C, C)`` and returns one
value per matrix, so all ensemble members are scored in one call.  Higher values
mean better classification; the best value is 1 and the worst is 0.
"""

import numpy as np

from ._constants import WEKA_EPS


def accuracy(confusion):
    """Accuracy; 0 for an empty matrix."""
    confusion = np.asarray(confusion, dtype=float)
    total = confusion.sum(axis=(-2, -1))
    diagonal = np.trace(confusion, axis1=-2, axis2=-1)
    empty = np.abs(total) < WEKA_EPS
    return np.where(empty, 0.0, diagonal / np.where(empty, 1.0, total))


def kappa(confusion):
    """Cohen's kappa rescaled to [0, 1]: ``(kappa + 1) / 2``."""
    confusion = np.asarray(confusion, dtype=float)
    total = confusion.sum(axis=(-2, -1))
    diagonal = np.trace(confusion, axis1=-2, axis2=-1)
    p_random = (confusion.sum(axis=-1) * confusion.sum(axis=-2)).sum(axis=-1) / (total * total)
    with np.errstate(divide="ignore", invalid="ignore"):
        pre_kappa = (diagonal / total - p_random) / (1.0 - p_random)
    return 0.5 * (pre_kappa + 1.0)


QUALITY_MEASURES = {"accuracy": accuracy, "kappa": kappa}


def get_quality_measure(measure):
    """Resolve a measure given by name (``"kappa"``, ``"accuracy"``) or as a callable."""
    if callable(measure):
        return measure
    try:
        return QUALITY_MEASURES[measure]
    except KeyError:
        raise ValueError(
            "Unknown quality measure %r; use one of %s or a callable."
            % (measure, sorted(QUALITY_MEASURES))
        ) from None
