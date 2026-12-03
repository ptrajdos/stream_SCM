"""Online ensembles for data streams, compatible with stream-learn."""

from .oaue import OnlineAccuracyUpdatedEnsemble
from .oque import OnlineQualityUpdatedEnsemble, OnlineQualityUpdatedEnsembleWithSampling

__all__ = [
    "OnlineAccuracyUpdatedEnsemble",
    "OnlineQualityUpdatedEnsemble",
    "OnlineQualityUpdatedEnsembleWithSampling",
]
