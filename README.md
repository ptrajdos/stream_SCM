# stream_SCM

Online ensemble classifiers for data streams, ported from the MOA-based Java
library StreamLearningPT. The estimators follow the scikit-learn API
(`partial_fit(X, y, classes)`, `predict`, `predict_proba`), so they work with
[stream-learn](https://pypi.org/project/stream-learn/) evaluators such as
`TestThenTrain` and `Prequential`.

| Class | Java original |
|---|---|
| `OnlineAccuracyUpdatedEnsemble` | `OnlineAccuracyUpdatedEnsembleS`, `OnlineAccuracyUpdatedEnsembleSNoTree` |
| `OnlineQualityUpdatedEnsemble` | `OnlineQualityUpdatedEnsemble` |
| `OnlineQualityUpdatedEnsembleWithSampling` | `OnlineQualityUpdatedEnsembleWithSampling` |
| `stream_scm.quality.kappa`, `accuracy` | `QualityMeasureKappa`, `QualityMeasureAccuracy` |
| `stream_scm.combiners.MeanCombiner` | `GeneralCombiner` with Weka `MeanCombiner` |

Any classifier with `partial_fit` can be a member (`base_estimator`); the
default is `GaussianNB()`.

## Usage

```python
import strlearn as sl
from stream_scm import OnlineAccuracyUpdatedEnsemble, OnlineQualityUpdatedEnsemble

stream = sl.streams.StreamGenerator(n_chunks=50, chunk_size=200, n_drifts=1)
clfs = [
    OnlineAccuracyUpdatedEnsemble(n_estimators=10, window_size=500),
    OnlineQualityUpdatedEnsemble(n_estimators=11, window_size=100, batch_size=None),
]
evaluator = sl.evaluators.TestThenTrain()
evaluator.process(stream, clfs)
print(evaluator.scores.mean(axis=1))
```

## Speed: `batch_size`

The original algorithms are per-instance: each member predicts an instance,
statistics are updated, and only then do the members learn it. Each chunk is
split into segments that end at window boundaries. Bookkeeping within a segment
is vectorised with numpy, and each member predicts and learns a segment in one
call.

* `batch_size=1` (default) gives exactly the per-instance algorithm. Most of the
  time is spent in the base estimator's own `predict_proba`/`partial_fit`
  calls, one per instance and member.
* `batch_size=None` (or any `k > 1`) predicts each segment with the members as
  they were at its start. Window boundaries, candidate creation and replacement
  still happen at the exact instances. With `GaussianNB` it runs about 40–50
  times faster, with very similar accuracy.

Member predictions computed by `predict` are reused by the following
`partial_fit` on the same chunk (test-then-train), so members do not predict a
chunk twice. With scikit-learn members, `sklearn.set_config(assume_finite=True)`
also skips a costly input check on every call.

## Differences from the Java version

* There is no memory cap for Hoeffding-tree members (the `...SNoTree` behaviour).
* Untrained members, and members whose `predict_proba` returns NaN (for example
  `GaussianNB` after very few instances), count as giving no support, as in
  stream-learn.
* `predict_proba` is normalised; rows with no support become uniform, so
  `predict` still returns the first class, as MOA does for an empty vote.
* `MeanCombiner` keeps the original preprocessing: a support vector summing to
  at most 1 goes through softmax. Probability vectors from scikit-learn always
  fall in this case. "At most 1" allows a `1e-6` tolerance so that rounding does
  not decide it. Use `MeanCombiner(softmax_low_sums=False)` to normalise them
  instead.
* If a new OAUE member gets an infinite weight (`MSEr = 0`, as in Java), the
  prediction uses only the infinitely-weighted members, with equal weights.

The test-only harness classes (`OracleClassifier`, `ClassifierTrainer`) and the
MOA/Weka plumbing (`HeaderUpdateClassifier`, `SingleClassifierEnhancer`,
`MOAOptionUtilsPT`) have no counterpart here.

## Development

```
make test        # unittest + coverage in ./venv
make tox_check   # test matrix of Python and scikit-learn versions
```

`tests/reference.py` contains literal per-instance ports of the Java
algorithms. The tests check that the vectorised estimators with `batch_size=1`
reproduce them.
