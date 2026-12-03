"""Literal per-instance ports of the Java (StreamLearningPT) algorithms.

Deliberately slow and unvectorised, written line by line from the Java sources
without using the package's internals.  The tests check that the vectorised
estimators with ``batch_size=1`` reproduce these exactly.
"""

import numpy as np
from sklearn.base import clone
from sklearn.naive_bayes import GaussianNB

JAVA_MIN_VALUE = np.nextafter(0.0, 1.0)
EPS = 1e-6


def votes_of(estimator, n_trained, x, classes):
    if n_trained == 0:
        return np.zeros(len(classes))
    with np.errstate(all="ignore"):
        proba = estimator.predict_proba(x.reshape(1, -1))[0]
    return np.nan_to_num(proba, nan=0.0, posinf=0.0, neginf=0.0)


class Learner:
    def __init__(self, base):
        self.est = clone(base)
        self.n = 0

    def train(self, x, y, classes):
        self.est.partial_fit(x.reshape(1, -1), np.array([y]), classes=classes)
        self.n += 1

    def votes(self, x, classes):
        return votes_of(self.est, self.n, x, classes)


class RefOAUE:
    class CWM:
        def __init__(self, learner, w):
            self.c = learner
            self.birthday = 0
            self.sq = np.zeros(w)
            self.mse = 0.0

    def __init__(self, classes, base=None, n_members=10, w=500, linear=False):
        self.classes = np.asarray(classes)
        self.base = GaussianNB() if base is None else base
        self.n_members, self.w, self.linear = n_members, w, linear
        self.weights = []  # [weight, index]
        self.ensemble = []
        self.processed = 0
        self.window = [0] * w
        self.dist = [0] * len(classes)
        self.mse_r = 0.0
        self.candidate = self.CWM(Learner(self.base), w)

    def train(self, x, y):
        yi = int(np.searchsorted(self.classes, y))
        if self.processed < self.w:
            self.dist[yi] += 1
        else:
            self.dist[self.window[self.processed % self.w]] -= 1
            self.dist[yi] += 1
        self.window[self.processed % self.w] = yi
        self.processed += 1
        self.mse_r = 0.0
        for c in self.dist:
            p = c / self.w
            self.mse_r += p * ((1 - p) * (1 - p))
        if self.processed % self.w == 0:
            self.create_new(x, yi)
        else:
            self.candidate.c.train(x, y, self.classes)
            for i in range(len(self.ensemble)):
                self.weights[i][0] = self.compute_weight(i, x, yi)
        for m in self.ensemble:
            m.c.train(x, y, self.classes)

    def create_new(self, x, yi):
        with np.errstate(divide="ignore"):
            cw = float(np.float64(1.0) / (np.float64(self.mse_r) + JAVA_MIN_VALUE))
        if self.linear:
            cw = max(self.mse_r, JAVA_MIN_VALUE)
        for i in range(len(self.ensemble)):
            self.weights[i][0] = self.compute_weight(i, x, yi)
        self.candidate.birthday = self.processed
        if len(self.ensemble) < self.n_members:
            self.ensemble.append(self.candidate)
            self.weights.append([cw, len(self.ensemble) - 1])
        else:
            poorest = 0
            for i in range(1, len(self.weights)):
                if self.weights[i][0] < self.weights[poorest][0]:
                    poorest = i
            if self.weights[poorest][0] < cw:
                self.weights[poorest][0] = cw
                self.ensemble[self.weights[poorest][1]] = self.candidate
        self.candidate = self.CWM(Learner(self.base), self.w)

    def compute_weight(self, i, x, yi):
        d = self.w
        m = self.ensemble[i]
        t = self.processed - m.birthday
        votes = m.c.votes(x, self.classes)
        s = votes.sum()
        if s > 0:
            f = 1 - votes[yi] / s
            e = f * f
        else:
            e = 1.0
        if t > d:
            mse = m.mse + e / d - m.sq[t % d] / d
        else:
            mse = m.mse * (t - 1) / t + e / t
        m.sq[t % d] = e
        m.mse = mse
        if self.linear:
            return max(self.mse_r - mse, JAVA_MIN_VALUE)
        with np.errstate(divide="ignore"):
            return float(np.float64(1.0) / (self.mse_r + mse + JAVA_MIN_VALUE))

    def proba(self, x):
        combined = np.zeros(len(self.classes))
        weights = np.array([wi[0] for wi in self.weights])
        if np.isinf(weights).any():
            weights = np.isinf(weights).astype(float)
        for i in range(len(self.ensemble)):
            if weights[i] > 0:
                v = self.ensemble[self.weights[i][1]].c.votes(x, self.classes)
                if v.sum() > 0:
                    combined += v / v.sum() * (weights[i] / (len(self.ensemble) + 1.0))
        return combined


def kappa(cm):
    n = cm.shape[0]
    overall = diag = 0.0
    rows, cols = np.zeros(n), np.zeros(n)
    for r in range(n):
        for c in range(n):
            v = cm[r, c]
            overall += v
            if r == c:
                diag += v
            rows[r] += v
            cols[c] += v
    acc = diag / overall
    p_rand = sum(rows[i] * cols[i] / (overall * overall) for i in range(n))
    return 0.5 * ((acc - p_rand) / (1.0 - p_rand) + 1.0)


def mean_combine(raw, weights):
    """GeneralCombiner.preprocessRawPredictions + Weka MeanCombiner (weighted)."""
    processed = []
    for r in raw:
        s = r.sum()
        if abs(s) >= EPS:
            if s <= 1.0 + EPS:
                e = np.exp(r - r.max())
                processed.append(e / e.sum())
            else:
                processed.append(r / s)
        else:
            processed.append(r.copy())
    ws = sum(weights)
    if abs(ws) < EPS:
        return np.zeros(len(raw[0]))
    out = np.zeros(len(raw[0]))
    for c in range(len(out)):
        for j in range(len(processed)):
            out[c] += processed[j][c] * weights[j]
        out[c] /= ws
    if abs(out.sum()) >= EPS:
        out = out / out.sum()
    return out


class RefOQUE:
    def __init__(self, classes, base=None, n_members=11, w=100, threshold=0.5,
                 sampling=False, rng=None):
        self.classes = np.asarray(classes)
        self.C = len(classes)
        self.base = GaussianNB() if base is None else base
        self.n, self.w, self.threshold = n_members, w, threshold
        self.sampling, self.rng = sampling, rng
        self.ensemble = [None] * n_members
        self.cms = [self.new_cm() for _ in range(n_members)]
        self.weights = np.full(n_members, 1.0 / n_members)
        self.active = 0
        self.processed = 0
        self.init_candidate()

    def new_cm(self):
        return np.full((self.C, self.C), EPS)

    def init_candidate(self):
        self.candidate = Learner(self.base)
        self.cand_cm = self.new_cm()

    def update_cm(self, cm, learner, x, yi):
        v = learner.votes(x, self.classes)
        if abs(v.sum()) < EPS:
            return
        cm[int(np.argmax(v)), yi] += 1.0

    def train(self, x, y):
        yi = int(np.searchsorted(self.classes, y))
        for i in range(self.active):
            self.update_cm(self.cms[i], self.ensemble[i], x, yi)
        self.update_cm(self.cand_cm, self.candidate, x, yi)
        if self.processed > 0 and self.processed % self.w == 0:
            if self.active < self.n:
                self.ensemble[self.active] = self.candidate
                self.cms[self.active] = self.cand_cm
                self.active += 1
                self.init_candidate()
                self.update_weights()
            else:
                q = [kappa(cm) for cm in self.cms]
                mi = int(np.argmin(q))
                if q[mi] < kappa(self.cand_cm):
                    self.ensemble[mi] = self.candidate
                    self.cms[mi] = self.cand_cm
                    self.init_candidate()
                self.update_weights()
            for i in range(self.active):
                self.cms[i] = self.new_cm()
            self.cand_cm = self.new_cm()
        if self.sampling:
            if self.active == 1:
                if self.rng.random() < 0.5:
                    self.ensemble[0].train(x, y, self.classes)
            elif self.active > 1:
                self.ensemble[int(self.rng.integers(self.active))].train(x, y, self.classes)
        else:
            for i in range(self.active):
                self.ensemble[i].train(x, y, self.classes)
        self.candidate.train(x, y, self.classes)
        self.processed += 1

    def update_weights(self):
        q = np.zeros(self.n)
        nw = np.zeros(self.n)
        for i in range(self.active):
            q[i] = kappa(self.cms[i])
            nw[i] = q[i] if q[i] > self.threshold else 0.0
        if nw.sum() > EPS:
            nw = nw / nw.sum()
        elif q.sum() > EPS:
            nw = q / q.sum()
        else:
            nw = np.full(self.n, 1.0 / self.n)
        self.weights = nw

    def proba(self, x):
        if self.active == 0:
            return self.candidate.votes(x, self.classes)
        raw = [self.ensemble[i].votes(x, self.classes) for i in range(self.active)]
        return mean_combine(raw, list(self.weights[: self.active]))
