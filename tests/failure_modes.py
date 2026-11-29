"""Naive approaches, kept so tests can show how they fail."""

import numpy as np

from email_uplift.learners import _clf, _p


def in_sample_arm_models(X, t, y, params, seed):
    """mu0, mu1 fitted and predicted on the same customers (no cross-fitting)."""
    t, y = np.asarray(t), np.asarray(y)
    mu1 = _p(_clf(X[t == 1], y[t == 1], params, seed), X)
    mu0 = _p(_clf(X[t == 0], y[t == 0], params, seed), X)
    return mu0, mu1
