"""Meta-learners for the CATE of a randomized email.

Every learner has the same signature::

    learner(X, t, y, X_new, *, propensity, params, seed) -> tau_hat for X_new

``propensity`` is the known randomization share (the experiment's design, not
an estimate). ``params`` are LightGBM settings shared by every base model.

S  one model on (X, t); tau = f(x, 1) - f(x, 0)
T  one model per arm; tau = mu1(x) - mu0(x)
X  impute individual effects with the other arm's model, regress them per arm,
   blend the two effect models by the propensity
DR regress the doubly robust pseudo-outcome built from cross-fitted mu0, mu1
R  regress (y - m(x)) / (t - e) with weights (t - e)^2, m cross-fitted
CF causal forest (econml, optional ``forest`` extra)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import KFold

N_CROSSFIT_FOLDS = 5

# Heavily regularized defaults for sparse binary outcomes (shallow trees, large
# leaves); ADR 002 shows why. Chosen on synthetic data, not tuned per dataset.
DEFAULT_PARAMS: dict = {
    "n_estimators": 150,
    "learning_rate": 0.03,
    "num_leaves": 7,
    "min_child_samples": 500,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "verbosity": -1,
}

Learner = Callable[..., np.ndarray]


def _clf(X, y, params, seed) -> LGBMClassifier:
    return LGBMClassifier(**params, random_state=seed).fit(X, np.asarray(y, dtype=int))


def _reg(X, y, params, seed, sample_weight=None) -> LGBMRegressor:
    reg_params = {k: v for k, v in params.items() if k != "class_weight"}  # classifiers only
    return LGBMRegressor(**reg_params, random_state=seed).fit(X, y, sample_weight=sample_weight)


def _p(model: LGBMClassifier, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def s_learner(X, t, y, X_new, *, propensity, params=DEFAULT_PARAMS, seed=0):
    model = _clf(X.assign(treatment=t), y, params, seed)
    return _p(model, X_new.assign(treatment=1)) - _p(model, X_new.assign(treatment=0))


def t_learner(X, t, y, X_new, *, propensity, params=DEFAULT_PARAMS, seed=0):
    t = np.asarray(t)
    mu1 = _clf(X[t == 1], y[t == 1], params, seed)
    mu0 = _clf(X[t == 0], y[t == 0], params, seed)
    return _p(mu1, X_new) - _p(mu0, X_new)


def x_learner(X, t, y, X_new, *, propensity, params=DEFAULT_PARAMS, seed=0):
    t, y = np.asarray(t), np.asarray(y, dtype=float)
    X1, X0 = X[t == 1], X[t == 0]
    mu1 = _clf(X1, y[t == 1], params, seed)
    mu0 = _clf(X0, y[t == 0], params, seed)
    tau1 = _reg(X1, y[t == 1] - _p(mu0, X1), params, seed)  # effect on the treated
    tau0 = _reg(X0, _p(mu1, X0) - y[t == 0], params, seed)  # effect on the controls
    return propensity * tau0.predict(X_new) + (1 - propensity) * tau1.predict(X_new)


def crossfit_arms(X, t, y, params, seed, n_folds=N_CROSSFIT_FOLDS):
    """Out-of-fold mu0(x), mu1(x): each customer is predicted by models that never saw them."""
    t, y = np.asarray(t), np.asarray(y)
    mu0, mu1 = np.zeros(len(y)), np.zeros(len(y))
    for fit, pred in KFold(n_folds, shuffle=True, random_state=seed).split(X):
        Xf, tf, yf = X.iloc[fit], t[fit], y[fit]
        mu1[pred] = _p(_clf(Xf[tf == 1], yf[tf == 1], params, seed), X.iloc[pred])
        mu0[pred] = _p(_clf(Xf[tf == 0], yf[tf == 0], params, seed), X.iloc[pred])
    return mu0, mu1


def dr_pseudo_outcome(t, y, mu0, mu1, propensity) -> np.ndarray:
    t, y, e = np.asarray(t), np.asarray(y, dtype=float), propensity
    return mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)


def dr_learner(X, t, y, X_new, *, propensity, params=DEFAULT_PARAMS, seed=0):
    mu0, mu1 = crossfit_arms(X, t, y, params, seed)
    phi = dr_pseudo_outcome(t, y, mu0, mu1, propensity)
    return _reg(X, phi, params, seed).predict(X_new)


def r_learner(X, t, y, X_new, *, propensity, params=DEFAULT_PARAMS, seed=0):
    t, y = np.asarray(t), np.asarray(y, dtype=float)
    m = np.zeros(len(y))
    for fit, pred in KFold(N_CROSSFIT_FOLDS, shuffle=True, random_state=seed).split(X):
        m[pred] = _p(_clf(X.iloc[fit], y[fit], params, seed), X.iloc[pred])
    resid_t = t - propensity  # never 0: propensity is strictly between 0 and 1
    model = _reg(X, (y - m) / resid_t, params, seed, sample_weight=resid_t**2)
    return model.predict(X_new)


def causal_forest(X, t, y, X_new, *, propensity, params=DEFAULT_PARAMS, seed=0):
    """Generalized random forest (econml); needs the ``forest`` extra.

    Ignores ``params`` (not a boosting model). The forest cannot take NaN or
    categories, so "never happened" recencies become -1 and categories are
    one-hot encoded.
    """
    try:
        from econml.grf import CausalForest
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise ImportError("causal forest needs `uv sync --extra forest`") from exc

    cols = pd.get_dummies(X, dtype=float).columns

    def encode(frame):
        enc = pd.get_dummies(frame, dtype=float).reindex(columns=cols, fill_value=0.0)
        return enc.fillna(-1.0).to_numpy()

    forest = CausalForest(
        n_estimators=200, min_samples_leaf=100, max_samples=0.5, random_state=seed, n_jobs=-1
    )
    forest.fit(encode(X), np.asarray(t), np.asarray(y, dtype=float))
    return forest.predict(encode(X_new)).ravel()


LEARNERS: dict[str, Learner] = {
    "S": s_learner,
    "T": t_learner,
    "X": x_learner,
    "DR": dr_learner,
    "R": r_learner,
    "CF": causal_forest,
}
BOOSTED = ["S", "T", "X", "DR", "R"]


def fit_predict(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    outcome: str,
    params: dict = DEFAULT_PARAMS,
    seed: int = 0,
) -> np.ndarray:
    """Fit learner ``name`` on ``train`` and return the CATE estimate for ``test``."""
    t = train["treatment"].to_numpy()
    return LEARNERS[name](
        train[features],
        t,
        train[outcome].to_numpy(),
        test[features],
        propensity=float(t.mean()),
        params=params,
        seed=seed,
    )
