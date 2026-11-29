"""Uplift evaluation metrics, written from the definitions.

Observed-outcome metrics (usable on real data):
    ``qini_curve`` / ``qini_coefficient``  Radcliffe (2007) Qini, optionally per customer
    ``uplift_curve`` / ``auuc``            treated rate - control rate among the top k
    ``decile_table``                       observed uplift per score decile

Oracle metrics (synthetic data only, need the true effect):
    ``pehe``            root mean squared error of the CATE estimate
    ``captured_share``  true effect captured by the top k, relative to a perfect ranking

Conventions
-----------
* Higher score = more likely to be persuaded; the population is ranked descending.
* Customers with tied scores are taken as one block: the curve is evaluated only at
  block boundaries, so the result never depends on input row order.
* A prefix with no control customers contributes ``Y_t(k)`` to the Qini curve
  (``Y_c(k) = 0``) instead of NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _cumulative(y, t, score):
    """Cumulative arm counts at each tie-block boundary, ranked by descending score."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    y, t, s = y[order], t[order], score[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])  # last index of each tie block
    cum = {
        "y_t": np.cumsum(y * t)[ends],
        "y_c": np.cumsum(y * (1 - t))[ends],
        "n_t": np.cumsum(t)[ends],
        "n_c": np.cumsum(1 - t)[ends],
    }
    return (ends + 1) / len(y), cum


def qini_curve(y, t, score) -> tuple[np.ndarray, np.ndarray]:
    """``(fractions, qini)`` starting at ``(0, 0)``; qini is in incremental conversions."""
    frac, c = _cumulative(y, t, score)
    ratio = np.divide(c["n_t"], c["n_c"], out=np.zeros_like(c["n_t"]), where=c["n_c"] > 0)
    qini = c["y_t"] - c["y_c"] * ratio
    return np.r_[0.0, frac], np.r_[0.0, qini]


def qini_coefficient(y, t, score, normalize: bool = False) -> float:
    """Area between the Qini curve and the random line from (0, 0) to (1, Q(1)).

    The raw value is in conversions and grows with the number of customers, so it
    cannot be compared across datasets. ``normalize=True`` divides by the number
    of customers, giving incremental conversions per customer.
    """
    frac, q = qini_curve(y, t, score)
    area = np.trapezoid(q - frac * q[-1], frac)
    return float(area / len(np.asarray(y)) if normalize else area)


def uplift_curve(y, t, score) -> tuple[np.ndarray, np.ndarray]:
    """``(fractions, treated_rate - control_rate)`` among the top fraction; NaN until
    the prefix holds at least one customer of each arm."""
    frac, c = _cumulative(y, t, score)
    with np.errstate(divide="ignore", invalid="ignore"):
        uplift = c["y_t"] / c["n_t"] - c["y_c"] / c["n_c"]
    uplift[(c["n_t"] == 0) | (c["n_c"] == 0)] = np.nan
    return frac, uplift


def auuc(y, t, score) -> float:
    """Trapezoidal area under the uplift curve over the range where it is defined."""
    frac, u = uplift_curve(y, t, score)
    ok = ~np.isnan(u)
    return float(np.trapezoid(u[ok], frac[ok])) if ok.sum() >= 2 else float("nan")


def decile_table(y, t, score, n_bins: int = 10) -> pd.DataFrame:
    """Observed uplift per score bin; bin 1 holds the highest scores.

    Ties straddling a bin edge are split by rank order, so bins have equal size.
    """
    df = pd.DataFrame(
        {"y": np.asarray(y, float), "t": np.asarray(t, int), "s": np.asarray(score, float)}
    )
    rank = (-df["s"]).rank(method="first")
    df["bin"] = pd.qcut(rank, n_bins, labels=range(1, n_bins + 1)).astype(int)
    g = df.groupby("bin")
    out = pd.DataFrame(
        {
            "n": g.size(),
            "n_treated": g["t"].sum(),
            "n_control": g["t"].apply(lambda s: (s == 0).sum()),
            "treated_rate": df[df["t"] == 1].groupby("bin")["y"].mean(),
            "control_rate": df[df["t"] == 0].groupby("bin")["y"].mean(),
            "mean_score": g["s"].mean(),
        }
    )
    out["uplift"] = out["treated_rate"] - out["control_rate"]
    return out.reset_index()


def pehe(true_tau, pred_tau) -> float:
    """Precision in estimating heterogeneous effects: RMSE of the CATE estimate."""
    d = np.asarray(pred_tau, float) - np.asarray(true_tau, float)
    return float(np.sqrt(np.mean(d**2)))


def captured_share(true_tau, score, k: float) -> float:
    """True effect in the top ``k`` share by ``score``, over the best achievable.

    NaN when the best achievable is not positive (e.g. nobody is affected).
    """
    true_tau = np.asarray(true_tau, float)
    m = max(1, round(k * len(true_tau)))
    picked = true_tau[np.argsort(-np.asarray(score, float), kind="stable")[:m]].sum()
    best = np.sort(true_tau)[::-1][:m].sum()
    return float(picked / best) if best > 0 else float("nan")
