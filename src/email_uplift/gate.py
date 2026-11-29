"""The average effect: what to expect from an uplift model, and what to do without one.

Per campaign and outcome the gate reports the ATE (difference in means, Neyman
standard error), its z score, and the minimum detectable effect (MDE) at the
observed base rate and arm sizes. It does two jobs:

1. **Expectation before modelling.** ``z >= Z_STRONG`` means the backtest in
   ADR 004 always found a usable uplift model. Below that, a model may or may
   not find signal (a concentrated effect can hide inside an undetectable
   average), so the adjusted evaluation of ADR 003 decides. The gate is not a
   hard stop.
2. **The decision after evaluation** (``decide``):

   ``target``        evaluation found signal: rank customers (ADR 005 picks the cutoff)
   ``send_all``      no signal, ATE significantly positive. With z >= Z_STRONG the
                     explanation adds that segments were expected, so the features
                     are worth a look (or the effect really is uniform)
   ``send_none``     no signal, ATE significantly negative
   ``inconclusive``  no signal, ATE not detectable; the MDE says how far off the
                     test is (longer window, more frequent outcome, larger test)

``inconsistent`` marks an outcome whose campaigns show significant effects of
opposite sign: decide per campaign and do not pool them (ADR 005).
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

Z_SIGNIFICANT = NormalDist().inv_cdf(0.975)  # 1.96
Z_STRONG = 4.0  # ADR 004: every backtest run at or above it had a usable model


def ate(y, t) -> dict:
    y, t = np.asarray(y, dtype=float), np.asarray(t)
    y1, y0 = y[t == 1], y[t == 0]
    p1, p0 = y1.mean(), y0.mean()
    se = np.sqrt(p1 * (1 - p1) / len(y1) + p0 * (1 - p0) / len(y0))
    est = p1 - p0
    z = est / se if se > 0 else 0.0
    return {
        "n_treated": len(y1),
        "n_control": len(y0),
        "control_rate": p0,
        "ate": est,
        "se": se,
        "z": z,
        "ate_lo": est - Z_SIGNIFICANT * se,
        "ate_hi": est + Z_SIGNIFICANT * se,
    }


def mde(base_rate: float, n_treated: int, n_control: int, power: float = 0.8) -> float:
    """Smallest absolute effect a two-sided 5% test detects with ``power``."""
    z = Z_SIGNIFICANT + NormalDist().inv_cdf(power)
    return float(z * np.sqrt(base_rate * (1 - base_rate) * (1 / n_treated + 1 / n_control)))


def assess(df: pd.DataFrame, outcome: str, by: str = "campaign") -> pd.DataFrame:
    """One row per campaign: ATE, z, MDE, whether a model is expected, consistency."""
    rows = []
    for name, part in df.groupby(by, observed=True):
        stats = ate(part[outcome], part["treatment"])
        stats["mde"] = mde(stats["control_rate"], stats["n_treated"], stats["n_control"])
        rows.append({by: name, "outcome": outcome, **stats})
    table = pd.DataFrame(rows)
    table["strong"] = table["z"] >= Z_STRONG
    z = table["z"]
    table["inconsistent"] = bool((z >= Z_SIGNIFICANT).any() and (z <= -Z_SIGNIFICANT).any())
    return table


def decide(row: pd.Series, has_signal: bool) -> str:
    if has_signal:
        return "target"
    if row["z"] >= Z_SIGNIFICANT:
        return "send_all"
    if row["z"] <= -Z_SIGNIFICANT:
        return "send_none"
    return "inconclusive"


def explain(row: pd.Series, decision: str) -> str:
    """One line a marketer can act on."""
    head = (
        f"{row['campaign']} / {row['outcome']}: ATE {100 * row['ate']:+.2f} pp "
        f"(z = {row['z']:+.1f})"
    )
    text = {
        "target": "uplift model found persuadable customers; target them",
        "send_all": "real effect but no segment stands out; send to all",
        "send_none": "the email hurts and no segment stands out; send to none",
        "inconclusive": (
            f"no detectable effect; this test detects {100 * row['mde']:.2f} pp or more. "
            "Use a longer window, a more frequent outcome, or a larger test"
        ),
    }[decision]
    if decision == "send_all" and row["z"] >= Z_STRONG:
        text += " (segments usually show at this strength: check the features, or the effect is uniform)"
    suffix = "; effects flip sign across campaigns, do not pool" if row["inconsistent"] else ""
    return f"{head} -> {text}{suffix}"
