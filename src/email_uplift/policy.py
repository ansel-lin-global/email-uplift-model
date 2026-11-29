"""From uplift scores to a send list.

A ranking is not a decision: someone has to say how many customers get the
email. ``targeting_curve`` estimates, for each share of customers emailed
(top-ranked first), the incremental conversions from the observed treated and
control rates inside that share. ``choose_share`` picks the share with the
highest net gain once each email carries a cost, and send-to-all and
send-to-none are always on the menu (shares 1 and 0).

Costs are in conversions: ``cost_per_send = 0.001`` means an email costs a
thousandth of what a conversion is worth (unsubscribes, fatigue, sending).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SHARES = np.round(np.linspace(0, 1, 21), 2)
COST_PER_SEND = 0.001  # assumption, see module docstring


def targeting_curve(y, t, score, shares=SHARES) -> pd.DataFrame:
    y, t = np.asarray(y, dtype=float), np.asarray(t)
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    y, t = y[order], t[order]
    n = len(y)
    rows = []
    for share in shares:
        m = round(share * n)
        yt, tt = y[:m], t[:m]
        n_t, n_c = (tt == 1).sum(), (tt == 0).sum()
        if m == 0:
            uplift = 0.0
        elif n_t == 0 or n_c == 0:
            uplift = np.nan
        else:
            uplift = yt[tt == 1].mean() - yt[tt == 0].mean()
        rows.append({"share": share, "n_sent": m, "uplift": uplift, "incremental": uplift * m})
    return pd.DataFrame(rows)


def choose_share(curve: pd.DataFrame, cost_per_send: float = COST_PER_SEND) -> float:
    net = curve["incremental"] - cost_per_send * curve["n_sent"]
    return float(curve.loc[net.fillna(-np.inf).idxmax(), "share"])


def true_incremental(true_tau, score, share: float) -> float:
    """Oracle: true incremental conversions from emailing the top ``share``."""
    true_tau = np.asarray(true_tau, dtype=float)
    m = round(share * len(true_tau))
    return float(true_tau[np.argsort(-np.asarray(score, dtype=float), kind="stable")[:m]].sum())


def choose_and_estimate(y, t, score, cost_per_send: float = COST_PER_SEND, seed: int = 0):
    """Pick the share on one random half, estimate its gain on the other.

    Choosing the best of many shares and reporting its gain on the same
    customers overstates the gain (winner's curse). Returns ``(share,
    incremental, se)`` scaled to the whole population; ``se`` is the standard
    error of the held-out estimate.
    """
    y, t, score = np.asarray(y, dtype=float), np.asarray(t), np.asarray(score, dtype=float)
    half = np.random.default_rng(seed).random(len(y)) < 0.5
    share = choose_share(targeting_curve(y[half], t[half], score[half]), cost_per_send)
    yb, tb, sb = y[~half], t[~half], score[~half]
    m = round(share * len(yb))
    if m == 0:
        return share, 0.0, 0.0
    top = np.argsort(-sb, kind="stable")[:m]
    y1, y0 = yb[top][tb[top] == 1], yb[top][tb[top] == 0]
    p1, p0 = y1.mean(), y0.mean()
    se_rate = np.sqrt(p1 * (1 - p1) / len(y1) + p0 * (1 - p0) / len(y0))
    scale = len(y) / len(yb)
    return share, float((p1 - p0) * m * scale), float(se_rate * m * scale)


def worth_targeting(incremental: float, se: float, n_sent: int, cost_per_send=COST_PER_SEND):
    """Held-out gain net of sending cost is positive with ~97.5% confidence."""
    return n_sent > 0 and incremental - 1.96 * se - cost_per_send * n_sent > 0
