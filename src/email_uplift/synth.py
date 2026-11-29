"""Synthetic randomized email experiments with a known per-customer effect.

Real uplift data never shows both potential outcomes for one customer, so a
model's CATE estimates cannot be checked against the truth. Here every row
carries ``true_tau_<outcome>`` = P(outcome | email) - P(outcome | no email), so
models and evaluation procedures can be scored against what actually happened.

Scenarios
---------
``heterogeneous``
    A "persuadable" segment (email-engaged customers who have not visited
    lately) responds strongly; heavy recent buyers are slightly put off.
``null``
    The email does nothing for anyone.
``mixed_sign``
    A small, uniform effect whose sign flips between campaigns.

All rates and effect sizes are assumptions chosen to resemble a sparse
e-commerce email programme, not measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SCENARIOS = ("heterogeneous", "null", "mixed_sign")
OUTCOMES = ["visit", "purchase"]

NUMERIC_FEATURES = [
    "tenure_days",
    "sessions_14d",
    "pageviews_14d",
    "days_since_last_visit",
    "orders_total",
    "revenue_total",
    "days_since_order",
    "email_opens_90d",
    "email_clicks_90d",
    "days_since_last_email_open",
]
CATEGORICAL_FEATURES = ["device"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class Campaign:
    name: str
    n: int
    visit_rate: float  # control-arm base rate
    purchase_rate: float


DEFAULT_CAMPAIGNS: tuple[Campaign, ...] = (
    Campaign("spring_sale", 40_000, visit_rate=0.04, purchase_rate=0.005),
    Campaign("new_launch", 25_000, visit_rate=0.03, purchase_rate=0.004),
    Campaign("winback", 15_000, visit_rate=0.06, purchase_rate=0.008),
)

# Effect in the persuadable segment, as a multiple of the campaign base rate.
PERSUADABLE_LIFT = {"visit": 1.0, "purchase": 3.0}
# Effect on heavy recent buyers ("sleeping dogs"), same units.
SLEEPING_DOG_LIFT = {"visit": -0.3, "purchase": -0.5}
# mixed_sign: uniform effect per campaign, same units; sign cycles + - +.
MIXED_SIGN_LIFT = 0.3


def true_tau_col(outcome: str) -> str:
    return f"true_tau_{outcome}"


def _features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    tenure = rng.uniform(30, 2000, n)
    sessions = rng.poisson(rng.gamma(0.6, 2.0, n))
    pageviews = sessions * (1 + rng.poisson(3.0, n))
    last_visit = np.where(
        sessions > 0,
        rng.uniform(0, 14, n),
        np.minimum(14 + rng.exponential(60, n), 365),
    )
    orders = rng.poisson(rng.gamma(0.5, 1.5, n))
    revenue = orders * rng.lognormal(5.0, 0.6, n)
    last_order = np.where(orders > 0, rng.uniform(0, np.minimum(tenure, 730)), np.nan)
    opens = rng.poisson(rng.gamma(0.8, 3.0, n))
    clicks = rng.binomial(opens, rng.beta(1.0, 8.0, n))
    last_open = np.where(opens > 0, rng.uniform(0, 90, n), np.nan)
    device = rng.choice(["desktop", "mobile", "tablet"], size=n, p=[0.45, 0.5, 0.05])
    return pd.DataFrame(
        {
            "tenure_days": tenure.round(),
            "sessions_14d": sessions,
            "pageviews_14d": pageviews,
            "days_since_last_visit": last_visit.round(),
            "orders_total": orders,
            "revenue_total": revenue.round(2),
            "days_since_order": np.round(last_order),
            "email_opens_90d": opens,
            "email_clicks_90d": clicks,
            "days_since_last_email_open": np.round(last_open),
            "device": pd.Categorical(device, categories=["desktop", "mobile", "tablet"]),
        }
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _calibrated(linear: np.ndarray, rate: float) -> np.ndarray:
    """Shift ``linear`` so that mean(sigmoid(linear + b)) == rate (bisection on b)."""
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sigmoid(linear + mid).mean() < rate:
            lo = mid
        else:
            hi = mid
    return _sigmoid(linear + (lo + hi) / 2)


def _baseline(x: pd.DataFrame, outcome: str, rate: float) -> np.ndarray:
    recency = np.minimum(x["days_since_last_visit"], 120) / 30
    engagement = np.log1p(x["sessions_14d"]) + 0.3 * np.log1p(x["email_opens_90d"])
    if outcome == "visit":
        linear = 0.9 * engagement - 0.4 * recency
    else:
        linear = 0.6 * engagement + 0.5 * np.log1p(x["orders_total"]) - 0.3 * recency
    return _calibrated(linear.to_numpy(dtype=float), rate)


def _persuadable_weight(x: pd.DataFrame) -> np.ndarray:
    """Soft membership of the email-engaged-but-lapsed segment (~top 15%)."""
    score = (
        np.log1p(x["email_clicks_90d"])
        + 0.5 * np.log1p(x["email_opens_90d"])
        + np.minimum(x["days_since_last_visit"], 120) / 60
    ).to_numpy(dtype=float)
    return _sigmoid(4.0 * (score - np.quantile(score, 0.85)))


def _sleeping_dog(x: pd.DataFrame) -> np.ndarray:
    return ((x["orders_total"] >= 3) & (x["days_since_order"] < 30)).to_numpy(dtype=float)


def _raw_effect(
    scenario: str, x: pd.DataFrame, outcome: str, rate: float, campaign_idx: int
) -> np.ndarray:
    n = len(x)
    if scenario == "null":
        return np.zeros(n)
    if scenario == "mixed_sign":
        sign = 1.0 if campaign_idx % 2 == 0 else -1.0
        return np.full(n, sign * MIXED_SIGN_LIFT * rate)
    return rate * (
        PERSUADABLE_LIFT[outcome] * _persuadable_weight(x)
        + SLEEPING_DOG_LIFT[outcome] * _sleeping_dog(x)
    )


def make_experiment(
    scenario: str,
    seed: int = 0,
    campaigns: tuple[Campaign, ...] = DEFAULT_CAMPAIGNS,
    treat_share: float = 0.5,
    effect_scale: float = 1.0,
) -> pd.DataFrame:
    """One row per customer per campaign, treatment assigned at random.

    ``effect_scale`` multiplies every effect (used by the gate backtest).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    rng = np.random.default_rng(seed)
    frames = []
    for idx, camp in enumerate(campaigns):
        x = _features(rng, camp.n)
        t = (rng.random(camp.n) < treat_share).astype(int)
        cols: dict[str, np.ndarray] = {}
        for outcome in OUTCOMES:
            rate = getattr(camp, f"{outcome}_rate")
            p0 = _baseline(x, outcome, rate)
            p1 = np.clip(p0 + effect_scale * _raw_effect(scenario, x, outcome, rate, idx), 0.0, 1.0)
            cols[outcome] = (rng.random(camp.n) < np.where(t == 1, p1, p0)).astype(int)
            cols[true_tau_col(outcome)] = p1 - p0
        frame = pd.concat(
            [
                pd.DataFrame({"campaign": camp.name, "treatment": t}),
                x,
                pd.DataFrame({o: cols[o] for o in OUTCOMES}),
                pd.DataFrame({true_tau_col(o): cols[true_tau_col(o)] for o in OUTCOMES}),
            ],
            axis=1,
        )
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "customer_id", [f"c{i:06d}" for i in range(len(df))])
    df["campaign"] = pd.Categorical(df["campaign"], categories=[c.name for c in campaigns])
    return df
