"""Pooled vs per-campaign training, compared on the same folds.

Pooling gives every model more data, but campaigns differ in base rates and can
differ in how customers respond, so a pooled model may blur a campaign it does
not resemble. Both variants are scored out of fold on identical folds and
compared inside each campaign: base rates differ, so one Qini computed across
campaigns would reward ranking campaigns rather than customers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from email_uplift import evaluation
from email_uplift.learners import DEFAULT_PARAMS, fit_predict


def pooled_and_separate_scores(
    df: pd.DataFrame,
    name: str,
    features: list[str],
    outcome: str,
    params: dict = DEFAULT_PARAMS,
    n_folds: int = evaluation.N_FOLDS,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold scores from one pooled model (campaign as a feature) and from
    one model per campaign, using the same fold for every customer."""
    df = df.reset_index(drop=True)
    strata = df["campaign"].astype(str) + df["treatment"].astype(str) + df[outcome].astype(str)
    pooled, separate = np.full(len(df), np.nan), np.full(len(df), np.nan)
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in folds.split(df, strata):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        pooled[test_idx] = fit_predict(
            name, train, test, features + ["campaign"], outcome, params, seed
        )
        for camp in df["campaign"].unique():
            tr, te = train[train["campaign"] == camp], test[test["campaign"] == camp]
            separate[te.index] = fit_predict(name, tr, te, features, outcome, params, seed)
    return pooled, separate


def compare_per_campaign(df, pooled, separate, outcome, n_boot=evaluation.N_BOOT, seed=0):
    """Paired comparison inside each campaign; reference is the per-campaign model."""
    df = df.reset_index(drop=True)
    rows = []
    for camp, part in df.groupby("campaign", observed=True):
        idx = part.index.to_numpy()
        tab = evaluation.compare(
            part[outcome],
            part["treatment"],
            {"separate": separate[idx], "pooled": pooled[idx]},
            reference="separate",
            n_boot=n_boot,
            seed=seed,
        )
        row = tab.set_index("learner").loc["pooled"]
        rows.append(
            {
                "campaign": camp,
                "n": len(part),
                "qini_separate": tab.set_index("learner").loc["separate", "qini"],
                "qini_pooled": row["qini"],
                "diff": row["diff_vs_ref"],
                "diff_lo": row["diff_lo"],
                "diff_hi": row["diff_hi"],
            }
        )
    return pd.DataFrame(rows)
