"""Out-of-fold scoring and paired bootstrap comparison of uplift learners.

``oof_scores``  every customer scored by a model that never saw them
``compare``     per-customer Qini per learner, with bootstrap CIs, and the paired
                difference vs a reference learner on the same resamples
``winner``      the learner the data supports, or None

Whether a ranking carries any signal is tested against "the email does
nothing": scores stay fixed, treatment labels are permuted, the permuted Qini
values give the null distribution, and a normal approximation turns the
observed Qini into a one-sided p value (``p_signal``). Keeping the scores fixed
keeps their link to each customer's baseline risk; permuting the scores instead
breaks it, understates the null variance and lets fitted learners through too
often. Percentile bootstrap intervals under-cover on sparse outcomes, so they
are reported but not used for this test (ADR 003).
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from email_uplift import metrics
from email_uplift.learners import DEFAULT_PARAMS, fit_predict

N_FOLDS = 5
N_BOOT = 500
N_PERM = 200
ALPHA = 0.05


def oof_scores(
    df: pd.DataFrame,
    name: str,
    features: list[str],
    outcome: str,
    params: dict = DEFAULT_PARAMS,
    n_folds: int = N_FOLDS,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold CATE scores, folds stratified on treatment x outcome."""
    strata = df["treatment"].astype(str) + "_" + df[outcome].astype(str)
    scores = np.full(len(df), np.nan)
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in folds.split(df, strata):
        scores[test_idx] = fit_predict(
            name, df.iloc[train_idx], df.iloc[test_idx], features, outcome, params, seed
        )
    return scores


def compare(
    y,
    t,
    scores: dict[str, np.ndarray],
    reference: str,
    n_boot: int = N_BOOT,
    alpha: float = ALPHA,
    seed: int = 0,
    family_size: int = 1,
    n_perm: int = N_PERM,
) -> pd.DataFrame:
    """Per-customer Qini with Bonferroni-adjusted percentile CIs, paired vs ``reference``.

    ``family_size`` is the number of comparisons like this one that share the
    error budget, e.g. every campaign x outcome decided in one run.
    """
    y, t = np.asarray(y), np.asarray(t)
    names = list(scores)
    rng = np.random.default_rng(seed)
    point = {k: metrics.qini_coefficient(y, t, s, normalize=True) for k, s in scores.items()}
    boot = {k: np.empty(n_boot) for k in names}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for k in names:
            boot[k][b] = metrics.qini_coefficient(y[idx], t[idx], scores[k][idx], normalize=True)

    level = alpha / (len(names) * family_size)  # Bonferroni over every interval in the family
    lo_q, hi_q = 100 * level / 2, 100 * (1 - level / 2)
    rows = []
    for k in names:
        diff = boot[k] - boot[reference]
        perm = np.array(
            [
                metrics.qini_coefficient(y, rng.permutation(t), scores[k], normalize=True)
                for _ in range(n_perm)
            ]
        )
        z = (point[k] - perm.mean()) / perm.std() if perm.std() > 0 else 0.0
        rows.append(
            {
                "learner": k,
                "qini": point[k],
                "p_signal": 1 - NormalDist().cdf(z),
                "qini_lo": np.percentile(boot[k], lo_q),
                "qini_hi": np.percentile(boot[k], hi_q),
                "diff_vs_ref": point[k] - point[reference],
                "diff_lo": np.percentile(diff, lo_q),
                "diff_hi": np.percentile(diff, hi_q),
                "p_better_than_ref": float((diff > 0).mean()) if k != reference else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    table.attrs.update(reference=reference, ci_level=1 - level, signal_level=level / 2)
    return table


def winner(table: pd.DataFrame) -> str | None:
    """Best learner whose ranking beats random at the adjusted one-sided level
    (``p_signal < signal_level``), or None if none does.

    A learner other than the reference only displaces it when its paired
    difference CI also excludes 0; otherwise the reference stays.
    """
    signal = table[table["p_signal"] < table.attrs["signal_level"]]
    if signal.empty:
        return None
    ref = table.attrs["reference"]
    better = signal[(signal["learner"] != ref) & (signal["diff_lo"] > 0)]
    if not better.empty:
        return str(better.sort_values("qini", ascending=False)["learner"].iloc[0])
    if ref in set(signal["learner"]):
        return ref
    return str(signal.sort_values("qini", ascending=False)["learner"].iloc[0])
