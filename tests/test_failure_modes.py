"""Each test pins down a way a naive approach goes wrong."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from email_uplift import learners, metrics, synth
from tests import failure_modes


def test_raw_qini_grows_with_sample_size_for_the_same_model(heterogeneous):
    df = heterogeneous
    twice = pd.concat([df, df], ignore_index=True)
    args = ("visit", "treatment", "true_tau_visit")

    def q(d, **kw):
        return metrics.qini_coefficient(*(d[c].to_numpy() for c in args), **kw)

    # same customers, same model: raw Qini doubles, the normalized one does not move
    assert q(twice) == pytest.approx(2 * q(df), rel=1e-9)
    assert q(twice, normalize=True) == pytest.approx(q(df, normalize=True), rel=1e-9)
    assert np.isfinite(q(df))


FLEXIBLE = {
    **learners.DEFAULT_PARAMS,
    "n_estimators": 400,
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_child_samples": 5,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 0.0,
}


@pytest.fixture(scope="module")
def one_campaign(heterogeneous):
    return heterogeneous[heterogeneous["campaign"] == "spring_sale"].reset_index(drop=True)


def test_in_sample_nuisances_erase_the_dr_correction_term(one_campaign):
    """Without cross-fitting, flexible arm models memorize y, so the residual
    term of the DR pseudo-outcome (y - mu) vanishes and DR silently turns into
    a difference of two overfit models."""
    X, t, y = one_campaign[synth.FEATURES], one_campaign["treatment"], one_campaign["visit"]
    t, y = t.to_numpy(), y.to_numpy()

    def mean_abs_residual(mu0, mu1):
        return np.mean(np.abs(np.where(t == 1, y - mu1, y - mu0)))

    in_sample = mean_abs_residual(*failure_modes.in_sample_arm_models(X, t, y, FLEXIBLE, 0))
    out_of_fold = mean_abs_residual(*learners.crossfit_arms(X, t, y, FLEXIBLE, 0))
    assert in_sample < 0.5 * out_of_fold  # measured: ~0.19x on this data (ADR 002)


def test_flexible_t_learner_overstates_how_different_customers_are(one_campaign):
    """A T-learner ranks better than random but its effect estimates are so
    noisy that predicting the average effect for everyone has lower PEHE."""
    train = one_campaign
    test = synth.make_experiment("heterogeneous", seed=1011)
    test = test[test["campaign"] == "spring_sale"]
    tau = test["true_tau_visit"].to_numpy()
    pred = learners.fit_predict("T", train, test, synth.FEATURES, "visit")
    ate = (
        train.loc[train.treatment == 1, "visit"].mean()
        - train.loc[train.treatment == 0, "visit"].mean()
    )
    assert metrics.pehe(tau, pred) > metrics.pehe(tau, np.full(len(tau), ate))
    assert metrics.captured_share(tau, pred, 0.1) > 0.3


def test_single_split_crowns_a_different_winner_each_time_when_there_is_nothing_to_find(null):
    """On data where the email does nothing, re-splitting the same customers
    changes which learner 'wins'; the paired, adjusted comparison finds none."""
    from email_uplift import evaluation

    df = null[null["campaign"] == "spring_sale"].reset_index(drop=True)
    names = ["S", "T", "X"]
    winners = {
        failure_modes.pick_winner_on_one_split(df, names, synth.FEATURES, "visit", seed=s)
        for s in range(6)
    }
    assert len(winners) >= 2
    scores = {n: evaluation.oof_scores(df, n, synth.FEATURES, "visit") for n in names}
    table = evaluation.compare(df["visit"], df["treatment"], scores, reference="T", n_boot=300)
    assert evaluation.winner(table) is None


@pytest.mark.skipif(importlib.util.find_spec("econml") is None, reason="needs the forest extra")
def test_a_hard_stop_on_the_average_effect_would_discard_a_concentrated_effect():
    """An existence check reproducing one ADR 004 backtest run: the ATE is far
    from significant, yet the adjusted evaluation finds real heterogeneity."""
    from email_uplift import evaluation, gate

    camp = (synth.Campaign("backtest", 40_000, visit_rate=0.04, purchase_rate=0.005),)
    df = synth.make_experiment("heterogeneous", seed=0, campaigns=camp, effect_scale=0.5)
    assert abs(gate.ate(df["visit"], df["treatment"])["z"]) < gate.Z_SIGNIFICANT
    scores = {k: evaluation.oof_scores(df, k, synth.FEATURES, "visit") for k in ["S", "CF"]}
    table = evaluation.compare(df["visit"], df["treatment"], scores, reference="S", n_boot=200)
    found = evaluation.winner(table)
    assert found is not None
    assert metrics.captured_share(df["true_tau_visit"], scores[found], 0.1) > 0.3


def test_one_qini_across_campaigns_rewards_ranking_campaigns_not_customers():
    """Score = the campaign's average effect. Inside each campaign it is a
    constant and ranks nobody, yet one Qini over all campaigns looks good."""
    df = synth.make_experiment("mixed_sign", seed=5)
    score = df.groupby("campaign", observed=True)["true_tau_visit"].transform("mean").to_numpy()
    y, t = df["visit"].to_numpy(), df["treatment"].to_numpy()
    assert metrics.qini_coefficient(y, t, score, normalize=True) > 0.001
    for _, part in df.assign(score=score).groupby("campaign", observed=True):
        assert metrics.qini_coefficient(part["visit"], part["treatment"], part["score"]) == 0.0


def test_reporting_the_gain_where_the_share_was_chosen_overstates_it(null):
    """On data with no effect, the best share picked from a noisy curve shows a
    positive gain on the same customers; the held-out estimate does not."""
    from email_uplift import policy

    df = null[null["campaign"] == "spring_sale"]
    y, t = df["visit"].to_numpy(), df["treatment"].to_numpy()
    in_sample, held_out = [], []
    for seed in range(20):
        score = np.random.default_rng(seed).random(len(y))
        curve = policy.targeting_curve(y, t, score)
        share = policy.choose_share(curve, cost_per_send=0.0)
        in_sample.append(curve.set_index("share").loc[share, "incremental"])
        held_out.append(policy.choose_and_estimate(y, t, score, cost_per_send=0.0, seed=seed)[1])
    in_sample, held_out = np.array(in_sample), np.array(held_out)
    assert in_sample.mean() > 3 * in_sample.std() / np.sqrt(20)  # reliably positive: an artefact
    assert abs(held_out.mean()) < 2 * held_out.std() / np.sqrt(20)  # centred on the truth, 0
