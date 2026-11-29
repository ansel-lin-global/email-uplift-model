import numpy as np
import pandas as pd
import pytest

from email_uplift import evaluation, learners, synth


def test_every_customer_is_scored_once_by_a_model_that_never_saw_them(monkeypatch, heterogeneous):
    df = heterogeneous.iloc[:5000].reset_index(drop=True)
    seen = []

    def spy(X, t, y, X_new, *, propensity, params, seed):
        assert not set(X.index) & set(X_new.index)
        seen.append(X_new.index.to_numpy())
        return X_new.index.to_numpy(dtype=float)  # score = row id

    monkeypatch.setitem(learners.LEARNERS, "spy", spy)
    scores = evaluation.oof_scores(df, "spy", synth.FEATURES, "purchase")
    np.testing.assert_array_equal(np.sort(np.concatenate(seen)), np.arange(len(df)))
    np.testing.assert_array_equal(scores, np.arange(len(df)))


def test_folds_keep_positives_in_both_arms(monkeypatch, heterogeneous):
    df = heterogeneous.iloc[:5000].reset_index(drop=True)
    counts = []

    def spy(X, t, y, X_new, *, propensity, params, seed):
        t, y = np.asarray(t), np.asarray(y)
        counts.append((y[t == 1].sum(), y[t == 0].sum()))
        return np.zeros(len(X_new))

    monkeypatch.setitem(learners.LEARNERS, "spy", spy)
    evaluation.oof_scores(df, "spy", synth.FEATURES, "purchase")
    per_fold = np.array(counts)
    assert (per_fold > 0).all()
    assert per_fold.max(axis=0).min() - per_fold.min(axis=0).max() <= 2  # balanced


def _toy(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, n)
    x = rng.random(n)
    y = (rng.random(n) < 0.05 + 0.1 * t * (x > 0.7)).astype(int)
    return y, t, x


def test_identical_scores_have_exactly_zero_paired_difference():
    y, t, x = _toy()
    tab = evaluation.compare(y, t, {"a": x, "b": x.copy()}, reference="a", n_boot=100)
    row = tab.set_index("learner").loc["b"]
    assert row["diff_vs_ref"] == row["diff_lo"] == row["diff_hi"] == 0.0


def test_intervals_contain_the_estimate_and_widen_with_more_learners():
    y, t, x = _toy()
    rng = np.random.default_rng(1)
    two = {"good": x, "noise": rng.random(len(x))}
    many = {**two, **{f"n{i}": rng.random(len(x)) for i in range(8)}}
    a = evaluation.compare(y, t, two, reference="noise", n_boot=300).set_index("learner")
    b = evaluation.compare(y, t, many, reference="noise", n_boot=300).set_index("learner")
    assert (a["qini_lo"] <= a["qini"]).all() and (a["qini"] <= a["qini_hi"]).all()
    assert b.attrs["ci_level"] > a.attrs["ci_level"]
    width = lambda tab: tab.loc["good", "qini_hi"] - tab.loc["good", "qini_lo"]  # noqa: E731
    assert width(b) > width(a)


def test_winner_rules():
    def table(rows, ref="a"):
        tab = pd.DataFrame(rows, columns=["learner", "qini", "p_signal", "diff_lo"])
        tab.attrs.update(reference=ref, signal_level=0.01)
        return tab

    assert evaluation.winner(table([("a", 1, 0.5, 0), ("b", 2, 0.02, 0.5)])) is None
    # b has signal but is not reliably better than the reference: keep the reference
    assert evaluation.winner(table([("a", 1, 0.001, 0), ("b", 2, 0.0001, -0.1)])) == "a"
    assert evaluation.winner(table([("a", 1, 0.001, 0), ("b", 2, 0.0001, 0.1)])) == "b"
    # reference has no signal, b does
    assert evaluation.winner(table([("a", 1, 0.3, 0), ("b", 2, 0.0001, -0.1)])) == "b"


def test_permutation_signal_test_is_calibrated_on_sparse_outcomes():
    """Percentile bootstrap intervals under-cover when positives are rare; the
    treatment-permutation test must not. Random scores, one learner, nominal 2.5%."""
    hits = 0
    for seed in range(60):
        df = synth.make_experiment("null", seed=seed)
        df = df[df["campaign"] == "new_launch"]
        score = np.random.default_rng(seed).random(len(df))
        tab = evaluation.compare(
            df["purchase"], df["treatment"], {"a": score}, reference="a", n_boot=50, seed=seed
        )
        hits += tab["p_signal"].iloc[0] < 0.025
    assert hits <= 4  # 2.5% of 60 is 1.5


def test_family_size_tightens_the_signal_level():
    y, t, x = _toy()
    a = evaluation.compare(y, t, {"x": x}, reference="x", n_boot=50)
    b = evaluation.compare(y, t, {"x": x}, reference="x", n_boot=50, family_size=6)
    assert b.attrs["signal_level"] == pytest.approx(a.attrs["signal_level"] / 6)


def test_adjusted_intervals_keep_false_winners_rare_on_null_data():
    """Scores carrying no information should rarely produce a winner.

    One null dataset can still yield a winner: that is the 1-in-20 the 95%
    family-wise level allows (ADR 003 measured 1 in 30 with fitted learners).
    So the property is checked over many datasets, with three independent
    random scores standing in for learners.
    """
    false_adjusted = false_unadjusted = 0
    for seed in range(40):
        df = synth.make_experiment("null", seed=seed)
        df = df[df["campaign"] == "winback"]
        rng = np.random.default_rng(seed)
        scores = {k: rng.random(len(df)) for k in "abc"}
        args = (df["visit"], df["treatment"], scores)
        adj = evaluation.compare(*args, reference="a", n_boot=200, seed=seed)
        unadj = evaluation.compare(*args, reference="a", n_boot=200, seed=seed, alpha=0.15)
        false_adjusted += evaluation.winner(adj) is not None
        false_unadjusted += evaluation.winner(unadj) is not None
    assert false_adjusted <= 4  # 5% of 40 is 2
    assert false_unadjusted > false_adjusted


def test_real_heterogeneity_is_found():
    df = synth.make_experiment("heterogeneous", seed=50)
    df = df[df["campaign"] == "spring_sale"].reset_index(drop=True)
    names = ["S", "T", "X"]
    scores = {n: evaluation.oof_scores(df, n, synth.FEATURES, "visit", seed=50) for n in names}
    tab = evaluation.compare(df["visit"], df["treatment"], scores, reference="T", n_boot=300)
    assert evaluation.winner(tab) is not None
