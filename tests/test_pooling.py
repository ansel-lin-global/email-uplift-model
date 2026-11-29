import numpy as np

from email_uplift import learners, pooling, synth


def test_pooled_and_separate_use_the_same_folds_and_separate_stays_in_campaign(monkeypatch):
    df = synth.make_experiment("heterogeneous", seed=3)
    df = df.groupby("campaign", observed=True).head(1500).reset_index(drop=True)
    calls = []

    def spy(X, t, y, X_new, *, propensity, params, seed):
        calls.append((set(X.index), set(X_new.index), "campaign" in X.columns))
        return np.zeros(len(X_new))

    monkeypatch.setitem(learners.LEARNERS, "spy", spy)
    pooled, separate = pooling.pooled_and_separate_scores(df, "spy", synth.FEATURES, "visit")
    assert not np.isnan(pooled).any() and not np.isnan(separate).any()
    pooled_calls = [c for c in calls if c[2]]
    separate_calls = [c for c in calls if not c[2]]
    assert len(pooled_calls) == 5 and len(separate_calls) == 15
    camp = df["campaign"]
    for train, test, _ in separate_calls:
        assert camp[list(train)].nunique() == 1 and camp[list(test)].nunique() == 1
        # the separate model's held-out customers sit in one pooled fold's test set
        assert any(test <= p_test and not (train & p_test) for _, p_test, _ in pooled_calls)


def test_compare_per_campaign_reports_every_campaign():
    df = synth.make_experiment("heterogeneous", seed=3)
    rng = np.random.default_rng(0)
    a, b = rng.random(len(df)), rng.random(len(df))
    table = pooling.compare_per_campaign(df, a, b, "visit", n_boot=50)
    assert list(table["campaign"]) == [c.name for c in synth.DEFAULT_CAMPAIGNS]
    assert (table["diff_lo"] <= table["diff"]).all() and (table["diff"] <= table["diff_hi"]).all()
