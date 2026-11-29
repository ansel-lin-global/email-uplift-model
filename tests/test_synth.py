import numpy as np
import pandas as pd
import pytest

from email_uplift import data, synth


@pytest.fixture(scope="module")
def experiments() -> dict[str, pd.DataFrame]:
    return {s: synth.make_experiment(s, seed=7) for s in synth.SCENARIOS}


def test_same_seed_gives_identical_data():
    a = synth.make_experiment("heterogeneous", seed=3)
    b = synth.make_experiment("heterogeneous", seed=3)
    pd.testing.assert_frame_equal(a, b)
    c = synth.make_experiment("heterogeneous", seed=4)
    assert not a[synth.OUTCOMES].equals(c[synth.OUTCOMES])


def test_schema(experiments):
    df = experiments["heterogeneous"]
    expected = (
        ["customer_id", "campaign", "treatment"]
        + synth.NUMERIC_FEATURES
        + synth.CATEGORICAL_FEATURES
        + synth.OUTCOMES
        + [synth.true_tau_col(o) for o in synth.OUTCOMES]
    )
    assert list(df.columns) == expected
    assert df["customer_id"].is_unique
    assert len(df) == sum(c.n for c in synth.DEFAULT_CAMPAIGNS)
    for o in synth.OUTCOMES:
        assert set(df[o].unique()) <= {0, 1}


def test_treatment_is_randomized_half_and_half(experiments):
    for df in experiments.values():
        share = df.groupby("campaign")["treatment"].mean()
        assert (share.sub(0.5).abs() < 0.02).all()


@pytest.mark.parametrize("outcome", synth.OUTCOMES)
def test_control_rates_match_campaign_base_rates(experiments, outcome):
    df = experiments["heterogeneous"]
    control = df[df["treatment"] == 0]
    for c in synth.DEFAULT_CAMPAIGNS:
        rate = getattr(c, f"{outcome}_rate")
        observed = control.loc[control["campaign"] == c.name, outcome].mean()
        se = np.sqrt(rate * (1 - rate) / (c.n / 2))
        assert abs(observed - rate) < 4 * se


def test_outcomes_are_sparse(experiments):
    df = experiments["heterogeneous"]
    assert df["purchase"].mean() < 0.01
    assert df["visit"].mean() < 0.1


def test_null_scenario_has_no_effect_for_anyone(experiments):
    df = experiments["null"]
    for o in synth.OUTCOMES:
        assert (df[synth.true_tau_col(o)] == 0).all()


@pytest.mark.parametrize("outcome", synth.OUTCOMES)
def test_heterogeneous_effect_is_concentrated_in_a_segment(experiments, outcome):
    tau = experiments["heterogeneous"][synth.true_tau_col(outcome)]
    assert tau.mean() > 0
    top = tau[tau >= tau.quantile(0.8)].mean()
    bottom_half = tau[tau <= tau.quantile(0.5)].mean()
    assert top > 5 * max(bottom_half, 1e-6)
    # some customers are hurt by the email ("sleeping dogs"), but only a little
    assert tau.min() < 0
    assert tau.min() > -top


def test_mixed_sign_effect_flips_across_campaigns(experiments):
    df = experiments["mixed_sign"]
    for o in synth.OUTCOMES:
        per_campaign = df.groupby("campaign", observed=True)[synth.true_tau_col(o)]
        # one sign per campaign (magnitude varies only where a negative effect
        # is clipped because P(outcome | email) cannot go below 0)
        assert ((per_campaign.min() >= 0) | (per_campaign.max() <= 0)).all()
        signs = np.sign(per_campaign.mean())
        assert signs.min() < 0 < signs.max()


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="scenario"):
        synth.make_experiment("nope")


def test_data_round_trip(tmp_path):
    paths = data.write_scenarios(tmp_path, seed=7)
    assert sorted(p.name for p in paths) == sorted(f"{s}.parquet" for s in synth.SCENARIOS)
    loaded = data.load("null", data_dir=tmp_path)
    pd.testing.assert_frame_equal(loaded, synth.make_experiment("null", seed=7))


def test_missing_data_file_points_to_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="just data"):
        data.load("null", data_dir=tmp_path)


def test_effect_scale_multiplies_the_effect():
    base = synth.make_experiment("heterogeneous", seed=2)
    double = synth.make_experiment("heterogeneous", seed=2, effect_scale=2.0)
    zero = synth.make_experiment("heterogeneous", seed=2, effect_scale=0.0)
    pd.testing.assert_frame_equal(base[synth.FEATURES], double[synth.FEATURES])
    tau = synth.true_tau_col("visit")
    assert double[tau].mean() == pytest.approx(2 * base[tau].mean(), rel=0.02)  # clipping
    assert (zero[tau] == 0).all()
