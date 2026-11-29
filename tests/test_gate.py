import numpy as np
import pandas as pd
import pytest

from email_uplift import gate, synth


def test_ate_hand_case():
    r = gate.ate([1, 0, 1, 1], [1, 1, 0, 0])
    assert r["ate"] == pytest.approx(-0.5)
    assert r["se"] == pytest.approx(np.sqrt(0.25 / 2))
    assert r["z"] == pytest.approx(-0.5 / np.sqrt(0.125))


def test_mde_formula():
    expected = (1.959964 + 0.841621) * np.sqrt(0.04 * 0.96 * (2 / 20_000))
    assert gate.mde(0.04, 20_000, 20_000) == pytest.approx(expected, rel=1e-5)


def test_an_effect_equal_to_the_mde_is_detected_about_80_percent_of_the_time():
    rng = np.random.default_rng(0)
    n, p0 = 10_000, 0.04
    effect = gate.mde(p0, n, n)
    t = np.r_[np.ones(n), np.zeros(n)].astype(int)
    hits = 0
    for _ in range(2000):
        y = np.r_[rng.random(n) < p0 + effect, rng.random(n) < p0].astype(int)
        hits += gate.ate(y, t)["z"] >= gate.Z_SIGNIFICANT
    assert 0.76 < hits / 2000 < 0.84


def _row(z, ate=0.01, inconsistent=False):
    return pd.Series(
        {
            "campaign": "c",
            "outcome": "visit",
            "z": z,
            "ate": ate,
            "mde": 0.004,
            "inconsistent": inconsistent,
        }
    )


@pytest.mark.parametrize(
    "z,has_signal,expected",
    [
        (0.3, True, "target"),  # a concentrated effect can hide in a weak average
        (6.0, True, "target"),
        (6.0, False, "send_all"),
        (2.5, False, "send_all"),
        (-2.5, False, "send_none"),
        (1.0, False, "inconclusive"),
        (-1.0, False, "inconclusive"),
    ],
)
def test_decision_rules(z, has_signal, expected):
    assert gate.decide(_row(z), has_signal) == expected


def test_null_experiment_never_looks_strong():
    df = synth.make_experiment("null", seed=7)
    for outcome in synth.OUTCOMES:
        table = gate.assess(df, outcome)
        assert not table["strong"].any()


def test_opposite_significant_effects_across_campaigns_are_inconsistent():
    df = synth.make_experiment("mixed_sign", seed=7)
    table = gate.assess(df, "visit")
    assert (table["z"] >= gate.Z_SIGNIFICANT).any() and (table["z"] <= -gate.Z_SIGNIFICANT).any()
    assert table["inconsistent"].all()
    assert not gate.assess(synth.make_experiment("heterogeneous", seed=7), "visit")[
        "inconsistent"
    ].any()


def test_explanations_name_the_action():
    assert "longer window" in gate.explain(_row(0.5), "inconclusive")
    assert "send to none" in gate.explain(_row(-3, ate=-0.01), "send_none")
    assert "do not pool" in gate.explain(_row(5, inconsistent=True), "target")
    assert "check the features" in gate.explain(_row(5), "send_all")
    assert "check the features" not in gate.explain(_row(2.5), "send_all")
