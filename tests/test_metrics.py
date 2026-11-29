import numpy as np
import pytest

from email_uplift import metrics

# Hand-worked example. Sorted by score: (y=1,t=1) (y=0,t=1) (y=1,t=0) (y=0,t=0)
Y = np.array([1, 0, 1, 0])
T = np.array([1, 1, 0, 0])
S = np.array([4.0, 3.0, 2.0, 1.0])


def test_qini_curve_hand_case():
    frac, q = metrics.qini_curve(Y, T, S)
    np.testing.assert_allclose(frac, [0, 0.25, 0.5, 0.75, 1.0])
    # Y_t(k) - Y_c(k) * N_t(k) / N_c(k); a prefix with no control units contributes Y_t(k)
    np.testing.assert_allclose(q, [0, 1, 1, -1, 0])


def test_qini_coefficient_hand_case():
    # random line is flat (Q(1) = 0); trapezoid area = 0.125 + 0.25 + 0 - 0.125
    assert metrics.qini_coefficient(Y, T, S) == pytest.approx(0.25)
    assert metrics.qini_coefficient(Y, T, S, normalize=True) == pytest.approx(0.25 / 4)


def test_auuc_hand_case():
    # uplift curve is only defined from k=3 on: -0.5 at 0.75, 0 at 1.0
    frac, u = metrics.uplift_curve(Y, T, S)
    assert np.isnan(u[:2]).all()
    np.testing.assert_allclose(u[2:], [-0.5, 0.0])
    assert metrics.auuc(Y, T, S) == pytest.approx(0.25 * (-0.5 + 0) / 2)


def test_ties_are_evaluated_as_one_block():
    # a constant score cannot rank anyone, so it must score exactly like random
    frac, q = metrics.qini_curve(Y, T, np.zeros(4))
    np.testing.assert_allclose(frac, [0, 1])
    assert metrics.qini_coefficient(Y, T, np.zeros(4)) == 0.0


def test_result_does_not_depend_on_row_order_when_scores_tie():
    rng = np.random.default_rng(0)
    y, t = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    s = rng.integers(0, 5, 500).astype(float)  # heavy ties
    base = metrics.qini_coefficient(y, t, s)
    for _ in range(5):
        p = rng.permutation(500)
        assert metrics.qini_coefficient(y[p], t[p], s[p]) == pytest.approx(base)
        assert metrics.auuc(y[p], t[p], s[p]) == pytest.approx(metrics.auuc(y, t, s))


def test_oracle_ranking_beats_random(heterogeneous):
    df = heterogeneous
    y, t, tau = df["visit"].to_numpy(), df["treatment"].to_numpy(), df["true_tau_visit"].to_numpy()
    oracle = metrics.qini_coefficient(y, t, tau, normalize=True)
    rng = np.random.default_rng(1)
    random = np.array(
        [metrics.qini_coefficient(y, t, rng.random(len(y)), normalize=True) for _ in range(30)]
    )
    assert oracle > random.max()
    # random scores are centred on zero
    assert abs(random.mean()) < 3 * random.std() / np.sqrt(len(random))


def test_decile_table(heterogeneous):
    df = heterogeneous
    tab = metrics.decile_table(df["visit"], df["treatment"], df["true_tau_visit"])
    assert list(tab["bin"]) == list(range(1, 11))
    assert tab["n"].sum() == len(df)
    assert (tab["n_treated"] + tab["n_control"] == tab["n"]).all()
    assert tab["mean_score"].is_monotonic_decreasing
    assert tab["uplift"].iloc[0] > tab["uplift"].iloc[-5:].max()


def test_oracle_metrics():
    tau = np.array([0.3, 0.1, 0.0, -0.1])
    assert metrics.pehe(tau, tau) == 0.0
    assert metrics.pehe(tau, tau + 0.2) == pytest.approx(0.2)
    assert metrics.captured_share(tau, tau, k=0.5) == pytest.approx(1.0)
    assert metrics.captured_share(tau, -tau, k=0.5) == pytest.approx(-0.1 / 0.4)


def test_captured_share_is_undefined_when_nobody_is_affected():
    assert np.isnan(metrics.captured_share(np.zeros(10), np.arange(10), k=0.5))
