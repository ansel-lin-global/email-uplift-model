import numpy as np
import pytest

from email_uplift import policy

# sorted by score: (y=1,t=1) (y=0,t=0) (y=0,t=1) (y=0,t=0)
Y = np.array([1, 0, 0, 0])
T = np.array([1, 0, 1, 0])
S = np.array([4.0, 3.0, 2.0, 1.0])


def test_targeting_curve_hand_case():
    curve = policy.targeting_curve(Y, T, S, shares=[0.0, 0.25, 0.5, 1.0]).set_index("share")
    assert curve.loc[0.0, "incremental"] == 0.0
    assert np.isnan(curve.loc[0.25, "uplift"])  # top 1 holds no control customer
    assert curve.loc[0.5, "uplift"] == pytest.approx(1.0)  # 1/1 - 0/1
    assert curve.loc[0.5, "incremental"] == pytest.approx(2.0)
    assert curve.loc[1.0, "uplift"] == pytest.approx(0.5)


def test_choose_share_respects_cost():
    curve = policy.targeting_curve(Y, T, S, shares=[0.0, 0.5, 1.0])
    assert policy.choose_share(curve, cost_per_send=0.0) == 0.5
    assert policy.choose_share(curve, cost_per_send=10.0) == 0.0  # sending never pays


def test_true_incremental_oracle():
    tau = np.array([0.3, 0.1, 0.0, -0.1])
    assert policy.true_incremental(tau, tau, 0.5) == pytest.approx(0.4)
    assert policy.true_incremental(tau, -tau, 0.5) == pytest.approx(-0.1)


def test_worth_targeting_needs_a_clear_net_gain():
    assert policy.worth_targeting(50, 10, 1000, cost_per_send=0.001)
    assert not policy.worth_targeting(50, 30, 1000, cost_per_send=0.001)  # lower bound < 0
    assert not policy.worth_targeting(50, 10, 40_000, cost_per_send=0.001)  # cost eats it
    assert not policy.worth_targeting(0, 0, 0)


def test_chosen_send_list_beats_a_random_list_of_the_same_size(heterogeneous):
    df = heterogeneous[heterogeneous["campaign"] == "spring_sale"]
    tau = df["true_tau_visit"].to_numpy()
    # an imperfect but informative score: the true effect plus heavy noise
    score = tau + np.random.default_rng(0).normal(0, 2 * tau.std(), len(tau))
    # at the default cost (0.001) nearly every customer's effect pays for the
    # email, so sending to all is right and ranking cannot beat random; a cost
    # between the segment's effect (~4 pp) and everyone else's (~0) makes it matter
    share, est, se = policy.choose_and_estimate(
        df["visit"], df["treatment"], score, cost_per_send=0.005
    )
    assert 0 < share < 1
    assert policy.true_incremental(tau, score, share) > 1.2 * share * tau.sum()
