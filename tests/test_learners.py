import importlib.util

import numpy as np
import pandas as pd
import pytest

from email_uplift import learners, metrics, synth

HAS_FOREST = importlib.util.find_spec("econml") is not None
NAMES = learners.BOOSTED + (["CF"] if HAS_FOREST else [])


def _campaign(seed: int) -> pd.DataFrame:
    df = synth.make_experiment("heterogeneous", seed=seed)
    return df[df["campaign"] == "spring_sale"].reset_index(drop=True)


@pytest.fixture(scope="module")
def split():
    """Train on one full campaign; score fresh customers from the same population.

    The true effect is known for the fresh customers, so no outcomes are held
    out. A 50/50 split of one campaign is too small: ADR 002 shows learners
    falling below random on some draws at 20k training customers.
    """
    return _campaign(21), _campaign(1021)


@pytest.fixture(scope="module")
def predictions(split) -> dict[tuple[str, str], np.ndarray]:
    train, test = split
    return {
        (name, o): learners.fit_predict(name, train, test, synth.FEATURES, o, seed=21)
        for name in NAMES
        for o in synth.OUTCOMES
    }


def _truth(split, outcome):
    return split[1][synth.true_tau_col(outcome)].to_numpy()


def _constant_pehe(split, outcome):
    """PEHE of predicting the training-set average effect for everyone."""
    train, test = split
    ate = (
        train.loc[train["treatment"] == 1, outcome].mean()
        - train.loc[train["treatment"] == 0, outcome].mean()
    )
    return metrics.pehe(_truth(split, outcome), np.full(len(test), ate))


@pytest.mark.parametrize("outcome", synth.OUTCOMES)
@pytest.mark.parametrize("name", NAMES)
def test_every_learner_ranks_far_better_than_random(split, predictions, name, outcome):
    tau = _truth(split, outcome)
    pred = predictions[(name, outcome)]
    assert pred.shape == tau.shape and np.isfinite(pred).all()
    m = round(0.1 * len(tau))
    random_expected = 0.1 * tau.sum() / np.sort(tau)[::-1][:m].sum()
    assert metrics.captured_share(tau, pred, 0.1) > 2 * random_expected


@pytest.mark.parametrize("outcome", synth.OUTCOMES)
@pytest.mark.parametrize("name", ["S"] + (["CF"] if HAS_FOREST else []))
def test_shrinking_learners_beat_a_constant_effect_on_pehe(split, predictions, name, outcome):
    pehe = metrics.pehe(_truth(split, outcome), predictions[(name, outcome)])
    assert pehe < _constant_pehe(split, outcome)


@pytest.mark.parametrize("outcome", synth.OUTCOMES)
def test_s_learner_shrinks_the_effect_and_t_learner_inflates_it(split, predictions, outcome):
    true_sd = _truth(split, outcome).std()
    assert predictions[("S", outcome)].std() < true_sd < predictions[("T", outcome)].std()


def test_propensity_is_the_randomization_share(monkeypatch, split):
    seen = {}

    def spy(X, t, y, X_new, *, propensity, params, seed):
        seen["e"] = propensity
        return np.zeros(len(X_new))

    monkeypatch.setitem(learners.LEARNERS, "spy", spy)
    train, test = split
    learners.fit_predict("spy", train, test, synth.FEATURES, "visit")
    assert seen["e"] == pytest.approx(train["treatment"].mean())


def test_dr_pseudo_outcome_is_unbiased_for_the_effect():
    # with exact nuisances, E[phi | x] = mu1 - mu0 whatever the noise
    rng = np.random.default_rng(0)
    n, e = 200_000, 0.5
    mu0, mu1 = np.full(n, 0.1), np.full(n, 0.15)
    t = (rng.random(n) < e).astype(int)
    y = (rng.random(n) < np.where(t == 1, mu1, mu0)).astype(int)
    phi = learners.dr_pseudo_outcome(t, y, mu0, mu1, e)
    assert phi.mean() == pytest.approx(0.05, abs=0.005)


@pytest.mark.skipif(HAS_FOREST, reason="only meaningful without the forest extra")
def test_causal_forest_without_extra_says_how_to_install():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(ImportError, match="extra forest"):
        learners.causal_forest(df, [0, 1], [0, 1], df, propensity=0.5)
