"""Each test pins down a way a naive approach goes wrong."""

import numpy as np
import pandas as pd
import pytest

from email_uplift import metrics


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
