import pandas as pd
import pytest

from email_uplift import synth


@pytest.fixture(scope="session")
def heterogeneous() -> pd.DataFrame:
    return synth.make_experiment("heterogeneous", seed=11)


@pytest.fixture(scope="session")
def null() -> pd.DataFrame:
    return synth.make_experiment("null", seed=11)
