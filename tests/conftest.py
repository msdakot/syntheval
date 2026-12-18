import warnings

import pytest

from syntheval import make_splits, make_transactions

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def demo():
    df, meta = make_transactions(3000, seed=1)
    return df, meta


@pytest.fixture(scope="session")
def splits(demo):
    df, meta = demo
    return make_splits(df, meta, 0.5, seed=1)
