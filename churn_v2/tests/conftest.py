import warnings

import pytest

from churn_v2.data.sources import generate_simulated
from churn_v2.data.splits import stratified_split

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def sim_df():
    return generate_simulated(4000, seed=7)


@pytest.fixture(scope="session")
def sim_split(sim_df):
    return stratified_split(sim_df, seed=11, dataset_name="sim-test")
