import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from mlops_capstone.config import CONFIG
from mlops_capstone.data import generate_dataset
from mlops_capstone.training import train_model


@pytest.fixture(scope="session")
def df():
    return generate_dataset(n_per_month=600)


@pytest.fixture(scope="session")
def champion(df):
    return train_model("logistic", df[df["month"] <= 5])


@pytest.fixture(scope="session")
def record(df):
    return df[df["month"] == 6].iloc[0].to_dict()


@pytest.fixture()
def api_key():
    return CONFIG.api_key
