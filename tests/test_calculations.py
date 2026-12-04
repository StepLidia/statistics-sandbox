import numpy as np
import pandas as pd
import pytest

from app.calculations.statistics import (
    calculate_expected_returns,
    calculate_covariance,
    calculate_correlation
)

@pytest.fixture
def returns():
    return pd.DataFrame({
        "AAPL": [0.01, 0.02, 0.03],
        "MSFT": [0.02, 0.04, 0.03]
    })

@pytest.mark.parametrize("annualize, coefficient", [
    (False, 1),
    (True, 252)
])
def test_expected_returns(returns, annualize, coefficient):
    actual = calculate_expected_returns(returns, annualize)
    expected = returns.mean() * coefficient

    np.testing.assert_allclose(actual, expected)

@pytest.mark.parametrize("annualize, coefficient", [
    (False, 1),
    (True, 252)
])
def test_covariance(returns, annualize, coefficient):
    actual = calculate_covariance(returns, annualize)
    expected = returns.cov() * coefficient

    pd.testing.assert_frame_equal(actual, expected)

def test_correlation(returns):
    actual = calculate_correlation(returns)
    expected = returns.corr()

    pd.testing.assert_frame_equal(actual, expected)

