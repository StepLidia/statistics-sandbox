import numpy as np
import pandas as pd
import pytest

from app.calculations.statistics import (
    calculate_expected_returns,
    calculate_covariance,
    calculate_correlation
)

from app.calculations.risk import (
    calculate_portfolio_variance
)

from app.calculations.optimization import (
    optimize_minimum_variance
)

@pytest.fixture
def returns():
    return pd.DataFrame({
        "AAPL": [0.01, 0.02, 0.03],
        "MSFT": [0.02, 0.04, 0.03]
    })

@pytest.fixture
def covariance():
    return pd.DataFrame([
    [0.040, 0.006, 0.002],
    [0.006, 0.0225, 0.003],
    [0.002, 0.003, 0.010],
])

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

def test_covariance_is_symmetric(returns):
    covariance = calculate_covariance(returns, False)

    np.testing.assert_allclose(covariance, covariance.T)

def test_covariance_is_positive_semidefinite(returns):
    covariance = calculate_covariance(returns, False)
    eigenvalues = np.linalg.eigvalsh(covariance)

    assert np.all(eigenvalues >= -1e-12)

def test_portfolio_min_variance(covariance):
    actual = optimize_minimum_variance(covariance)
    variance = calculate_portfolio_variance(actual, covariance)
    variance_equal_weights = calculate_portfolio_variance(np.ones(3) * 0.5, covariance)

    assert np.isclose(np.sum(actual), 1.0)
    assert variance <= variance_equal_weights + 1e-12

def test_portfolio_min_variance_gradient(covariance):
    actual = optimize_minimum_variance(covariance)
    gradient = 2 * covariance.to_numpy() @ actual

    assert np.allclose(gradient, gradient[0])

