import pandas as pd
import numpy as np

def calculate_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).iloc[1:]

def calculate_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).iloc[1:]

def calculate_expected_returns(returns: pd.DataFrame, annualize: bool) -> pd.Series:
    t = returns.shape[0]
    coeff = 252 if annualize else 1
    return returns.T @ np.ones(t) * coeff/t

def calculate_covariance(returns: pd.DataFrame, annualize: bool) -> pd.DataFrame:
    t = returns.shape[0]
    x = returns - calculate_expected_returns(returns, False)
    coeff = 252 if annualize else 1
    covariance = x.T @ x * coeff/(t-1)
    return covariance

def calculate_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    covariance = calculate_covariance(returns, False)
    deviation = np.sqrt(np.diag(covariance))
    matrix_deviation = np.outer(deviation, deviation)
    return covariance/matrix_deviation

def regularize_covariance(covariance: pd.DataFrame, alpha: float) -> pd.DataFrame:
    return covariance + alpha * np.eye(covariance.shape[0])