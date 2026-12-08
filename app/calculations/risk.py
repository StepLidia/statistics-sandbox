import numpy as np
import pandas as pd

def calculate_portfolio_return(weights: np.ndarray, expected_returns: pd.Series) -> float:
    return float(weights @ expected_returns)

def calculate_portfolio_variance(weights: np.ndarray, covariance: pd.DataFrame) -> float:
    return float(weights @ covariance @ weights)

def calculate_portfolio_volatility(weights: np.ndarray, covariance: pd.DataFrame) -> float:
    return np.sqrt(calculate_portfolio_variance(weights, covariance))

def calculate_sharpe_ratio(portfolio_return: float, portfolio_volatility: float, risk_free_rate: float) -> float:
    return (portfolio_return - risk_free_rate)/portfolio_volatility
    