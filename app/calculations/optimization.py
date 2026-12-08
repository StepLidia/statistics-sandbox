import numpy as np
import pandas as pd

def optimize_minimum_variance(covariance: pd.DataFrame) -> np.ndarray:
    ones = np.ones(covariance.shape[0])
    x = np.linalg.solve(covariance, ones) # Cov * x = 1
    weights = x / (ones @ x)
    return weights

def print_portfolio_characteristics(weights: np.ndarray, covariance: pd.DataFrame):
    print("Weights:", weights)
    print("Weight sum:", weights.sum())
    print("Gross exposure:", np.abs(weights).sum())
    print("Eigenvalues:", np.linalg.eigvalsh(covariance))
    print("Rank:", np.linalg.matrix_rank(covariance))
    print("Condition number:", np.linalg.cond(covariance))
    print("Gradient:", 2 * covariance.to_numpy() @ weights)
