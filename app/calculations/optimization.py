import numpy as np
import pandas as pd

from scipy.optimize import minimize

from app.calculations.risk import calculate_portfolio_variance

def optimize_minimum_variance(covariance: pd.DataFrame) -> np.ndarray:
    ones = np.ones(covariance.shape[0])
    x = np.linalg.solve(covariance, ones) # Cov * x = 1
    weights = x / (ones @ x)
    return weights

def print_portfolio_characteristics(weights: np.ndarray, covariance: pd.DataFrame):
    print("Weights:", weights)
    print("Weight sum:", weights.sum())
    print("Gross exposure:", np.abs(weights).sum())
    print("Variance:", calculate_portfolio_variance(weights, covariance))
    print("Eigenvalues:", np.linalg.eigvalsh(covariance))
    print("Rank:", np.linalg.matrix_rank(covariance))
    print("Condition number:", np.linalg.cond(covariance))
    print("Gradient:", 2 * covariance.to_numpy() @ weights)

def optimize_minimum_variance_numerical(covariance: pd.DataFrame, min_weight: float, max_weight: float) -> np.ndarray:
    N = covariance.shape[0]
    initial_weights = np.ones(N)/N

    if not N * min_weight <= 1 <= N * max_weight:
        raise ValueError("Infeasible weight constraints")

    bounds = [(min_weight, max_weight)] * N
    constraints = [
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1,
            "jac": lambda w: np.ones_like(w)
        }
    ]
    sigma = covariance.to_numpy()
    scale = 1 / np.max(np.diag(sigma)) # to improve behavior of optimizer
    objective = lambda w: scale * calculate_portfolio_variance(w, sigma)
    gradient = lambda w: 2 * scale * sigma @ w

    result = minimize(
        fun=objective,
        x0=initial_weights, 
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12}
    )

    if result.success is False:
        raise ValueError(f"Unable to find minimum: {result.Message}") 

    weights = result.x

    residual = calculate_kkt_residual(weights, covariance, min_weight, max_weight)

    if residual > 1e-6:
        raise ValueError(f"Optimality tolerance exceeded: {residual:.6e}")
    
    return weights

def calculate_kkt_residual(weights: np.ndarray, covariance: pd.DataFrame, min_weight: float, max_weight: float) -> float:
    sigma = covariance.to_numpy()
    gradient = 2 * sigma @ weights

    i = weights > min_weight + 1e-12
    j = weights < max_weight - 1e-12

    if not i.any() or not j.any():
        return 0.0

    scale = np.max(np.diag(sigma))
    r = max(np.max(gradient[i]) - np.min(gradient[j]), 0.0) / scale if scale > 0 else 0.0 # diagnostic independent of annualization

    return float(r)
    