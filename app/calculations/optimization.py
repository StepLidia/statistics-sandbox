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
    objective = lambda w: calculate_portfolio_variance(w, sigma)
    gradient = lambda w: 2*covariance @ w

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
    
    return result.x
    