import numpy as np
import pandas as pd

def optimize_minimum_variance(covariance: pd.DataFrame) -> np.ndarray:
    ones = np.ones(covariance.shape[0])
    x = np.linalg.solve(covariance, ones) # Cov * x = 1
    weights = x / (ones @ x)
    return weights

