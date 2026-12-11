from datetime import date
from app.services.market_data import *
from app.calculations.statistics import *
from app.calculations.risk import *
from app.calculations.optimization import *

tickers = ["AAPL", "MSFT", "NVDA", "SPY", "GLD", "VOO"]

start_date = date(2020, 1, 1)
end_date = date(2026, 1, 1)

prices = get_prices(tickers, start_date, end_date)
returns = calculate_simple_returns(prices)
cov = calculate_covariance(returns, False)

print(calculate_covariance(returns, False))
print(returns.cov())
print(calculate_correlation(returns))
print(returns.corr())

weights = np.array([0.3, 0.2, 0.1, 0.15, 0.05, 0.2])
print(calculate_portfolio_return(weights, calculate_expected_returns(returns, True)))
optimal_weights = optimize_minimum_variance(cov)
print_portfolio_characteristics(optimal_weights, cov)

eigenvalues, eigenvectors = np.linalg.eigh(cov)

smallest_eigenvector = pd.Series(
    eigenvectors[:, 0],
    index=cov.columns,
)

print(smallest_eigenvector)
print(smallest_eigenvector.sum())

print(calculate_correlation(returns))

for alpha in [0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]:
    regularized = regularize_covariance(cov, alpha)
    weights = optimize_minimum_variance(regularized)

    print("Alpha:", alpha)
    print("Condition number:", np.linalg.cond(regularized))
    print("Weights:", weights)
    print("Gross exposure:", np.abs(weights).sum())
    print("Variance:", calculate_portfolio_variance(weights, cov))

alpha = 1e-5
regularized = regularize_covariance(cov, alpha)

optimal_weights = optimize_minimum_variance_numerical(regularized, 0.0, 1.0)
print(optimal_weights)

print("### Different parameters simulation ###")
alpha = [0, 1e-5, 0, 1e-5, 0, 1e-5]
min_weights = [-10, -10, 0, 0, 0, 0]
max_weights = [10, 10, 1, 1, 0.3, 0.3]

for i in range(6):
    print(f"# Experiment {i} #")
    regularized = regularize_covariance(cov, alpha[i])
    optimal_weights = optimize_minimum_variance_numerical(regularized, min_weights[i], max_weights[i])
    print_portfolio_characteristics(optimal_weights, cov)
    r = calculate_kkt_residual(optimal_weights, regularized, min_weights[i], max_weights[i]) # KKT conditions check
    print(f"KKT residual: {r:.12e}")