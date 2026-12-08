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

print(calculate_covariance(returns, False))
print(returns.cov())
print(calculate_correlation(returns))
print(returns.corr())

weights = np.array([0.3, 0.2, 0.1, 0.15, 0.05, 0.2])
print(calculate_portfolio_return(weights, calculate_expected_returns(returns, True)))
print(optimize_minimum_variance(returns.cov()))
