from datetime import date
from app.services.market_data import *
from app.api.calculations.statistics import *

tickers = ["AAPL", "MSFT", "NVDA", "SPY", "GLD", "VOO"]

start_date = date(2020, 1, 1)
end_date = date(2026, 1, 1)

prices = get_prices(tickers, start_date, end_date)
returns = calculate_simple_returns(prices)

print(calculate_covariance(returns, False))
print(returns.cov())
print(calculate_correlation(returns))
print(returns.corr())
