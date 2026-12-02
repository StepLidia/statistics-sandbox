from datetime import date
from app.services.market_data import *
from app.api.calculations.statistics import *

tickers = ["AAPL", "MSFT", "NVDA", "SPY", "GLD", "VOO"]

start_date = date(2020, 1, 1)
end_date = date(2026, 1, 1)

prices = get_prices(tickers, start_date, end_date)

print(calculate_log_returns(prices))
