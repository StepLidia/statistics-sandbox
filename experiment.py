from datetime import date
from app.services.market_data import *

tickers = ["AAPL", "MSFT", "NVDA", "SPY", "GLD", "VOO"]

start_date = date(2020, 1, 1)
end_date = date(2026, 1, 1)

prices = get_prices(tickers, start_date, end_date)

print(prices.head())
print(prices.shape)
print(prices.dtypes)
print(prices.isna().sum())
