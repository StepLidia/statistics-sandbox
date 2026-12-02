from datetime import date

import pandas as pd
import yfinance as yf

def get_prices(tickers: list[str], start_date: date, end_date: date) -> pd.DataFrame:
    data = yf.download(
        tickers=tickers,
        start=start_date.isoformat(),
        end=end_date.isoformat(),
        auto_adjust=True,
        progress=False,
        multi_level_index=True,
    )

    if data is None or data.empty:
        raise ValueError("No market data available")

    return data["Close"].reindex(columns=tickers)