from datetime import date
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.schemas.market import (MarketPricesResponse, PriceObservation)
from app.services.market_data import get_prices

router = APIRouter(prefix="/market", tags=["Market Data"])

@router.get("/prices", response_model=MarketPricesResponse)
def get_market_prices(
    tickers: Annotated[list[str], Query(min_length=1)], 
    start_date: date,
    end_date: date
) -> MarketPricesResponse:
    
    if start_date >= end_date:
        raise HTTPException(status_code=400, detail="Start date should precede end date")

    tickers = list(dict.fromkeys(ticker.strip().upper() for ticker in tickers))

    try:
        prices = get_prices(tickers, start_date, end_date) # yfinance is blocking, no async
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    observations = [
        PriceObservation(date=timestamp.date(), prices={
            ticker: None if pd.isna(value) else float(value) for ticker, value in row.items()
        }) for timestamp, row in prices.iterrows()
    ]

    return MarketPricesResponse(tickers=tickers, observations=observations)