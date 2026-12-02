from datetime import date
from pydantic import BaseModel

class PriceObservation(BaseModel):
    date: date
    prices: dict[str, float | None]

class MarketPricesResponse(BaseModel):
    tickers: list[str]
    observations: list[PriceObservation]