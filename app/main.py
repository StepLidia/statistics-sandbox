from fastapi import FastAPI
from app.api.routes import market

app = FastAPI(
    title="QuantEngine",
    description="Portfolio Analytics and Optimization API",
    version="1.0.0",
)

app.include_router(market.router, prefix="/api/v1")

@app.get("/health")
def health():
    return {"status": "healthy"}
