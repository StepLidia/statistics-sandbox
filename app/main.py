from fastapi import FastAPI

app = FastAPI(
    title="QuantEngine",
    description="Portfolio Analytics and Optimization API",
    version="1.0.0",
)

@app.get("/health")
def health():
    return {"status": "healthy"}
