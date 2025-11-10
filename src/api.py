from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from .config import ADMIN_USERNAME, ADMIN_PASSWORD
from .training import train_model
from .price_optimizer import recommend_price
from .data_pipeline import save_daily_append

app = FastAPI(title="Fuel Price Optimization API")


class LoginRequest(BaseModel):
    username: str
    password: str


class TrainRequest(BaseModel):
    algorithm: str = "xgboost"  # "xgboost" | "random_forest" | "linear"


class TodayPayload(BaseModel):
    date: str
    price: float  # yesterday price
    cost: float
    comp1_price: float
    comp2_price: float
    comp3_price: float
    lag_volume: Optional[float] = None
    ma_7_volume: Optional[float] = None


class DailyAppend(BaseModel):
    date: str
    price: float
    cost: float
    comp1_price: float
    comp2_price: float
    comp3_price: float
    volume: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/login")
def login(payload: LoginRequest):
    if payload.username == ADMIN_USERNAME and payload.password == ADMIN_PASSWORD:
        # simple login; no JWT, frontend holds session
        return {"status": "success"}
    raise HTTPException(status_code=401, detail="Invalid credentials")


@app.post("/train_model")
def api_train(req: TrainRequest):
    try:
        meta = train_model(req.algorithm)
        return {"status": "success", "metadata": meta}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/append_day")
def api_append_day(row: DailyAppend):
    try:
        save_daily_append(row.dict())
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend_price")
def api_recommend(today: TodayPayload):
    try:
        result = recommend_price(today.dict())
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
