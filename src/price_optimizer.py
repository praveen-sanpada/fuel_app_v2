import numpy as np
import pandas as pd
from datetime import datetime

from .config import (
    FEATURE_COLS,
    MIN_MARGIN,
    MAX_DAILY_CHANGE,
    MAX_PREMIUM,
    PRICE_SPREAD,
    PRICE_STEP,
)
from .training import load_active_model


def recommend_price(today: dict) -> dict:
    """
    today keys (from today_example.json style):
      date, price (last_price), cost,
      comp1_price, comp2_price, comp3_price,
      optional: lag_volume, ma_7_volume
    """
    model, meta = load_active_model()

    date_str = today["date"]
    dt = datetime.fromisoformat(date_str)
    cost = float(today["cost"])
    last_price = float(today["price"])

    comp1 = float(today["comp1_price"])
    comp2 = float(today["comp2_price"])
    comp3 = float(today["comp3_price"])
    avg_comp = np.mean([comp1, comp2, comp3])

    weekday = dt.weekday()
    month = dt.month

    lag_volume = float(today.get("lag_volume", 0.0))
    ma_7_volume = float(today.get("ma_7_volume", lag_volume))

    low = avg_comp - PRICE_SPREAD
    high = avg_comp + PRICE_SPREAD
    prices = np.arange(low, high + PRICE_STEP, PRICE_STEP)

    candidates = []

    for p in prices:
        # business guardrails
        if p < cost + MIN_MARGIN:
            continue
        if abs(p - last_price) > MAX_DAILY_CHANGE:
            continue
        if p > avg_comp + MAX_PREMIUM:
            continue

        row = {
            "price": p,
            "cost": cost,
            "comp1_price": comp1,
            "comp2_price": comp2,
            "comp3_price": comp3,
            "avg_comp_price": avg_comp,
            "price_gap": p - avg_comp,
            "weekday": weekday,
            "month": month,
            "lag_price": last_price,
            "lag_volume": lag_volume,
            "ma_7_volume": ma_7_volume,
        }

        X = pd.DataFrame([row])[FEATURE_COLS]
        vol_pred = float(model.predict(X)[0])
        profit = (p - cost) * vol_pred
        candidates.append((p, vol_pred, profit))

    if not candidates:
        raise ValueError("No feasible prices under current constraints.")

    best_price, best_volume, best_profit = max(candidates, key=lambda x: x[2])

    return {
        "recommended_price": round(best_price, 3),
        "expected_volume": int(best_volume),
        "expected_profit": round(best_profit, 2),
        "avg_competitor_price": round(avg_comp, 3),
        "algorithm": meta.get("active_model", "unknown"),
    }
