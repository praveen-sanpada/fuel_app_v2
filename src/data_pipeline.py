import pandas as pd
from pathlib import Path
from .config import DATA_RAW, DAILY_DATA

def load_raw_history() -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW, parse_dates=["date"])
    return df

def load_daily_appends() -> pd.DataFrame:
    path = Path(DAILY_DATA)
    if not path.exists():
        return pd.DataFrame(columns=["date", "price", "cost",
                                     "comp1_price", "comp2_price", "comp3_price",
                                     "volume"])
    return pd.read_csv(path, parse_dates=["date"])

def save_daily_append(row: dict):
    """Append a single new-day record to daily CSV."""
    path = Path(DAILY_DATA)
    df_new = pd.DataFrame([row])
    df_new["date"] = pd.to_datetime(df_new["date"])
    if path.exists():
        df_existing = pd.read_csv(path, parse_dates=["date"])
        df_all = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_all = df_new
        path.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(path, index=False)

def build_full_dataset() -> pd.DataFrame:
    """Combine historical CSV + appended daily rows."""
    base = load_raw_history()
    daily = load_daily_appends()
    if not daily.empty:
        base = pd.concat([base, daily], ignore_index=True)
    base = base.sort_values("date").reset_index(drop=True)
    return base

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["avg_comp_price"] = df[["comp1_price", "comp2_price", "comp3_price"]].mean(axis=1)
    df["price_gap"] = df["price"] - df["avg_comp_price"]
    df["weekday"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month

    df = df.sort_values("date")
    df["lag_price"] = df["price"].shift(1)
    df["lag_volume"] = df["volume"].shift(1)
    df["ma_7_volume"] = df["volume"].rolling(7, min_periods=1).mean()

    df = df.dropna().reset_index(drop=True)
    return df
