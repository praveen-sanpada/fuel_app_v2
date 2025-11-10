import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW = BASE_DIR / os.getenv("DATA_RAW", "data/raw/oil_retail_history.csv")
DAILY_DATA = BASE_DIR / os.getenv("DAILY_DATA", "data/daily/new_days.csv")
MODEL_DIR = BASE_DIR / os.getenv("MODEL_DIR", "models")

MIN_MARGIN = float(os.getenv("MIN_MARGIN", "0.02"))
MAX_DAILY_CHANGE = float(os.getenv("MAX_DAILY_CHANGE", "0.10"))
MAX_PREMIUM = float(os.getenv("MAX_PREMIUM", "0.20"))
PRICE_SPREAD = float(os.getenv("PRICE_SPREAD", "0.30"))
PRICE_STEP = float(os.getenv("PRICE_STEP", "0.01"))

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "apssword")

FEATURE_COLS = [
    "price",
    "cost",
    "comp1_price",
    "comp2_price",
    "comp3_price",
    "avg_comp_price",
    "price_gap",
    "weekday",
    "month",
    "lag_price",
    "lag_volume",
    "ma_7_volume",
]

TARGET_COL = "volume"
