import json
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from .config import MODEL_DIR, FEATURE_COLS, TARGET_COL
from .data_pipeline import build_full_dataset, engineer_features

def get_model_instance(algorithm: str):
    if algorithm == "random_forest":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
    elif algorithm == "xgboost":
        return XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
        )
    elif algorithm == "linear":
        return LinearRegression()
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

def train_model(algorithm: str = "xgboost") -> dict:
    df_raw = build_full_dataset()
    df_feat = engineer_features(df_raw)

    X = df_feat[FEATURE_COLS]
    y = df_feat[TARGET_COL]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = get_model_instance(algorithm)
    model.fit(X_train, y_train)

    r2 = model.score(X_val, y_val)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"model_{algorithm}.pkl"
    joblib.dump(model, model_path)

    # save metadata
    meta_path = MODEL_DIR / "metadata.json"
    meta = {
        "active_model": algorithm,
        "model_path": str(model_path),
        "r2_val": r2,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return meta

def load_active_model():
    meta_path = MODEL_DIR / "metadata.json"
    if not meta_path.exists():
        raise RuntimeError("No trained model. Train first.")
    with open(meta_path) as f:
        meta = json.load(f)
    model_path = Path(meta["model_path"])
    model = joblib.load(model_path)
    return model, meta
