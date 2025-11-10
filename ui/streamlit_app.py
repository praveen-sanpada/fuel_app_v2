import os
from datetime import date
import requests
import streamlit as st

from dotenv import load_dotenv

load_dotenv()

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "apssword")


def api_post(path: str, json: dict):
    url = f"{API_BASE}{path}"
    resp = requests.post(url, json=json, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"API error {resp.status_code}: {resp.text}")
    return resp.json()


def login_page():
    st.title("🔐 Fuel Price Optimizer – Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        try:
            # simple local check OR call /login
            payload = {"username": username, "password": password}
            resp = api_post("/login", payload)
            if resp.get("status") == "success":
                st.session_state["logged_in"] = True
                st.experimental_rerun()
        except Exception:
            st.error("Invalid credentials or backend error")

    st.info("Use admin / apssword as configured in backend .env.")


def main_app():
    st.set_page_config(page_title="Fuel Price Optimizer", layout="wide")

    st.sidebar.title("Input Parameters")

    # --- Logout ---
    if st.sidebar.button("Logout"):
        st.session_state["logged_in"] = False
        st.experimental_rerun()

    # --- Today's inputs (today_example.json style) ---
    st.sidebar.subheader("Today")
    today_date = st.sidebar.date_input("Date", value=date.today())
    cost = st.sidebar.number_input("Cost per Liter", value=1.30, step=0.01, format="%.3f")
    last_price = st.sidebar.number_input("Yesterday's Price", value=1.55, step=0.01, format="%.3f")

    st.sidebar.subheader("Competitor Prices")
    comp1 = st.sidebar.number_input("Competitor 1 Price", value=1.54, step=0.01, format="%.3f")
    comp2 = st.sidebar.number_input("Competitor 2 Price", value=1.53, step=0.01, format="%.3f")
    comp3 = st.sidebar.number_input("Competitor 3 Price", value=1.56, step=0.01, format="%.3f")

    st.sidebar.subheader("Optional History")
    lag_volume = st.sidebar.number_input("Previous Volume (Liters)", value=50000.0, step=1000.0)
    ma_7_volume = st.sidebar.number_input("7-day Avg Volume (Liters)", value=48000.0, step=1000.0)

    # --- Model controls ---
    st.sidebar.subheader("Model Training")
    algo = st.sidebar.selectbox(
        "Algorithm",
        options=[
            ("xgboost", "XGBoost"),
            ("random_forest", "Random Forest"),
            ("linear", "Linear Regression"),
        ],
        format_func=lambda x: x[1],
    )[0]

    if st.sidebar.button("Train / Retrain Model"):
        with st.spinner("Training model..."):
            try:
                resp = api_post("/train_model", {"algorithm": algo})
                st.success(f"Model trained with R²={resp['metadata']['r2_val']:.3f}")
            except Exception as e:
                st.error(f"Training failed: {e}")

    # --- Main layout ---
    st.title("⛽ Fuel Price Optimizer")
    st.write("Optimize your fuel prices to maximize profit using machine learning.")

    col1, col2 = st.columns([2, 1])

    # Market analysis
    with col1:
        st.subheader("📊 Market Analysis")
        avg_comp = (comp1 + comp2 + comp3) / 3.0
        cheapest = min(comp1, comp2, comp3)
        most_exp = max(comp1, comp2, comp3)
        margin_pct = (last_price - cost) / last_price * 100.0 if last_price > 0 else 0.0

        c1, c2, c3 = st.columns(3)
        c1.metric("Average Competitor Price", f"${avg_comp:.3f}")
        c2.metric("Cheapest Competitor", f"${cheapest:.3f}")
        c3.metric("Most Expensive", f"${most_exp:.3f}")

        st.metric("Current Margin", f"{margin_pct:.1f}%")

        st.subheader("⚖️ Business Constraints")
        st.markdown(
            """
            **Active Constraints:**
            - Maximum daily price change: as configured in backend
            - Minimum profit margin: > cost + MIN_MARGIN
            - Maximum premium over competitors: +MAX_PREMIUM
            - Price must exceed cost by minimum margin
            """
        )

    # Optimization button
    with col2:
        st.subheader("⚙️ Optimization")
        if st.button("🚀 Optimize Price", use_container_width=True):
            with st.spinner("Optimizing..."):
                try:
                    payload = {
                        "date": today_date.isoformat(),
                        "price": last_price,
                        "cost": cost,
                        "comp1_price": comp1,
                        "comp2_price": comp2,
                        "comp3_price": comp3,
                        "lag_volume": lag_volume,
                        "ma_7_volume": ma_7_volume,
                    }
                    resp = api_post("/recommend_price", payload)
                    data = resp["data"]

                    rec_price = data["recommended_price"]
                    expected_vol = data["expected_volume"]
                    expected_profit = data["expected_profit"]

                    # baseline profit (using yesterday price + lag_volume)
                    current_profit = (last_price - cost) * lag_volume

                    st.success("Optimization complete.")
                    st.metric("Recommended Price", f"${rec_price:.3f}")
                    st.metric("Expected Volume", f"{expected_vol:,} L")
                    st.metric("Expected Profit", f"${expected_profit:,.2f}")

                    uplift = expected_profit - current_profit
                    st.metric("Profit Uplift vs Current", f"${uplift:,.2f}")

                except Exception as e:
                    st.error(f"Optimization failed: {e}")

    # --- Append new actual day data section ---
    st.markdown("---")
    st.header("📥 Log Yesterday's Actual Data")

    col_a, col_b = st.columns(2)
    with col_a:
        log_date = st.date_input("Log Date", value=date.today())
        log_price = st.number_input("Actual Price", value=last_price, step=0.01, format="%.3f")
        log_cost = st.number_input("Actual Cost", value=cost, step=0.01, format="%.3f")
    with col_b:
        log_comp1 = st.number_input("Actual Comp 1", value=comp1, step=0.01, format="%.3f")
        log_comp2 = st.number_input("Actual Comp 2", value=comp2, step=0.01, format="%.3f")
        log_comp3 = st.number_input("Actual Comp 3", value=comp3, step=0.01, format="%.3f")
        log_volume = st.number_input("Actual Volume Sold", value=lag_volume, step=1000.0)

    if st.button("➕ Append Day to Training Data"):
        with st.spinner("Saving..."):
            try:
                payload = {
                    "date": log_date.isoformat(),
                    "price": log_price,
                    "cost": log_cost,
                    "comp1_price": log_comp1,
                    "comp2_price": log_comp2,
                    "comp3_price": log_comp3,
                    "volume": log_volume,
                }
                resp = api_post("/append_day", payload)
                if resp.get("status") == "success":
                    st.success("Day appended to training data.")
                else:
                    st.error("Failed to append.")
            except Exception as e:
                st.error(f"Append failed: {e}")


# =======================
# ENTRYPOINT
# =======================
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    login_page()
else:
    main_app()
