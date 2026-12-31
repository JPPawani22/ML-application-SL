"""Streamlit interface for one-month-ahead CBSL food price estimates."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from monthly_price_model import (  # noqa: E402
    DATA_PATH,
    MODEL_DIR,
    load_observations,
    make_prediction_input,
    next_month,
)

MODEL_PATH = MODEL_DIR / "catboost_monthly_price.cbm"
EVALUATION_PATH = MODEL_DIR / "evaluation.json"

st.set_page_config(page_title="Sri Lankan Food Price Estimator", page_icon="🥬", layout="wide")
st.title("Sri Lankan Food Price Estimator")
st.caption("A student ML application based on selected CBSL Daily Price Reports.")

if not DATA_PATH.exists():
    st.error("The processed dataset is missing. Run the data preparation script first.")
    st.stop()
if not MODEL_PATH.exists():
    st.error("The trained model is missing. Run `python scripts/train_model.py` first.")
    st.stop()

observations = load_observations()
model = CatBoostRegressor()
model.load_model(MODEL_PATH)

choices = (
    observations[["item", "market", "price_type"]]
    .drop_duplicates()
    .sort_values(["item", "market", "price_type"])
)
choice_labels = [
    f"{row.item} | {row.market} | {row.price_type.title()}"
    for row in choices.itertuples(index=False)
]

with st.sidebar:
    st.header("Prediction inputs")
    selected_label = st.selectbox("Item / market / price type", choice_labels)
    selected = choices.iloc[choice_labels.index(selected_label)]
    series = observations.loc[
        observations["item"].eq(selected["item"])
        & observations["market"].eq(selected["market"])
        & observations["price_type"].eq(selected["price_type"])
    ].sort_values("scheduled_date")
    latest = series.iloc[-1]
    latest_price = st.number_input(
        f"Latest observed price (Rs./kg) — CBSL sample {latest['report_date']}",
        min_value=0.01,
        value=float(latest["current_price"]),
        step=1.0,
    )
    target_date = next_month(latest["scheduled_date"].date())
    st.write(f"Forecasting next month: **{target_date.strftime('%B %Y')}**")
    run_prediction = st.button("Estimate price", type="primary", use_container_width=True)

if run_prediction:
    model_input = make_prediction_input(
        item=str(selected["item"]),
        market=str(selected["market"]),
        price_type=str(selected["price_type"]),
        last_price=float(latest_price),
        target_month=target_date.month,
    )
    estimate = float(model.predict(model_input)[0])
    st.subheader("Estimated next-month price")
    st.metric(
        label=f"{selected['item']} · {selected['market']} · {selected['price_type'].title()}",
        value=f"Rs. {estimate:,.2f} / kg",
        delta=f"{estimate - float(latest_price):+,.2f} vs. last reported price",
    )
    st.warning(
        "This is an educational estimate, not an official CBSL forecast. "
        "It uses a small monthly dataset and may be inaccurate."
    )
else:
    st.info("Choose an observed series, enter its latest reported price, then estimate.")

left, right = st.columns(2)
with left:
    st.subheader("Recent reported prices")
    recent = series.tail(12).set_index("scheduled_date")[["current_price"]]
    st.line_chart(recent, y="current_price", x_label="Scheduled monthly sample", y_label="Rs./kg")
with right:
    st.subheader("Model and data notes")
    st.write(
        "The model predicts the next consecutive monthly sample from the latest "
        "reported price, item, market, price type, and target month."
    )
    st.write("The test set is chronological (July–December 2026); the baseline is last month's price.")
    if EVALUATION_PATH.exists():
        evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        test = evaluation["test_metrics"]
        st.write(
            f"Holdout MAE — CatBoost: Rs. {test['catboost']['mae_rs_per_kg']:,.2f}/kg; "
            f"persistence: Rs. {test['persistence_baseline']['mae_rs_per_kg']:,.2f}/kg."
        )
    st.caption(
        "Fish was replaced by imported Big Onion, Potato, and Dried Chilli. "
        "CBSL rice wholesale prices are unavailable for Dambulla/Pettah."
    )
