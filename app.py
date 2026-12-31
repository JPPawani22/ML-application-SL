"""Light-themed Streamlit dashboard for CBSL food-price estimates."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from monthly_price_model import (  # noqa: E402
    DATA_PATH,
    MODEL_DIR,
    calculate_direction_metrics,
    calculate_regression_metrics,
    load_observations,
    make_prediction_input,
    next_month,
)

MODEL_PATH = MODEL_DIR / "catboost_monthly_price.pkl"
EVALUATION_PATH = MODEL_DIR / "evaluation.json"
HOLDOUT_PATH = MODEL_DIR / "holdout_predictions.csv"

METRIC_DETAILS = {
    "mae_rs_per_kg": ("MAE (Rs./kg)", "Lower is better", "Mean absolute price error."),
    "rmse_rs_per_kg": ("RMSE (Rs./kg)", "Lower is better", "Root mean squared error, in price units."),
    "r2": ("R2", "Higher is better", "Variance explained relative to predicting the mean; can be negative."),
    "mape_pct": ("MAPE (%)", "Lower is better", "Mean absolute percentage error; undefined for zero actuals."),
    "theils_u2_vs_persistence": ("Theil's U2 vs persistence", "Below 1 is better", "RMSE relative to the persistence forecast; 1 ties persistence."),
    "up_precision": ("Up precision", "Higher is better", "Of predicted price increases, the fraction that were actual increases."),
    "up_recall": ("Up recall", "Higher is better", "Of actual price increases, the fraction correctly predicted as increases."),
    "up_f1": ("Up F1 score", "Higher is better", "Harmonic mean of up precision and up recall."),
}

st.set_page_config(
    page_title="Sri Lankan Food Price Market",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    """
    <style>
    .stApp { background: #f3f8f1; color: #172b22; }
    [data-testid="stHeader"] { background: rgba(243, 248, 241, 0.96); }
    .block-container { max-width: 1440px; padding-top: 1.4rem; }
    .market-hero {
        background: linear-gradient(115deg, #123f2b 0%, #1f6b42 62%, #75a94b 100%);
        border-radius: 18px; padding: 1.35rem 1.7rem; color: #fff;
        margin-bottom: 1.1rem; box-shadow: 0 8px 26px rgba(20, 70, 43, .14);
    }
    .market-hero h1 { color: #fff; margin: 0 0 .25rem 0; font-size: 2rem; }
    .market-hero p { color: #e8f4e8; margin: 0; }
    .panel-title { color: #174b31; font-size: 1.28rem; font-weight: 700; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #fff; border: 1px solid #dfe9df; border-radius: 15px;
        box-shadow: 0 4px 16px rgba(28, 67, 39, .06); padding: .35rem;
    }
    div[data-testid="stButton"] button[kind="primary"] {
        background: #19834b; border-color: #19834b; border-radius: 10px;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background: #126d3d; border-color: #126d3d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="market-hero">
      <h1>🥬 Sri Lankan Food Price Market</h1>
      <p>Explore CBSL-reported prices and estimate the next monthly price with a trained CatBoost model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not DATA_PATH.exists():
    st.error("The processed dataset is missing. Run `python scripts/prepare_cbs_dataset.py --download` first.")
    st.stop()
if not MODEL_PATH.exists():
    st.error("The pickled CatBoost model is missing. Run `python scripts/train_model.py` first.")
    st.stop()
if not HOLDOUT_PATH.exists() or not EVALUATION_PATH.exists():
    st.error("Evaluation artifacts are missing. Run `python scripts/train_model.py` first.")
    st.stop()

observations = load_observations()
holdout = pd.read_csv(HOLDOUT_PATH)
evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

st.markdown("#### Choose a price series")
selector_cols = st.columns(3, gap="medium")
with selector_cols[0]:
    selected_item = st.selectbox("Food item", sorted(observations["item"].unique()))
item_rows = observations.loc[observations["item"].eq(selected_item)]
with selector_cols[1]:
    selected_market = st.selectbox("Market", sorted(item_rows["market"].unique()))
market_rows = item_rows.loc[item_rows["market"].eq(selected_market)]
with selector_cols[2]:
    selected_price_type = st.selectbox(
        "Price type",
        sorted(market_rows["price_type"].unique(), key=lambda value: (value != "retail", value)),
        format_func=str.title,
    )

series = market_rows.loc[market_rows["price_type"].eq(selected_price_type)].sort_values("scheduled_date")
latest = series.iloc[-1]
target_date = next_month(latest["scheduled_date"].date())

prediction_panel, evaluation_panel = st.columns(2, gap="large")
with prediction_panel:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Price estimate</div>', unsafe_allow_html=True)
        st.caption(
            f"Latest CBSL observation: {latest['report_date']} · "
            f"{selected_item} · {selected_market} · {selected_price_type.title()}"
        )
        with st.form("price_estimate_form"):
            latest_price = st.number_input(
                "Latest price (Rs./kg)",
                min_value=0.01,
                value=float(latest["current_price"]),
                step=1.0,
            )
            st.write(f"Estimate for **{target_date.strftime('%B %Y')}**")
            run_prediction = st.form_submit_button(
                "Estimate next-month price",
                type="primary",
                width="stretch",
            )

        if run_prediction:
            model_input = make_prediction_input(
                item=str(selected_item),
                market=str(selected_market),
                price_type=str(selected_price_type),
                last_price=float(latest_price),
                target_month=target_date.month,
            )
            estimate = float(model.predict(model_input)[0])
            st.metric(
                "Estimated price",
                f"Rs. {estimate:,.2f} / kg",
                f"{estimate - float(latest_price):+,.2f} vs. latest",
            )
            st.info("Educational estimate only; this is not an official CBSL forecast.")
        else:
            st.info("Set the latest observed price, then estimate.")

        st.markdown("**Recent CBSL observations**")
        recent = series.tail(12).set_index("scheduled_date")[["current_price"]]
        st.line_chart(
            recent,
            y="current_price",
            x_label="Monthly sample",
            y_label="Rs./kg",
            color="#19834b",
        )

with evaluation_panel:
    with st.container(border=True):
        st.markdown('<div class="panel-title">Holdout evaluation</div>', unsafe_allow_html=True)
        st.caption(
            f"Selected series · chronological test: "
            f"{evaluation['test_period']['start']} to {evaluation['test_period']['end']}"
        )
        selected_holdout = holdout.loc[
            holdout["item"].eq(selected_item)
            & holdout["market"].eq(selected_market)
            & holdout["price_type"].eq(selected_price_type)
        ].copy()

        model_columns = {
            "CatBoost": "catboost_prediction",
            "Linear Regression": "linear_regression_prediction",
            "Persistence": "persistence_prediction",
        }
        evaluation_model_names = {
            "CatBoost": "catboost",
            "Linear Regression": "linear_regression_baseline",
            "Persistence": "persistence_baseline",
        }
        metric_rows = []
        if selected_holdout.empty:
            st.warning(
                "No consecutive-month holdout rows for this series; showing aggregate holdout metrics."
            )
            per_model_metrics = {
                display_name: evaluation["test_metrics"][evaluation_model_names[display_name]]
                for display_name in model_columns
            }
        else:
            per_model_metrics = {}
            for model_name, prediction_column in model_columns.items():
                per_model_metrics[model_name] = {
                    **calculate_regression_metrics(
                        selected_holdout["target_price"],
                        selected_holdout[prediction_column],
                        naive_predictions=selected_holdout["persistence_prediction"],
                    ),
                    **calculate_direction_metrics(
                        selected_holdout["target_price"],
                        selected_holdout[prediction_column],
                        selected_holdout["persistence_prediction"],
                    ),
                }
            st.caption(f"{len(selected_holdout)} held-out predictions for this series.")
            catboost_mae = per_model_metrics["CatBoost"]["mae_rs_per_kg"]
            persistence_mae = per_model_metrics["Persistence"]["mae_rs_per_kg"]
            best_label = "CatBoost" if catboost_mae <= persistence_mae else "Persistence"
            st.metric("Lowest selected-series MAE", best_label)
            all_predictions = selected_holdout[
                ["scheduled_date", "target_price", *model_columns.values()]
            ].set_index("scheduled_date")
            st.line_chart(
                all_predictions,
                y=["target_price", *model_columns.values()],
                x_label="Holdout month",
                y_label="Rs./kg",
                color=["#263238", "#19834b", "#d18b24", "#75818b"],
            )
        for key, (label, _, _) in METRIC_DETAILS.items():
            metric_rows.append(
                {
                    "Metric": label,
                    "CatBoost": per_model_metrics["CatBoost"][key],
                    "Linear Regression": per_model_metrics["Linear Regression"][key],
                    "Persistence": per_model_metrics["Persistence"][key],
                }
            )
        metric_table = pd.DataFrame(metric_rows).set_index("Metric")
        st.dataframe(
            metric_table.style.format("{:.3f}", na_rep="N/A"),
            width="stretch",
            height=470,
        )
        with st.expander("Metric definitions and how to read them"):
            for label, direction, meaning in METRIC_DETAILS.values():
                st.markdown(f"- **{label}** ({direction}): {meaning}")
            st.caption(
                "R2 can be negative; MAPE is unavailable when an actual price is zero. "
                "Theil's U2 compares RMSE with persistence (below 1 is better). "
                "Direction scores use price increase as the positive class; unchanged "
                "and falling prices are grouped as non-increases."
            )

st.caption(
    "Source: Central Bank of Sri Lanka Daily Price Reports. Missing or unsupported "
    "market prices are never fabricated. Fish is replaced by imported Big Onion, "
    "Potato, and Dried Chilli; rice wholesale prices are not available for Dambulla/Pettah."
)
