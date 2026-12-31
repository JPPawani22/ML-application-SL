"""Shared feature engineering and prediction helpers for monthly price modeling."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "model_ready_prices.csv"
MODEL_DIR = ROOT / "models"
FEATURE_COLUMNS = ["item", "market", "price_type", "target_month", "lag_1"]
CATEGORICAL_COLUMNS = ["item", "market", "price_type"]
SERIES_COLUMNS = ["item", "market", "price_type"]


def load_observations(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load verified, published monthly observations and normalize their types."""
    frame = pd.read_csv(path)
    frame = frame.loc[frame["availability_status"] == "available"].copy()
    frame["scheduled_date"] = pd.to_datetime(frame["scheduled_date"], errors="raise")
    frame["current_price"] = pd.to_numeric(frame["current_price"], errors="raise")
    frame["period_index"] = frame["scheduled_date"].dt.year * 12 + frame["scheduled_date"].dt.month
    return frame.sort_values(["scheduled_date", *SERIES_COLUMNS]).reset_index(drop=True)


def build_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Build one-month-ahead rows; never carry a lag across a missing month."""
    frame = observations.sort_values([*SERIES_COLUMNS, "scheduled_date"]).copy()
    grouped = frame.groupby(SERIES_COLUMNS, sort=False)
    frame["lag_1"] = grouped["current_price"].shift(1)
    frame["lag_period"] = grouped["period_index"].shift(1)
    frame["target_month"] = frame["scheduled_date"].dt.month
    consecutive = frame["period_index"].sub(frame["lag_period"]).eq(1)
    frame = frame.loc[frame["lag_1"].notna() & consecutive].copy()
    frame = frame.rename(columns={"current_price": "target_price"})
    return frame.sort_values(["scheduled_date", *SERIES_COLUMNS]).reset_index(drop=True)


def next_month(reference_date: date) -> date:
    """Return the first day of the month following a given observation date."""
    if reference_date.month == 12:
        return date(reference_date.year + 1, 1, 1)
    return date(reference_date.year, reference_date.month + 1, 1)


def make_prediction_input(
    item: str,
    market: str,
    price_type: str,
    last_price: float,
    target_month: int,
) -> pd.DataFrame:
    """Create a model row matching the saved training feature schema."""
    if last_price <= 0:
        raise ValueError("The latest reported price must be greater than zero.")
    if target_month not in range(1, 13):
        raise ValueError("target_month must be an integer from 1 to 12.")
    return pd.DataFrame(
        [
            {
                "item": item,
                "market": market,
                "price_type": price_type,
                "target_month": target_month,
                "lag_1": float(last_price),
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def make_linear_regression_pipeline() -> Pipeline:
    """Create the simple regression baseline with safe categorical encoding."""
    preprocessing = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            )
        ],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("regression", LinearRegression()),
        ]
    )


def calculate_regression_metrics(
    actual: list[float] | np.ndarray | pd.Series,
    predicted: list[float] | np.ndarray | pd.Series,
    naive_predictions: list[float] | np.ndarray | pd.Series | None = None,
) -> dict[str, float | None]:
    """Calculate core price-error, fit, and persistence-comparison metrics."""
    truth = np.asarray(actual, dtype=float).reshape(-1)
    forecast = np.asarray(predicted, dtype=float).reshape(-1)
    if truth.size == 0 or truth.shape != forecast.shape:
        raise ValueError("actual and predicted must be non-empty arrays of equal length.")
    if not np.isfinite(truth).all() or not np.isfinite(forecast).all():
        raise ValueError("actual and predicted values must all be finite.")
    if (truth < 0).any():
        raise ValueError("Price targets must be non-negative.")

    error = forecast - truth
    absolute_error = np.abs(error)
    nonzero_truth = truth != 0
    percentage_error = error[nonzero_truth] / truth[nonzero_truth]

    theils_u2: float | None = None
    if naive_predictions is not None:
        naive = np.asarray(naive_predictions, dtype=float).reshape(-1)
        if naive.shape != truth.shape or not np.isfinite(naive).all():
            raise ValueError("naive_predictions must be finite and have the same length as actual.")
        if (naive < 0).any():
            raise ValueError("Naive price predictions must be non-negative.")
        naive_rmse = float(np.sqrt(np.mean((naive - truth) ** 2)))
        if naive_rmse > 0:
            theils_u2 = float(np.sqrt(np.mean(error**2)) / naive_rmse)

    return {
        "mae_rs_per_kg": float(np.mean(absolute_error)),
        "rmse_rs_per_kg": float(np.sqrt(np.mean(error**2))),
        "r2": float(r2_score(truth, forecast, force_finite=True)),
        "mape_pct": float(np.mean(np.abs(percentage_error)) * 100) if nonzero_truth.any() else None,
        "theils_u2_vs_persistence": theils_u2,
    }


def calculate_direction_metrics(
    actual: list[float] | np.ndarray | pd.Series,
    predicted: list[float] | np.ndarray | pd.Series,
    reference_prices: list[float] | np.ndarray | pd.Series,
) -> dict[str, float | None]:
    """Score predicted price increases, treating flat prices as non-increases."""
    truth = np.asarray(actual, dtype=float).reshape(-1)
    forecast = np.asarray(predicted, dtype=float).reshape(-1)
    reference = np.asarray(reference_prices, dtype=float).reshape(-1)
    if truth.size == 0 or truth.shape != forecast.shape or truth.shape != reference.shape:
        raise ValueError(
            "actual, predicted, and reference_prices must be non-empty arrays of equal length."
        )
    if (
        not np.isfinite(truth).all()
        or not np.isfinite(forecast).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError(
            "actual, predicted, and reference_prices values must all be finite."
        )
    if (truth < 0).any() or (reference < 0).any():
        raise ValueError("Actual and reference prices must be non-negative.")

    actual_up = truth > reference
    predicted_up = forecast > reference
    true_positives = int(np.sum(actual_up & predicted_up))
    false_positives = int(np.sum(~actual_up & predicted_up))
    false_negatives = int(np.sum(actual_up & ~predicted_up))
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    f1_denominator = 2 * true_positives + false_positives + false_negatives

    precision = (
        float(true_positives / precision_denominator)
        if precision_denominator
        else None
    )
    recall = (
        float(true_positives / recall_denominator)
        if recall_denominator
        else None
    )
    f1 = (
        float(2 * true_positives / f1_denominator)
        if f1_denominator
        else None
    )
    return {
        "up_precision": precision,
        "up_recall": recall,
        "up_f1": f1,
    }
