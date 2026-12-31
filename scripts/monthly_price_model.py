"""Shared feature engineering and prediction helpers for monthly price modeling."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd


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
