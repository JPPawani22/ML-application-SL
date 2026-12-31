import csv
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from scripts.monthly_price_model import build_features, make_prediction_input, next_month


def sample_observations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scheduled_date": day,
                "item": "Beans",
                "market": "Dambulla",
                "price_type": "retail",
                "current_price": price,
                "period_index": period,
            }
            for day, period, price in [
                ("2025-01-25", 2025 * 12 + 1, 100),
                ("2025-02-25", 2025 * 12 + 2, 110),
                ("2025-04-25", 2025 * 12 + 4, 130),
            ]
        ]
    ).assign(scheduled_date=lambda frame: pd.to_datetime(frame["scheduled_date"]))


class MonthlyPriceModelTests(unittest.TestCase):
    def test_features_use_previous_month_and_drop_gaps(self) -> None:
        features = build_features(sample_observations())

        self.assertEqual(len(features), 1)
        row = features.iloc[0]
        self.assertEqual(row["scheduled_date"], pd.Timestamp("2025-02-25"))
        self.assertEqual(row["lag_1"], 100)
        self.assertEqual(row["target_price"], 110)

    def test_prediction_input_has_training_schema_and_validates_price(self) -> None:
        row = make_prediction_input("Beans", "Dambulla", "retail", 120, 3)

        self.assertEqual(
            list(row.columns),
            ["item", "market", "price_type", "target_month", "lag_1"],
        )
        self.assertEqual(row.loc[0, "lag_1"], 120)
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            make_prediction_input("Beans", "Dambulla", "retail", 0, 3)

    def test_next_month_rolls_over_year(self) -> None:
        self.assertEqual(next_month(date(2026, 12, 25)), date(2027, 1, 1))

    def test_selected_staples_are_present_and_unsupported_rice_wholesale_stays_missing(self) -> None:
        processed = Path(__file__).resolve().parents[1] / "data" / "processed"
        with (processed / "monthly_prices.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))

        self.assertEqual(
            {row["item"] for row in rows},
            {
                "Beans",
                "Carrot",
                "Tomato",
                "Samba",
                "Nadu",
                "Big Onion (Imp)",
                "Potato (Imp)",
                "Dried Chilli (Imp)",
            },
        )
        unsupported = [
            row
            for row in rows
            if row["category"] == "rice" and row["price_type"] == "wholesale"
        ]
        self.assertTrue(unsupported)
        self.assertTrue(all(row["availability_status"] != "available" for row in unsupported))
        self.assertTrue(all(row["current_price"] == "NA" for row in unsupported))
        self.assertTrue(all(value != "" for row in rows for value in row.values()))

        with (processed / "model_ready_prices.csv").open(
            encoding="utf-8-sig", newline=""
        ) as source:
            model_rows = list(csv.DictReader(source))
        self.assertTrue(all(row["availability_status"] == "available" for row in model_rows))
        self.assertTrue(all(value != "NA" for row in model_rows for value in row.values()))
        self.assertTrue(all(value != "" for row in model_rows for value in row.values()))
        requested_series = {
            ("Dambulla", "retail"),
            ("Dambulla", "wholesale"),
            ("Pettah", "retail"),
            ("Pettah", "wholesale"),
        }
        for item in ("Big Onion (Imp)", "Potato (Imp)", "Dried Chilli (Imp)"):
            observed_series = {
                (row["market"], row["price_type"])
                for row in model_rows
                if row["item"] == item
            }
            self.assertEqual(observed_series, requested_series)
