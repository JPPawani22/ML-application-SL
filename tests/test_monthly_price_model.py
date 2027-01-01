import csv
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from scripts.monthly_price_model import (
    build_features,
    calculate_direction_metrics,
    calculate_regression_metrics,
    make_linear_regression_pipeline,
    make_prediction_input,
    next_month,
)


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

    def test_linear_regression_baseline_fits_and_predicts_mixed_features(self) -> None:
        rows = pd.DataFrame(
            [
                ["Beans", "Dambulla", "retail", 1, 100],
                ["Carrot", "Pettah", "wholesale", 2, 200],
                ["Beans", "Pettah", "retail", 3, 110],
            ],
            columns=["item", "market", "price_type", "target_month", "lag_1"],
        )
        pipeline = make_linear_regression_pipeline()
        pipeline.fit(rows, pd.Series([105, 205, 115]))

        result = pipeline.predict(rows.iloc[:1])

        self.assertEqual(result.shape, (1,))
        self.assertTrue(pd.notna(result[0]))

    def test_regression_metrics_include_core_error_fit_and_baseline_scores(self) -> None:
        metrics = calculate_regression_metrics(
            actual=[100, 200],
            predicted=[110, 180],
            naive_predictions=[90, 190],
        )

        self.assertEqual(
            set(metrics),
            {
                "mae_rs_per_kg",
                "rmse_rs_per_kg",
                "r2",
                "mape_pct",
                "theils_u2_vs_persistence",
            },
        )
        self.assertAlmostEqual(metrics["mae_rs_per_kg"], 15)
        self.assertAlmostEqual(metrics["rmse_rs_per_kg"], (250**0.5))
        self.assertAlmostEqual(metrics["mape_pct"], 10)
        self.assertAlmostEqual(metrics["theils_u2_vs_persistence"], (250**0.5) / 10)
        self.assertIsNotNone(metrics["r2"])

    def test_regression_metrics_reject_mismatched_or_nonfinite_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal length"):
            calculate_regression_metrics([10, 20], [10])
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_regression_metrics([10], [float("nan")])

    def test_direction_metrics_score_price_increases_and_handle_undefined_scores(self) -> None:
        metrics = calculate_direction_metrics(
            actual=[110, 90, 100, 120],
            predicted=[115, 95, 105, 110],
            reference_prices=[100, 100, 100, 100],
        )

        self.assertAlmostEqual(metrics["up_precision"], 2 / 3)
        self.assertEqual(metrics["up_recall"], 1.0)
        self.assertAlmostEqual(metrics["up_f1"], 0.8)
        self.assertEqual(
            calculate_direction_metrics([90], [80], [100]),
            {"up_precision": None, "up_recall": None, "up_f1": None},
        )

    def test_selected_staples_are_present_and_unsupported_rice_wholesale_stays_missing(self) -> None:
        processed = Path(__file__).resolve().parents[1] / "data" / "processed"
        with (processed / "monthly_prices.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))

        expected_dates = {
            f"{year}-{month:02d}-25"
            for year in range(2024, 2027)
            for month in range(1, 13)
        }
        self.assertEqual(len(rows), 36 * 8 * 2 * 2)
        self.assertEqual({row["scheduled_date"] for row in rows}, expected_dates)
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
