"""Tune, evaluate, and save the CBSL monthly food-price model."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from monthly_price_model import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    MODEL_DIR,
    SERIES_COLUMNS,
    build_features,
    calculate_direction_metrics,
    calculate_regression_metrics,
    load_observations,
    make_linear_regression_pipeline,
)


METRICS_PATH = MODEL_DIR / "evaluation.json"
PREDICTIONS_PATH = MODEL_DIR / "holdout_predictions.csv"
MODEL_PATH = MODEL_DIR / "catboost_monthly_price.cbm"
PICKLE_MODEL_PATH = MODEL_DIR / "catboost_monthly_price.pkl"
LINEAR_BASELINE_PATH = MODEL_DIR / "linear_regression_baseline.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"
VALIDATION_START = pd.Timestamp("2026-01-25")
VALIDATION_END = pd.Timestamp("2026-03-25")
TEST_START = pd.Timestamp("2026-07-25")
TEST_END = pd.Timestamp("2026-12-25")
FINAL_TRAIN_END = pd.Timestamp("2026-06-25")


def fit_candidate(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    depth: int,
    iterations: int,
    learning_rate: float,
) -> tuple[CatBoostRegressor, float]:
    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        depth=depth,
        iterations=iterations,
        learning_rate=learning_rate,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    model.fit(
        train[FEATURE_COLUMNS],
        train["target_price"],
        cat_features=CATEGORICAL_COLUMNS,
        eval_set=(validation[FEATURE_COLUMNS], validation["target_price"]),
        early_stopping_rounds=40,
        verbose=False,
    )
    predictions = model.predict(validation[FEATURE_COLUMNS])
    validation_metrics = calculate_regression_metrics(
        validation["target_price"],
        predictions,
    )
    return model, float(validation_metrics["mae_rs_per_kg"])


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    features = build_features(load_observations())

    tuning_train = features.loc[features["scheduled_date"] < VALIDATION_START]
    validation = features.loc[
        features["scheduled_date"].between(VALIDATION_START, VALIDATION_END)
    ]
    test = features.loc[features["scheduled_date"].between(TEST_START, TEST_END)].copy()
    final_train = features.loc[features["scheduled_date"] <= FINAL_TRAIN_END]

    if tuning_train.empty or validation.empty or test.empty or final_train.empty:
        raise ValueError("The chronological train/validation/test periods must all contain rows.")

    candidates = []
    for depth in (3, 5):
        for iterations in (250, 500):
            candidate, validation_mae = fit_candidate(
                tuning_train,
                validation,
                depth=depth,
                iterations=iterations,
                learning_rate=0.04,
            )
            candidates.append(
                {
                    "depth": depth,
                    "iterations": iterations,
                    "learning_rate": 0.04,
                    "validation_mae_rs_per_kg": validation_mae,
                    "best_iteration": int(candidate.best_iteration_),
                }
            )

    selected = min(candidates, key=lambda row: row["validation_mae_rs_per_kg"])
    evaluation_model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        depth=selected["depth"],
        iterations=max(selected["best_iteration"], 1),
        learning_rate=selected["learning_rate"],
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    evaluation_model.fit(
        final_train[FEATURE_COLUMNS],
        final_train["target_price"],
        cat_features=CATEGORICAL_COLUMNS,
        verbose=False,
    )
    test["catboost_prediction"] = evaluation_model.predict(test[FEATURE_COLUMNS])
    test["persistence_prediction"] = test["lag_1"]

    linear_evaluation_model = make_linear_regression_pipeline()
    linear_evaluation_model.fit(
        final_train[FEATURE_COLUMNS],
        final_train["target_price"],
    )
    test["linear_regression_prediction"] = linear_evaluation_model.predict(
        test[FEATURE_COLUMNS]
    )

    metric_predictions = {
        "persistence_baseline": "persistence_prediction",
        "linear_regression_baseline": "linear_regression_prediction",
        "catboost": "catboost_prediction",
    }
    test_metrics = {}
    for model_name, prediction_column in metric_predictions.items():
        test_metrics[model_name] = {
            **calculate_regression_metrics(
                test["target_price"],
                test[prediction_column],
                naive_predictions=test["persistence_prediction"],
            ),
            **calculate_direction_metrics(
                test["target_price"],
                test[prediction_column],
                test["lag_1"],
            ),
        }
    test.to_csv(PREDICTIONS_PATH, index=False)

    final_model = CatBoostRegressor(
        loss_function="MAE",
        depth=selected["depth"],
        iterations=max(selected["best_iteration"], 1),
        learning_rate=selected["learning_rate"],
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=2,
    )
    final_model.fit(
        features[FEATURE_COLUMNS],
        features["target_price"],
        cat_features=CATEGORICAL_COLUMNS,
        verbose=False,
    )
    final_model.save_model(MODEL_PATH)
    with PICKLE_MODEL_PATH.open("wb") as file:
        pickle.dump(final_model, file, protocol=pickle.HIGHEST_PROTOCOL)

    final_linear_baseline = make_linear_regression_pipeline()
    final_linear_baseline.fit(features[FEATURE_COLUMNS], features["target_price"])
    with LINEAR_BASELINE_PATH.open("wb") as file:
        pickle.dump(final_linear_baseline, file, protocol=pickle.HIGHEST_PROTOCOL)

    with PICKLE_MODEL_PATH.open("rb") as file:
        pickled_model = pickle.load(file)
    pickle_predictions = pickled_model.predict(features[FEATURE_COLUMNS])
    final_model_predictions = final_model.predict(features[FEATURE_COLUMNS])
    if not np.allclose(pickle_predictions, final_model_predictions):
        raise RuntimeError("The pickled CatBoost model does not reproduce its predictions.")

    summary = {
        "target": "CBSL reported price in the next consecutive monthly sample (Rs./kg)",
        "dataset_period": {
            "first_observation": str(features["scheduled_date"].min().date()),
            "last_observation": str(features["scheduled_date"].max().date()),
            "usable_supervised_rows": int(len(features)),
            "items": sorted(features["item"].unique().tolist()),
            "series_count": int(features.groupby(["item", "market", "price_type"]).ngroups),
        },
        "validation_period": {
            "start": str(VALIDATION_START.date()),
            "end": str(VALIDATION_END.date()),
            "training_rows": int(len(tuning_train)),
            "rows": int(len(validation)),
            "selection": "lowest CatBoost MAE over the validation slice",
        },
        "final_fit_period": {
            "end": str(FINAL_TRAIN_END.date()),
            "rows": int(len(final_train)),
        },
        "test_period": {
            "start": str(TEST_START.date()),
            "end": str(TEST_END.date()),
            "rows": int(len(test)),
            "protocol": "rolling one-month-ahead predictions using the preceding month's observed price",
        },
        "direction_metrics": {
            "positive_class": "price increase",
            "reference": "previous consecutive month's observed price",
            "unchanged_actual_or_prediction": "classified as non-increase",
            "aggregation": "pooled across holdout rows",
        },
        "selected_hyperparameters": selected,
        "test_metrics": test_metrics,
        "saved_models": {
            "catboost_native": str(MODEL_PATH.relative_to(MODEL_DIR.parent)),
            "catboost_pickle": str(PICKLE_MODEL_PATH.relative_to(MODEL_DIR.parent)),
            "linear_regression_baseline_pickle": str(
                LINEAR_BASELINE_PATH.relative_to(MODEL_DIR.parent)
            ),
        },
        "features": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_COLUMNS,
        "limitations": [
            "Fish is outside the selected scope because CBSL does not publish it for Dambulla/Pettah.",
            "The 25 September 2025 source PDF is image-only, so those rows are missing.",
            "Monthly samples are sparse and the test metrics do not establish reliable future performance.",
        ],
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    METADATA_PATH.write_text(
        json.dumps(
            {
                "feature_columns": FEATURE_COLUMNS,
                "categorical_columns": CATEGORICAL_COLUMNS,
                "last_training_scheduled_date": str(features["scheduled_date"].max().date()),
                "selected_hyperparameters": selected,
                "pickle_model": str(PICKLE_MODEL_PATH.relative_to(MODEL_DIR.parent)),
                "linear_regression_baseline_pickle": str(
                    LINEAR_BASELINE_PATH.relative_to(MODEL_DIR.parent)
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
