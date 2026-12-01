"""
evaluate.py

This file has two parts:
  1. The metric functions: MAE, WAPE and interval coverage.
     train.py also uses them during rolling-window validation.
  2. The final test. It loads the saved models and checks them on the last
     16 days of data (31 July to 15 August 2017). This is done only once,
     after training is finished.

How to run (from the project folder, after train.py):
    python -m src.evaluate
"""

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import (
    TRAIN_FILE, TARGET, HISTORY_COLUMNS, TEST_CUTOFF,
    ENCODER_FILE, MODEL_FILE, LOWER_MODEL_FILE, UPPER_MODEL_FILE,
    load_sales_data, clean_sales_data, add_features, split_by_date,
    make_model_input, predict_with_intervals,
)


# ========== 1. Metric functions ==========

def mae(actual, predicted):
    """Mean Absolute Error: the average size of the error, in units sold."""
    return np.mean(np.abs(actual - predicted))


def wape(actual, predicted):
    """Weighted Absolute Percentage Error: total error as a % of total actual sales."""
    return np.sum(np.abs(actual - predicted)) / np.sum(actual) * 100


def interval_coverage(actual, lower, upper):
    """The % of actual values that fall inside the prediction interval."""
    inside = (actual >= lower) & (actual <= upper)
    return np.mean(inside) * 100


# ========== 2. Final test ==========

if __name__ == "__main__":
    # Load the encoder and the three models saved by train.py
    encoder = joblib.load(ENCODER_FILE)
    model = joblib.load(MODEL_FILE)
    lower_model = joblib.load(LOWER_MODEL_FILE)
    upper_model = joblib.load(UPPER_MODEL_FILE)

    # Build the features and keep only the 16-day test window
    data = add_features(clean_sales_data(load_sales_data(TRAIN_FILE)))
    data = data.dropna(subset=HISTORY_COLUMNS)
    _, test_part = split_by_date(data, TEST_CUTOFF)
    actual = test_part[TARGET].to_numpy()
    print("Test window:", test_part["date"].min().date(), "to", test_part["date"].max().date(),
          "|", len(test_part), "rows")

    # Baseline: average of the same weekday 3 and 4 weeks earlier
    baseline_prediction = ((test_part["lag_21"] + test_part["lag_28"]) / 2).to_numpy()

    # LightGBM prediction with an 80% interval
    model_input = make_model_input(test_part, encoder)
    prediction, lower, upper = predict_with_intervals(model_input, model, lower_model, upper_model)

    # Results table
    results = pd.DataFrame({
        "Model": ["Baseline", "LightGBM"],
        "MAE (units)": [mae(actual, baseline_prediction), mae(actual, prediction)],
        "WAPE (%)": [wape(actual, baseline_prediction), wape(actual, prediction)],
    })
    print("\nTest results:")
    print(results.round(2).to_string(index=False))

    improvement = (results["WAPE (%)"][0] - results["WAPE (%)"][1]) / results["WAPE (%)"][0] * 100
    print(f"\nLightGBM reduces WAPE by {improvement:.1f}% compared with the baseline.")
    print(f"Total units sold in the test window: {actual.sum():,.0f}")
    print(f"Total units of error, baseline: {np.abs(actual - baseline_prediction).sum():,.0f}")
    print(f"Total units of error, LightGBM: {np.abs(actual - prediction).sum():,.0f}")

    # How good are the prediction intervals?
    print("\n80% prediction interval:")
    print(f"Actual sales inside the interval: {interval_coverage(actual, lower, upper):.1f}% of rows")
    print(f"Average interval width: {np.mean(upper - lower):.1f} units")

    # A few example rows
    examples = test_part[["date", "store_nbr", "family", TARGET]].copy()
    examples["predicted"] = prediction.round(1)
    examples["lower_80"] = lower.round(1)
    examples["upper_80"] = upper.round(1)
    examples = examples[(examples["store_nbr"] == 1) & (examples["family"] == "BEVERAGES")]
    print("\nExample: store 1, BEVERAGES, first 5 test days")
    print(examples.head(5).to_string(index=False))
