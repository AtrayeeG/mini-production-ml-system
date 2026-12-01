"""
app.py

The batch scoring script. It:
  1. loads the saved encoder and models once,
  2. reads an input file of future rows,
  3. checks every row and rejects bad rows with a clear reason,
  4. builds the features from the recent sales history,
  5. predicts sales with an 80% interval,
  6. writes the predictions with the record id of each row.

If the models cannot be loaded or fail, the script does not crash.
It falls back to the baseline rule and says so in the log and in the output.

How to run (from the project folder):
    python -m serving.app --input data/test.csv --output data/predictions.csv

Input columns:  id, date, store_nbr, family, onpromotion
Output columns: id, date, store_nbr, family, predicted_sales, lower_80, upper_80, method
"""

import argparse
import logging
import sys
import time

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.data_pipeline import (
    TRAIN_FILE, HORIZON, HISTORY_COLUMNS,
    ENCODER_FILE, MODEL_FILE, LOWER_MODEL_FILE, UPPER_MODEL_FILE,
    load_sales_data, clean_sales_data, add_features,
    make_model_input, predict_with_intervals,
)
from serving.schemas import SalesInputRow

INPUT_COLUMNS = ["id", "date", "store_nbr", "family", "onpromotion"]

# The features look back at most 43 days (a 28-day average that ends 16 days earlier).
# Keeping only the last 60 days of history is enough, and much faster.
HISTORY_DAYS = 60

logger = logging.getLogger("batch_scoring")


def load_artifacts():
    """Load the encoder and the three models. Returns None if they cannot be loaded."""
    try:
        artifacts = {
            "encoder": joblib.load(ENCODER_FILE),
            "model": joblib.load(MODEL_FILE),
            "lower_model": joblib.load(LOWER_MODEL_FILE),
            "upper_model": joblib.load(UPPER_MODEL_FILE),
        }
        logger.info("Loaded the encoder and models from the artifacts folder")
        return artifacts
    except Exception as error:
        logger.error("Could not load the models (%s). The baseline rule will be used.", error)
        return None


def load_history(path):
    """Load the sales history, clean it, and keep only the recent days the features need."""
    history = clean_sales_data(load_sales_data(path))
    last_day = history["date"].max()
    history = history[history["date"] > last_day - pd.Timedelta(days=HISTORY_DAYS)]
    return history


def validate_rows(input_rows, last_history_day):
    """
    Check every input row. Returns two tables: valid rows and rejected rows.
    Each rejected row gets an 'error' column that explains the problem.
    """
    # Check 1: each value must follow the rules in schemas.py
    valid_rows = []
    rejected_rows = []
    for record in input_rows.to_dict(orient="records"):
        try:
            row = SalesInputRow(**record)
            valid_rows.append(row.model_dump())
        except ValidationError as error:
            problem = error.errors()[0]
            rejected_rows.append({**record, "error": f"{problem['loc'][0]}: {problem['msg']}"})

    valid = pd.DataFrame(valid_rows, columns=INPUT_COLUMNS)
    valid["date"] = pd.to_datetime(valid["date"])

    # Check 2: the date must be within the 16 days after the last known sales day,
    # and rows must not be repeated
    valid["error"] = ""
    days_ahead = (valid["date"] - last_history_day).dt.days
    valid.loc[days_ahead < 1, "error"] = "date must be after the last day of sales history"
    valid.loc[days_ahead > HORIZON, "error"] = f"date is more than {HORIZON} days after the last day of sales history"
    valid.loc[valid.duplicated(subset="id"), "error"] = "duplicate id"
    valid.loc[valid.duplicated(subset=["store_nbr", "family", "date"]), "error"] = "duplicate store, family and date"

    failed_check_2 = valid[valid["error"] != ""].copy()
    failed_check_2["date"] = failed_check_2["date"].dt.strftime("%Y-%m-%d")
    rejected = pd.concat([pd.DataFrame(rejected_rows), failed_check_2], ignore_index=True)
    valid = valid[valid["error"] == ""].drop(columns="error")
    return valid, rejected


def score_batch(input_rows, history, artifacts):
    """
    Validate the input rows, build their features and predict.
    Returns two tables: predictions and rejected rows.
    """
    step_start = time.perf_counter()
    valid, rejected = validate_rows(input_rows, history["date"].max())
    validation_seconds = time.perf_counter() - step_start
    if len(rejected) > 0:
        logger.warning("%d rows were rejected", len(rejected))
    if len(valid) == 0:
        return pd.DataFrame(), rejected

    # Add the new rows after the history. Their sales are not known yet.
    new_rows = valid.copy()
    new_rows["sales"] = np.nan
    new_rows["is_new_row"] = True
    combined = pd.concat([history.assign(is_new_row=False), new_rows], ignore_index=True)

    # Build features with exactly the same code that was used for training
    step_start = time.perf_counter()
    features = add_features(combined)
    features = features[features["is_new_row"] == True]

    # Put the rows back in the same order as the input file
    features = valid[["id"]].merge(features, on="id", how="left")
    feature_seconds = time.perf_counter() - step_start

    # Rows for a store or family with no sales history at all
    no_history = features[HISTORY_COLUMNS].isna().all(axis=1).to_numpy()
    if no_history.sum() > 0:
        logger.warning("%d rows have no sales history, so their forecasts are less reliable",
                       no_history.sum())

    # Main path: LightGBM. Fallback path: the baseline rule.
    step_start = time.perf_counter()
    use_model = artifacts is not None
    if use_model:
        try:
            model_input = make_model_input(features, artifacts["encoder"])
            prediction, lower, upper = predict_with_intervals(
                model_input, artifacts["model"], artifacts["lower_model"], artifacts["upper_model"])
            method = np.where(no_history, "model_no_history", "model")
        except Exception as error:
            logger.error("Model scoring failed (%s). Using the baseline rule instead.", error)
            use_model = False

    if not use_model:
        # Baseline rule: average of the same weekday 3 and 4 weeks earlier (0 if unknown)
        prediction = ((features["lag_21"] + features["lag_28"]) / 2).fillna(0).to_numpy()
        lower = np.full(len(features), np.nan)
        upper = np.full(len(features), np.nan)
        method = np.full(len(features), "baseline_fallback")
    prediction_seconds = time.perf_counter() - step_start

    logger.info("Step times: checking rows %.2f s, building features %.2f s, predicting %.2f s",
                validation_seconds, feature_seconds, prediction_seconds)

    predictions = pd.DataFrame({
        "id": features["id"],
        "date": features["date"],
        "store_nbr": features["store_nbr"],
        "family": features["family"],
        "predicted_sales": np.round(prediction, 2),
        "lower_80": np.round(lower, 2),
        "upper_80": np.round(upper, 2),
        "method": method,
    })

    # Safety check: exactly one prediction for every valid input row
    assert len(predictions) == len(valid)
    return predictions, rejected


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Batch sales forecasting for Favorita stores")
    parser.add_argument("--input", required=True,
                        help="CSV file with columns id, date, store_nbr, family, onpromotion")
    parser.add_argument("--output", required=True, help="Where to write the predictions CSV")
    parser.add_argument("--history", default=TRAIN_FILE,
                        help="CSV file with past sales (default: data/train.csv)")
    args = parser.parse_args()

    start_time = time.perf_counter()
    artifacts = load_artifacts()

    try:
        history = load_history(args.history)
    except Exception as error:
        logger.error("Could not read the sales history file %s (%s)", args.history, error)
        sys.exit(1)
    logger.info("Sales history loaded. Last day with sales: %s", history["date"].max().date())

    try:
        # Read every value as text, so that schemas.py does all the checking
        input_rows = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    except Exception as error:
        logger.error("Could not read the input file %s (%s)", args.input, error)
        sys.exit(1)

    missing_columns = [column for column in INPUT_COLUMNS if column not in input_rows.columns]
    if missing_columns:
        logger.error("The input file is missing these columns: %s", missing_columns)
        sys.exit(1)
    logger.info("Read %d rows from %s", len(input_rows), args.input)

    scoring_start = time.perf_counter()
    predictions, rejected = score_batch(input_rows, history, artifacts)
    scoring_seconds = time.perf_counter() - scoring_start

    predictions.to_csv(args.output, index=False)
    logger.info("Wrote %d predictions to %s", len(predictions), args.output)
    if len(rejected) > 0:
        rejected_file = args.output.replace(".csv", "_rejected.csv")
        rejected.to_csv(rejected_file, index=False)
        logger.warning("Rejected rows and their reasons were written to %s", rejected_file)

    logger.info("Scoring took %.2f seconds (%.0f records per second)",
                scoring_seconds, len(input_rows) / scoring_seconds)
    logger.info("Total run time: %.2f seconds", time.perf_counter() - start_time)


if __name__ == "__main__":
    main()
