"""
train.py

This file trains the models. It does three things:
  1. Rolling-window validation on 4 folds of 16 days each.
     It compares the baseline with LightGBM, and tries 3 values of
     num_leaves (a small tuning step). The best value has the lowest
     average WAPE over the 4 folds.
  2. Trains the final models on all days before the test window:
     one model for the forecast, and two models for the 80% interval.
  3. Saves the encoder and the models to the artifacts folder.

The test window (31 July to 15 August 2017) is NOT used here.
It is used only once, in evaluate.py.

How to run (from the project folder):
    python -m src.train
"""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from src.data_pipeline import (
    TRAIN_FILE, TARGET, CATEGORY_COLUMNS, HISTORY_COLUMNS,
    VALIDATION_CUTOFFS, TEST_CUTOFF,
    ENCODER_FILE, MODEL_FILE, LOWER_MODEL_FILE, UPPER_MODEL_FILE,
    load_sales_data, clean_sales_data, add_features, split_by_date, make_model_input,
)
from src.evaluate import mae, wape


# ========== Model settings ==========

NUMBER_OF_TREES = 300
LEARNING_RATE = 0.05

# num_leaves controls how detailed each tree can be. We try 3 values.
NUM_LEAVES_OPTIONS = [31, 63, 127]


def fit_encoder(train_rows):
    """Learn the codes for store and family from the TRAINING rows only."""
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(train_rows[CATEGORY_COLUMNS])
    return encoder


def train_lightgbm(model_input, target, num_leaves, quantile=None):
    """
    Train one LightGBM model.
    quantile=None: the normal forecast model.
    quantile=0.1 or 0.9: a model for the low or high end of the interval.
    """
    if quantile is None:
        model = lgb.LGBMRegressor(objective="regression", n_estimators=NUMBER_OF_TREES,
                                  learning_rate=LEARNING_RATE, num_leaves=num_leaves,
                                  random_state=42, verbose=-1)
    else:
        model = lgb.LGBMRegressor(objective="quantile", alpha=quantile,
                                  n_estimators=NUMBER_OF_TREES, learning_rate=LEARNING_RATE,
                                  num_leaves=num_leaves, random_state=42, verbose=-1)
    model.fit(model_input, target, categorical_feature=CATEGORY_COLUMNS)
    return model


if __name__ == "__main__":
    print("Loading data and building features...")
    data = add_features(clean_sales_data(load_sales_data(TRAIN_FILE)))

    # The first weeks of each series do not have 28 days of history yet, so we leave them out
    data = data.dropna(subset=HISTORY_COLUMNS)
    print("Rows with full history:", len(data))

    # ---------- Step 1: rolling-window validation ----------
    results = []
    for fold_number, cutoff in enumerate(VALIDATION_CUTOFFS, start=1):
        train_part, valid_part = split_by_date(data, cutoff)
        print(f"\nFold {fold_number}: train up to {train_part['date'].max().date()}, "
              f"validate {valid_part['date'].min().date()} to {valid_part['date'].max().date()}")

        # The encoder is fitted on the training part of this fold only
        encoder = fit_encoder(train_part)
        train_input = make_model_input(train_part, encoder)
        valid_input = make_model_input(valid_part, encoder)
        actual = valid_part[TARGET]

        # Baseline: average of the same weekday 3 and 4 weeks earlier
        baseline_prediction = (valid_part["lag_21"] + valid_part["lag_28"]) / 2
        results.append({"fold": fold_number, "model": "Baseline", "num_leaves": None,
                        "MAE": mae(actual, baseline_prediction),
                        "WAPE": wape(actual, baseline_prediction)})

        # LightGBM with each num_leaves value
        for num_leaves in NUM_LEAVES_OPTIONS:
            model = train_lightgbm(train_input, train_part[TARGET], num_leaves)
            prediction = np.clip(model.predict(valid_input), 0, None)
            results.append({"fold": fold_number, "model": f"LightGBM, num_leaves={num_leaves}",
                            "num_leaves": num_leaves,
                            "MAE": mae(actual, prediction), "WAPE": wape(actual, prediction)})
            print(f"  LightGBM num_leaves={num_leaves}: WAPE {results[-1]['WAPE']:.2f}%")

    results = pd.DataFrame(results)

    # Tables: WAPE and MAE for each model and fold, plus the average
    model_order = ["Baseline"] + [f"LightGBM, num_leaves={n}" for n in NUM_LEAVES_OPTIONS]
    wape_table = results.pivot(index="model", columns="fold", values="WAPE").loc[model_order]
    wape_table["average"] = wape_table.mean(axis=1)
    mae_table = results.pivot(index="model", columns="fold", values="MAE").loc[model_order]
    mae_table["average"] = mae_table.mean(axis=1)
    print("\nValidation WAPE (%) by fold:")
    print(wape_table.round(2).to_string())
    print("\nValidation MAE (units) by fold:")
    print(mae_table.round(1).to_string())

    # Choose the num_leaves value with the lowest average WAPE
    lightgbm_results = results[results["model"] != "Baseline"]
    best_num_leaves = int(lightgbm_results.groupby("num_leaves")["WAPE"].mean().idxmin())
    print("\nBest num_leaves:", best_num_leaves)

    # ---------- Step 2: train the final models ----------
    # Use every day before the test window. The test window itself is not touched.
    final_train_part = data[data["date"] < pd.Timestamp(TEST_CUTOFF)]
    print(f"\nTraining final models on data up to {final_train_part['date'].max().date()}...")

    encoder = fit_encoder(final_train_part)
    train_input = make_model_input(final_train_part, encoder)
    target = final_train_part[TARGET]

    model = train_lightgbm(train_input, target, best_num_leaves)
    lower_model = train_lightgbm(train_input, target, best_num_leaves, quantile=0.1)
    upper_model = train_lightgbm(train_input, target, best_num_leaves, quantile=0.9)

    # ---------- Step 3: save everything ----------
    joblib.dump(encoder, ENCODER_FILE)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(lower_model, LOWER_MODEL_FILE)
    joblib.dump(upper_model, UPPER_MODEL_FILE)
    print("Saved:", ENCODER_FILE, MODEL_FILE, LOWER_MODEL_FILE, UPPER_MODEL_FILE)
