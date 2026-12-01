"""
data_pipeline.py

This file prepares the Favorita sales data. It does four things:
  1. Loads the data.
  2. Cleans it.
  3. Builds lag and trend features.
  4. Splits the data by date (the data is never shuffled).

It also has two small helpers that turn features into model input and
make predictions with an interval.

train.py, evaluate.py and serving/app.py all import the functions below. This makes
sure that training, evaluation and batch scoring always work in exactly the same way.

How to run (from the project folder):
    python -m src.data_pipeline
"""

import numpy as np
import pandas as pd


# ========== Settings ==========

TRAIN_FILE = "data/train.csv"

# Where the trained encoder and models are saved
ENCODER_FILE = "artifacts/encoder.joblib"
MODEL_FILE = "artifacts/model.joblib"
LOWER_MODEL_FILE = "artifacts/model_lower.joblib"
UPPER_MODEL_FILE = "artifacts/model_upper.joblib"

# We forecast 16 days ahead. So every feature must use sales that are
# at least 16 days old, because newer sales would not be known yet.
HORIZON = 16

# The column we want to predict
TARGET = "sales"

# These two columns together identify one sales series
SERIES_COLUMNS = ["store_nbr", "family"]

# ID columns that the encoder in train.py turns into numbers
CATEGORY_COLUMNS = ["store_nbr", "family"]

# Past sales features (lag and trend features)
HISTORY_COLUMNS = ["lag_16", "lag_21", "lag_28", "rolling_mean_7", "rolling_mean_28", "sales_trend"]

# All inputs given to the model
FEATURE_COLUMNS = CATEGORY_COLUMNS + ["onpromotion", "day_of_week", "month"] + HISTORY_COLUMNS

# First day of each 16-day validation window (rolling-window validation)
VALIDATION_CUTOFFS = ["2017-05-28", "2017-06-13", "2017-06-29", "2017-07-15"]

# First day of the final 16-day test window. It is used only once, at the end.
TEST_CUTOFF = "2017-07-31"


# ========== 1. Load ==========

def load_sales_data(path):
    """Read the sales file and turn the date column into real dates."""
    sales = pd.read_csv(path, parse_dates=["date"])
    return sales


# ========== 2. Clean ==========

def clean_sales_data(sales):
    """Fill in the missing Christmas days and remove days before a store opened."""

    # The shops are closed on 25 December, so those dates have no rows at all.
    # We add them back with 0 sales, so every series has one row for every day.
    all_days = pd.date_range(sales["date"].min(), sales["date"].max(), freq="D")
    missing_days = all_days.difference(sales["date"].unique())

    series_list = sales[SERIES_COLUMNS].drop_duplicates()
    missing_rows = series_list.merge(pd.DataFrame({"date": missing_days}), how="cross")
    missing_rows["sales"] = 0.0
    missing_rows["onpromotion"] = 0
    missing_rows["id"] = -1  # these rows did not exist in the original file

    sales = pd.concat([sales, missing_rows], ignore_index=True)

    # Some stores opened after January 2013. Before opening, they show 0 sales,
    # which is not real demand. We keep each store's rows from its first sale onwards.
    first_sale_date = sales[sales["sales"] > 0].groupby("store_nbr")["date"].min()
    store_opening_date = sales["store_nbr"].map(first_sale_date)
    sales = sales[sales["date"] >= store_opening_date]

    # Keep the data in time order inside each series
    sales = sales.sort_values(SERIES_COLUMNS + ["date"]).reset_index(drop=True)
    return sales


# ========== 3. Features ==========

def add_features(data):
    """
    Add calendar, lag and trend features.

    Rule: every sales-based feature uses sales from at least 16 days before
    the day we predict. Rows with unknown sales (future rows) can be included.
    They get features from the known past only.
    """
    # Put each series in date order, so the rolling averages below are correct
    data = data.sort_values(SERIES_COLUMNS + ["date"]).reset_index(drop=True)

    # Calendar features
    data["day_of_week"] = data["date"].dt.dayofweek  # 0 = Monday, 6 = Sunday
    data["month"] = data["date"].dt.month

    # Average sales over the last 7 and 28 days, ending on each day.
    # These are only helper columns. Below, they are moved 16 days forward.
    sales_by_series = data.groupby(SERIES_COLUMNS)["sales"]
    data["mean_7_until_today"] = sales_by_series.transform(lambda s: s.rolling(7).mean())
    data["mean_28_until_today"] = sales_by_series.transform(lambda s: s.rolling(28).mean())

    # Lag features: sales from exactly 16, 21 and 28 days earlier.
    # We copy the sales table, move its dates forward, and join it back.
    # Example: sales on 15 July become "lag_16" for 31 July.
    for lag in [16, 21, 28]:
        lag_table = data[SERIES_COLUMNS + ["date", "sales"]].copy()
        lag_table["date"] = lag_table["date"] + pd.Timedelta(days=lag)
        lag_table = lag_table.rename(columns={"sales": "lag_" + str(lag)})
        data = data.merge(lag_table, on=SERIES_COLUMNS + ["date"], how="left")

    # Trend features: the averages that end 16 days before the predicted day.
    # Example: for 31 July, rolling_mean_7 is the average of 9 to 15 July.
    rolling_table = data[SERIES_COLUMNS + ["date", "mean_7_until_today", "mean_28_until_today"]].copy()
    rolling_table["date"] = rolling_table["date"] + pd.Timedelta(days=HORIZON)
    rolling_table = rolling_table.rename(columns={
        "mean_7_until_today": "rolling_mean_7",
        "mean_28_until_today": "rolling_mean_28",
    })
    data = data.merge(rolling_table, on=SERIES_COLUMNS + ["date"], how="left")

    # Positive value: recent sales are above the longer average, so sales are rising
    data["sales_trend"] = data["rolling_mean_7"] - data["rolling_mean_28"]

    data = data.drop(columns=["mean_7_until_today", "mean_28_until_today"])
    return data


# ========== 4. Time-based split ==========

def split_by_date(data, cutoff_date):
    """
    Training part: every row before the cut-off date.
    Validation part: the 16 days starting on the cut-off date.
    No shuffling, so the model never trains on days after the ones it is tested on.
    """
    cutoff = pd.Timestamp(cutoff_date)
    last_day = cutoff + pd.Timedelta(days=HORIZON - 1)

    train_part = data[data["date"] < cutoff]
    valid_part = data[(data["date"] >= cutoff) & (data["date"] <= last_day)]

    # Safety check: all training days must come before all validation days
    assert train_part["date"].max() < valid_part["date"].min()
    return train_part, valid_part


# ========== 5. Shared helpers for training, evaluation and scoring ==========

def make_model_input(data, encoder):
    """
    Return the feature table that the model needs.
    The encoder turns store numbers and family names into number codes.
    A store or family that was not in the training data gets the code -1.
    """
    model_input = data[FEATURE_COLUMNS].copy()
    model_input[CATEGORY_COLUMNS] = encoder.transform(data[CATEGORY_COLUMNS]).astype(int)
    return model_input


def predict_with_intervals(model_input, model, lower_model, upper_model):
    """Predict sales, plus a low and a high value (80% prediction interval)."""
    # Sales can never be negative
    prediction = np.clip(model.predict(model_input), 0, None)
    lower = np.clip(lower_model.predict(model_input), 0, None)
    upper = np.clip(upper_model.predict(model_input), 0, None)

    # The three models are trained separately, so make sure that
    # lower <= prediction <= upper on every row
    lower = np.minimum(lower, prediction)
    upper = np.maximum(upper, prediction)
    return prediction, lower, upper


# ========== Run this file on its own to check the data ==========

if __name__ == "__main__":
    sales = load_sales_data(TRAIN_FILE)

    print("=== 1. Raw data ===")
    print("Rows and columns:", sales.shape)
    print("Column types:")
    print(sales.dtypes.to_string())
    print("Date range:", sales["date"].min().date(), "to", sales["date"].max().date())
    print("Stores:", sales["store_nbr"].nunique(), "| Product families:", sales["family"].nunique())
    print("Missing values in each column:")
    print(sales.isna().sum().to_string())
    all_days = pd.date_range(sales["date"].min(), sales["date"].max(), freq="D")
    missing_days = all_days.difference(sales["date"].unique())
    print("Calendar days with no rows:", [str(day.date()) for day in missing_days])
    print("Rows with zero sales:", round((sales["sales"] == 0).mean() * 100, 1), "%")

    print("\n=== 2. After cleaning ===")
    clean_sales = clean_sales_data(sales)
    print("Rows:", len(clean_sales))

    print("\n=== 3. After adding features ===")
    data = add_features(clean_sales)
    example = data[(data["store_nbr"] == 1) & (data["family"] == "BEVERAGES")
                   & (data["date"] == "2017-07-31")]
    print("Example row (store 1, BEVERAGES, 31 July 2017):")
    print(example[["date"] + FEATURE_COLUMNS + [TARGET]].T.to_string())
    no_history = data[HISTORY_COLUMNS].isna().any(axis=1)
    print("Rows without full sales history (first weeks of each series):", no_history.sum())

    print("\n=== 4. Time-based splits (16 days each) ===")
    for number, cutoff in enumerate(VALIDATION_CUTOFFS, start=1):
        train_part, valid_part = split_by_date(data, cutoff)
        print(f"Fold {number}: train up to {train_part['date'].max().date()}, "
              f"validate {valid_part['date'].min().date()} to {valid_part['date'].max().date()} "
              f"({len(valid_part)} rows)")
    train_part, test_part = split_by_date(data, TEST_CUTOFF)
    print(f"Test:   train up to {train_part['date'].max().date()}, "
          f"test {test_part['date'].min().date()} to {test_part['date'].max().date()} "
          f"({len(test_part)} rows)")
