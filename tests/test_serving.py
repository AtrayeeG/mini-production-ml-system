"""
test_serving.py

Basic automatic checks for the input and output rules (schemas) and for
the batch scoring.

How to run (from the project folder):
    python -m pytest tests -v

The schema tests always run. The scoring tests need data/train.csv,
data/test.csv and the trained models in artifacts/. If any of these
are missing, those tests are skipped.
"""

import os

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.data_pipeline import (
    TRAIN_FILE, TEST_CUTOFF, HISTORY_COLUMNS, MODEL_FILE,
    load_sales_data, clean_sales_data, add_features, split_by_date,
    make_model_input, predict_with_intervals,
)
from serving.app import load_artifacts, load_history, score_batch
from serving.schemas import SalesInputRow, PredictionRow

TEST_FILE = "data/test.csv"

# A correct input row. Values are text, as they are when read from a CSV file.
GOOD_ROW = {"id": "1", "date": "2017-08-16", "store_nbr": "1",
            "family": "BEVERAGES", "onpromotion": "24"}


# ========== 1. Schema tests ==========

def test_good_row_is_accepted():
    row = SalesInputRow(**GOOD_ROW)
    assert row.store_nbr == 1
    assert row.onpromotion == 24


# The test below runs once for each bad value in this list
BAD_VALUES = [
    ("onpromotion", "-3"),      # negative number
    ("onpromotion", "100000"),  # far too large
    ("onpromotion", ""),        # missing value
    ("store_nbr", "abc"),       # text instead of a number
    ("date", "2017-13-45"),     # impossible date
    ("family", ""),             # empty text
]


@pytest.mark.parametrize("column, bad_value", BAD_VALUES)
def test_bad_value_is_rejected(column, bad_value):
    row = dict(GOOD_ROW)
    row[column] = bad_value
    with pytest.raises(ValidationError):
        SalesInputRow(**row)


def test_output_schema_rejects_negative_sales():
    with pytest.raises(ValidationError):
        PredictionRow(id=1, date="2017-08-16", store_nbr=1, family="BEVERAGES",
                      predicted_sales=-5, lower_80=0, upper_80=1, method="model")


# ========== 2. Batch scoring tests ==========

files_are_ready = (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)
                   and os.path.exists(MODEL_FILE))
needs_data = pytest.mark.skipif(not files_are_ready,
                                reason="needs data/train.csv, data/test.csv and trained models")


# Fixtures: loaded once and shared by all the tests below
@pytest.fixture(scope="module")
def history():
    return load_history(TRAIN_FILE)


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts()


@needs_data
def test_every_row_gets_one_valid_prediction(history, artifacts):
    rows = pd.read_csv(TEST_FILE, dtype=str, keep_default_na=False).head(2000)
    predictions, rejected = score_batch(rows, history, artifacts)

    assert len(rejected) == 0
    # Same ids, in the same order as the input
    assert list(predictions["id"]) == list(rows["id"].astype(int))
    # No negative sales, and lower <= prediction <= upper on every row
    assert (predictions["predicted_sales"] >= 0).all()
    assert (predictions["lower_80"] <= predictions["predicted_sales"]).all()
    assert (predictions["predicted_sales"] <= predictions["upper_80"]).all()
    # Every output row follows the output schema
    for record in predictions.to_dict(orient="records"):
        PredictionRow(**record)


@needs_data
def test_bad_rows_are_rejected_and_good_rows_still_scored(history, artifacts):
    rows = pd.DataFrame([
        GOOD_ROW,
        dict(GOOD_ROW, id="2", onpromotion="-3"),   # bad value
        dict(GOOD_ROW, id="3", date="2017-08-10"),  # date inside the sales history
        dict(GOOD_ROW, id="4", date="2017-09-10"),  # more than 16 days ahead
        dict(GOOD_ROW, id="1", date="2017-08-17"),  # duplicate id
    ])
    predictions, rejected = score_batch(rows, history, artifacts)

    assert list(predictions["id"]) == [1]
    assert len(rejected) == 4
    assert (rejected["error"].str.len() > 0).all()


@needs_data
def test_unseen_store_is_scored_and_flagged(history, artifacts):
    rows = pd.DataFrame([dict(GOOD_ROW, store_nbr="99")])
    predictions, rejected = score_batch(rows, history, artifacts)
    assert predictions["method"].iloc[0] == "model_no_history"


@needs_data
def test_baseline_fallback_when_model_fails(history, artifacts):
    broken_artifacts = dict(artifacts)
    broken_artifacts["model"] = "not a model"
    predictions, rejected = score_batch(pd.DataFrame([GOOD_ROW]), history, broken_artifacts)
    assert predictions["method"].iloc[0] == "baseline_fallback"
    assert predictions["predicted_sales"].iloc[0] >= 0


@needs_data
def test_no_future_sales_leak_into_features():
    """Hiding every sale from the test window onwards must not change the test-window features."""
    clean_sales = clean_sales_data(load_sales_data(TRAIN_FILE))
    hidden_sales = clean_sales.copy()
    hidden_sales.loc[hidden_sales["date"] >= TEST_CUTOFF, "sales"] = np.nan

    normal_features = add_features(clean_sales)
    hidden_features = add_features(hidden_sales)

    normal_test = normal_features[normal_features["date"] >= TEST_CUTOFF][HISTORY_COLUMNS]
    hidden_test = hidden_features[hidden_features["date"] >= TEST_CUTOFF][HISTORY_COLUMNS]
    pd.testing.assert_frame_equal(normal_test, hidden_test)


@needs_data
def test_batch_scoring_matches_offline_evaluation(artifacts, tmp_path):
    """app.py must give the same predictions as evaluate.py on the test window."""
    # Batch scoring path: history before the test window, test rows without sales
    raw = pd.read_csv(TRAIN_FILE, dtype=str, keep_default_na=False)
    history_file = tmp_path / "history_before_test.csv"
    raw[raw["date"] < TEST_CUTOFF].to_csv(history_file, index=False)
    test_rows = raw[raw["date"] >= TEST_CUTOFF][["id", "date", "store_nbr", "family", "onpromotion"]]
    served, rejected = score_batch(test_rows, load_history(history_file), artifacts)

    # Offline evaluation path (the same steps as evaluate.py)
    data = add_features(clean_sales_data(load_sales_data(TRAIN_FILE))).dropna(subset=HISTORY_COLUMNS)
    _, test_part = split_by_date(data, TEST_CUTOFF)
    offline_prediction, _, _ = predict_with_intervals(
        make_model_input(test_part, artifacts["encoder"]),
        artifacts["model"], artifacts["lower_model"], artifacts["upper_model"])
    offline = pd.DataFrame({"id": test_part["id"].astype(int),
                            "offline_prediction": offline_prediction.round(2)})

    both = served.merge(offline, on="id")
    assert len(both) == len(test_rows)
    assert np.allclose(both["predicted_sales"], both["offline_prediction"])
