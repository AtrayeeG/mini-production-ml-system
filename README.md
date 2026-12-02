# Retail Demand Forecasting: a Mini Production ML System

Machine Learning Model Engineering assignment, BITS Pilani (Option C: Retail Demand / Sales Forecasting).
Student: Atrayee Ghosh (2025em1200070).

This project forecasts **daily unit sales for each store and product family** of Corporación Favorita,
a grocery chain in Ecuador, for the **next 16 days**. It runs as a **batch job**: a script reads a file of
future rows and writes a forecast with an **80% prediction interval** for every row.

- Data: 54 stores × 33 product families = 1,782 daily sales series, from 1 Jan 2013 to 15 Aug 2017.
- Baseline: the average of the same weekday 3 and 4 weeks earlier.
- Model: LightGBM, using lag, trend, calendar and promotion features.
- Validation: 4 rolling 16-day windows (no shuffling), then one final 16-day test window.

## Results

Final test window: 31 July to 15 August 2017 (28,512 rows, used only once).

| Model | MAE (units) | WAPE (%) |
|---|---|---|
| Baseline | 81.40 | 17.42 |
| **LightGBM** | **73.94** | **15.83** |

- LightGBM reduces WAPE by 9.2% compared with the baseline.
- Average WAPE over the 4 validation windows: baseline 15.78%, LightGBM 14.35%.
- 80% prediction interval: 82.6% of actual sales fall inside it.
- Batch scoring of one full 16-day forecast (28,512 rows): 5.4 seconds, about 5,250 records per second
  (median of 5 runs on a Windows 10 laptop with 4 CPU cores; run `python -m serving.benchmark` to measure on your computer).

## Project structure

```
mini-production-ml-system/
├── README.md               This file
├── requirements.txt        Exact library versions
├── data/
│   └── download_data.py    Downloads train.csv and test.csv from Kaggle
├── artifacts/              Saved encoder and models (made by train.py)
│   ├── encoder.joblib
│   ├── model.joblib        Forecast model
│   ├── model_lower.joblib  Low end of the 80% interval
│   └── model_upper.joblib  High end of the 80% interval
├── src/
│   ├── data_pipeline.py    Loading, cleaning, lag and trend features, time-based splits
│   ├── train.py            Rolling-window validation, tuning, final training, saving models
│   └── evaluate.py         MAE, WAPE, interval coverage, final test
├── serving/
│   ├── app.py              Batch scoring script
│   ├── schemas.py          Pydantic rules for input and output rows
│   └── benchmark.py        Throughput measurement (records per second)
└── tests/
    └── test_serving.py     Automatic tests (pytest)
```

## 1. Setup

You need **Python 3.13**. All commands are run from the project folder.

**Windows (Command Prompt):**

```
cd path\to\mini-production-ml-system
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Mac or Linux:**

```
cd path/to/mini-production-ml-system
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`.venv` is a private Python environment for this project. Activate it again each time you open a new window.

## 2. Get the data

The data is not stored in this repository because `train.csv` is 122 MB.
Source: [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data), Kaggle
(Alexis Cook, DanB, inversion, Ryan Holbrook, 2021). You need a free Kaggle account.

**Option A: by hand**

1. Open the link above and accept the competition rules if Kaggle asks.
2. Click **Download All** and unzip the file.
3. Copy `train.csv` and `test.csv` into the `data` folder.

**Option B: with the script**

1. Accept the competition rules on the link above.
2. Open https://www.kaggle.com/settings/api, click **Generate New Token** and copy the token.
3. Run (Windows):

```
set KAGGLE_API_TOKEN=paste-your-token-here
python data/download_data.py
```

On Mac or Linux, use `export KAGGLE_API_TOKEN=paste-your-token-here`. Never save your token in a file in this project.

## 3. Run the project

The trained models are already in `artifacts/`, so steps 4 to 6 also work without running step 2.

| Step | Command | What it does | Time* |
|---|---|---|---|
| 1 | `python -m src.data_pipeline` | Checks the data, builds features, shows the splits | ~30 s |
| 2 | `python -m src.train` | Rolling-window validation, chooses `num_leaves`, trains and saves the models | ~10 min |
| 3 | `python -m src.evaluate` | Final test: MAE, WAPE and interval coverage | ~30 s |
| 4 | `python -m serving.app --input data/test.csv --output data/predictions.csv` | Batch scoring of Kaggle's unseen 16 days | ~15 s |
| 5 | `python -m serving.benchmark` | Measures records per second | ~2 min |
| 6 | `python -m pytest tests -v` | Runs the 14 automatic tests | ~1.5 min |

\*Measured on a Windows 10 laptop with 4 CPU cores. Your times will be different.

## 4. Batch scoring

```
python -m serving.app --input data/test.csv --output data/predictions.csv
```

Optional: `--history` gives a different sales history file (default `data/train.csv`).

**Input file** (CSV): `id, date, store_nbr, family, onpromotion`

```
id,date,store_nbr,family,onpromotion
3000888,2017-08-16,1,AUTOMOTIVE,0
```

**Output file** (CSV), one row for each valid input row, in the same order:

```
id,date,store_nbr,family,predicted_sales,lower_80,upper_80,method
3000888,2017-08-16,1,AUTOMOTIVE,5.01,0.89,9.1,model
3000891,2017-08-16,1,BEVERAGES,2393.88,1760.89,2786.33,model
```

The `method` column shows how each forecast was made:

| method | Meaning |
|---|---|
| `model` | Normal LightGBM forecast |
| `model_no_history` | Store or family with no sales history (for example a new store). Less reliable. |
| `baseline_fallback` | The models could not be loaded or failed, so the baseline rule was used. No interval. |

**Input checks.** Every row is checked with the rules in `serving/schemas.py`, then the script checks that
the date is 1 to 16 days after the last day of sales history and that there are no duplicate rows.
Bad rows are not scored. They are written to a second file, `<output>_rejected.csv`, with the reason:

```
id,date,store_nbr,family,onpromotion,error
2,2017-08-16,1,DAIRY,-3,onpromotion: Input should be greater than or equal to 0
3,2017-09-10,1,BREAD/BAKERY,0,date is more than 16 days after the last day of sales history
```

If the input file is missing or a required column is missing, the script logs a clear error and stops
with exit code 1, without writing an output file.

## 5. How data leakage is prevented

- The data is never shuffled. Every split trains on earlier days and checks on later days.
- Every sales-based feature uses sales that are at least 16 days old, because a 16-day forecast cannot know newer sales.
- The encoder for store and family is fitted on the training rows only.
- The final test window (31 July to 15 August 2017) is used only once, by `evaluate.py`.
- `tests/test_serving.py` proves this: hiding every sale from the test window onwards does not change any test-window feature.
- Another test proves that the batch script gives exactly the same predictions as `evaluate.py`.

## Troubleshooting (Windows)

- **`python` is not recognised:** use `py` instead of `python`.
- **`.venv\Scripts\activate` is blocked in PowerShell:** use Command Prompt instead.
- **Error about a missing DLL when importing LightGBM:** install the Microsoft Visual C++ Redistributable (x64) from Microsoft's website.
