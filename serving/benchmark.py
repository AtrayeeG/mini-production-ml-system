"""
benchmark.py

Measures batch scoring throughput: how many records are scored per second.

The models and the sales history are loaded once, like in app.py. Then the
scoring step (checking rows, building features, predicting) is timed on
batches of different sizes from data/test.csv. Each batch size is run
5 times after one warm-up run, and the median is reported.

How to run (from the project folder, after train.py):
    python -m serving.benchmark
"""

import os
import platform
import statistics
import sys
import time

import pandas as pd

from src.data_pipeline import TRAIN_FILE
from serving.app import load_artifacts, load_history, score_batch

INPUT_FILE = "data/test.csv"
BATCH_SIZES = [1000, 5000, 10000, 28512]  # 28,512 rows = one full 16-day forecast
REPEATS = 5


if __name__ == "__main__":
    artifacts = load_artifacts()
    if artifacts is None:
        print("Models not found. Run python -m src.train first.")
        sys.exit(1)

    history = load_history(TRAIN_FILE)
    all_rows = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False)

    print("Computer:", platform.platform(), "|", os.cpu_count(), "CPU cores")
    print(f"Each batch size is run {REPEATS} times after 1 warm-up run.\n")

    results = []
    for batch_size in BATCH_SIZES:
        batch = all_rows.head(batch_size)

        # Warm-up run (not timed)
        score_batch(batch, history, artifacts)

        run_times = []
        for run in range(REPEATS):
            start = time.perf_counter()
            predictions, rejected = score_batch(batch, history, artifacts)
            run_times.append(time.perf_counter() - start)

        median_time = statistics.median(run_times)
        results.append({
            "Batch size (rows)": batch_size,
            "Median time (s)": round(median_time, 3),
            "Slowest time (s)": round(max(run_times), 3),
            "Records per second (median)": round(batch_size / median_time),
        })

    print(pd.DataFrame(results).to_string(index=False))
