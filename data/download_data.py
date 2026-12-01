"""
download_data.py

Downloads the Favorita data (train.csv and test.csv) from Kaggle into this
data folder. It uses the official Kaggle command-line tool, which is
installed with requirements.txt.

Before running it, do these three things once:
  1. Log in to kaggle.com, open the page below, and accept the competition rules:
     https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
  2. Open https://www.kaggle.com/settings/api, click "Generate New Token",
     and copy the token.
  3. In the same Command Prompt window where you will run this script, type:
        set KAGGLE_API_TOKEN=paste-your-token-here
     (On Mac or Linux: export KAGGLE_API_TOKEN=paste-your-token-here)

How to run (from the project folder):
    python data/download_data.py

Never put your token in any file that you upload to GitHub.
"""

import os
import shutil
import subprocess
import sys
import zipfile

COMPETITION = "store-sales-time-series-forecasting"
DATA_FOLDER = "data"
ZIP_FILE = os.path.join(DATA_FOLDER, COMPETITION + ".zip")
TRAIN_FILE = os.path.join(DATA_FOLDER, "train.csv")
TEST_FILE = os.path.join(DATA_FOLDER, "test.csv")

MANUAL_STEPS = """
You can also download the data by hand:
  1. Open https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
  2. Accept the competition rules if Kaggle asks.
  3. Click "Download All" and unzip the file.
  4. Copy train.csv and test.csv into the data folder of this project.
"""

# Nothing to do if the files are already here
if os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE):
    print("train.csv and test.csv are already in the data folder. Nothing to do.")
    sys.exit(0)

# Check that the Kaggle tool is installed
if shutil.which("kaggle") is None:
    print("The Kaggle tool was not found. Run: pip install -r requirements.txt")
    print(MANUAL_STEPS)
    sys.exit(1)

# Download the zip file from Kaggle
print("Downloading the data from Kaggle...")
result = subprocess.run(["kaggle", "competitions", "download", "-c", COMPETITION, "-p", DATA_FOLDER])
if result.returncode != 0 or not os.path.exists(ZIP_FILE):
    print("The download did not work. Check that you accepted the competition rules")
    print("and that KAGGLE_API_TOKEN is set in this Command Prompt window.")
    print(MANUAL_STEPS)
    sys.exit(1)

# Take train.csv and test.csv out of the zip file, then delete the zip file
with zipfile.ZipFile(ZIP_FILE) as zip_file:
    zip_file.extract("train.csv", DATA_FOLDER)
    zip_file.extract("test.csv", DATA_FOLDER)
os.remove(ZIP_FILE)

print("Done. Saved", TRAIN_FILE, "and", TEST_FILE)
