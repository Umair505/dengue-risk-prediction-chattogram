"""Project settings in one place, so every script uses the same values."""
from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"

# Put the downloaded Kaggle CSV file inside data/raw/ and write its name here
DENGUE_CSV = RAW_DIR / "dengue_bangladesh.csv"

# Column names in the Kaggle file.
# IMPORTANT: run 01_inspect_data.py first, then fix these names if they differ.
COL_DATE = "date"
COL_DIVISION = "division"
COL_CASES = "Patients"
COL_TMAX = "max temp"
COL_TMIN = "min temp"
COL_RAIN = "rainfall"
COL_HUMIDITY = "humidity"

# Dates in the Kaggle file look like 1/13/2022 (month/day/year)
DATE_FORMAT = "%m/%d/%Y"

# The division we study (check the exact spelling with 01_inspect_data.py)
DIVISION_NAME = "Chattogram"

# Chattogram city coordinates (used for the Open-Meteo weather check)
LATITUDE = 22.3569
LONGITUDE = 91.7832

# How many past weeks to use as lag features
LAG_WEEKS = [1, 2, 3, 4]
