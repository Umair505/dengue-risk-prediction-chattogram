"""
Step 5: Train and evaluate models (classification + regression).

Run:  python src/05_train_models.py
Needs: data/processed/chattogram_weekly.csv (from 03_build_weekly_dataset.py)

Outputs:
  reports/results_classification.csv   metrics for every model on the 2025 test set
  reports/results_regression.csv
  reports/test_predictions.csv          week-by-week predictions on 2025
  reports/figures/confusion_matrices.png
  reports/figures/regression_test_2025.png
  models/classifier.joblib, models/regressor.joblib, models/model_info.json

Rules we follow (to avoid data leakage):
  * Time-based split. We NEVER shuffle.
  * The "high risk" threshold is calculated from TRAINING data only.
  * Scaling is done inside a Pipeline, so it is fitted on training data only.
  * Model choice (which model goes into the app) is made on a VALIDATION year
    (2024), not on the test year (2025). The test year is used only once, at
    the end, to report results.

About the features:
  Each row is one week (call it week t). The target is cases in week t+1.
  When we make a prediction at the end of week t, we already know week t.
  So "1 week before the target" = the columns of week t itself
  (cases, rain, tmax, tmin, humidity), and "2 weeks before" = the *_lag1
  columns, and so on. Below we rename them so the names count weeks
  before the TARGET week, which is easier to explain.
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config as C

RANDOM_STATE = 42
REPORT_DIR = C.ROOT / "reports"
MODEL_DIR = C.ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TRAIN_END_YEAR = 2024   # final training: target weeks in 2022-2024
VALID_YEAR = 2024       # for choosing the model: train 2022-2023, validate 2024
TEST_YEAR = 2025        # final test: target weeks in 2025 (Jan-Oct)
PERCENTILE = 75

# ------------------------------------------------------------------
# 1. Load data and build features counted from the TARGET week
# ------------------------------------------------------------------
w = pd.read_csv(C.PROCESSED_DIR / "chattogram_weekly.csv", parse_dates=["week_end"])

X_all = pd.DataFrame(index=w.index)
WEATHER = ["rain", "tmax", "tmin", "humidity"]
for col in WEATHER:
    X_all[f"{col}_b1"] = w[col]                     # 1 week before target
    for lag in [1, 2, 3]:
        X_all[f"{col}_b{lag + 1}"] = w[f"{col}_lag{lag}"]   # 2-4 weeks before
X_all["cases_b1"] = w["cases"]                      # last known week's cases
X_all["cases_b2"] = w["cases_lag1"]
X_all["week_of_year"] = w["week_of_year"]
X_all["month"] = w["month"]
# We do NOT use "year" as a feature: the test year (2025) never appears in
# training, so a tree model cannot learn anything useful from it.

FEATURES = list(X_all.columns)
y_all = w["cases_next_week"]

# The year of the TARGET week decides train/test (not the row's own week),
# so no training label comes from the test period.
target_week = w["week_end"] + pd.Timedelta(days=7)
target_year = target_week.dt.year

print(f"Features ({len(FEATURES)}): {FEATURES}\n")

