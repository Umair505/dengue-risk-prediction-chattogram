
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


