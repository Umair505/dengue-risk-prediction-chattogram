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


# ------------------------------------------------------------------
# 2. Models
# ------------------------------------------------------------------
def make_classifiers():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            random_state=RANDOM_STATE),
    }


def make_regressors():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=RANDOM_STATE),
    }


def classification_metrics(name, y_true, y_pred, score):
    """score = probability (or any number) that is higher for 'high risk'."""
    auc = roc_auc_score(y_true, score) if y_true.nunique() == 2 and score is not None else np.nan
    return {
        "model": name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
        "true_pos": int(((y_true == 1) & (y_pred == 1)).sum()),
        "false_pos": int(((y_true == 0) & (y_pred == 1)).sum()),
        "false_neg": int(((y_true == 1) & (y_pred == 0)).sum()),
    }


def regression_metrics(name, y_true, y_pred):
    return {
        "model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def run_experiment(train_mask, test_mask, label):
    """Train everything on train_mask, evaluate on test_mask."""
    X_tr, X_te = X_all[train_mask], X_all[test_mask]
    y_tr, y_te = y_all[train_mask], y_all[test_mask]

    # --- Threshold from TRAINING data only ---
    threshold = float(np.percentile(y_tr, PERCENTILE))
    c_tr = (y_tr > threshold).astype(int)
    c_te = (y_te > threshold).astype(int)
    print(f"[{label}] train weeks={len(y_tr)} (high risk={c_tr.sum()}), "
          f"test weeks={len(y_te)} (high risk={c_te.sum()}), "
          f"threshold={threshold:.0f} cases/week")

    cls_rows, reg_rows = [], []
    preds = {"week_end": w.loc[test_mask, "week_end"],
             "actual_cases": y_te, "actual_high_risk": c_te}

    # --- Classification baselines ---
    persist = (X_te["cases_b1"] > threshold).astype(int)
    cls_rows.append(classification_metrics(
        "Baseline: persistence", c_te, persist, X_te["cases_b1"]))
    preds["persistence_class"] = persist

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, c_tr)
    cls_rows.append(classification_metrics(
        "Baseline: most common class", c_te, dummy.predict(X_te), None))

    # --- Classification models ---
    fitted_cls = {}
    for name, model in make_classifiers().items():
        model.fit(X_tr, c_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        cls_rows.append(classification_metrics(name, c_te, pred, proba))
        preds[f"{name}_proba"] = proba
        fitted_cls[name] = model

    # --- Regression baseline + models ---
    reg_rows.append(regression_metrics("Baseline: persistence", y_te, X_te["cases_b1"]))
    preds["persistence_cases"] = X_te["cases_b1"]
    fitted_reg = {}
    for name, model in make_regressors().items():
        model.fit(X_tr, y_tr)
        p = model.predict(X_te)
        reg_rows.append(regression_metrics(name, y_te, p))
        preds[f"{name}_cases"] = p
        fitted_reg[name] = model

    return (pd.DataFrame(cls_rows), pd.DataFrame(reg_rows), pd.DataFrame(preds),
            fitted_cls, fitted_reg, threshold)


# ------------------------------------------------------------------
# 3. Validation run: train 2022-2023, validate on 2024 -> choose models
# ------------------------------------------------------------------
val_cls, val_reg, *_ = run_experiment(
    target_year < VALID_YEAR, target_year == VALID_YEAR, "validation 2024")
print("\nValidation (2024) - classification:")
print(val_cls.round(3).to_string(index=False))
print("\nValidation (2024) - regression:")
print(val_reg.round(1).to_string(index=False))

ml_cls = val_cls[~val_cls["model"].str.startswith("Baseline")]
ml_reg = val_reg[~val_reg["model"].str.startswith("Baseline")]
chosen_cls = ml_cls.sort_values(["f1", "roc_auc"], ascending=False)["model"].iloc[0]
chosen_reg = ml_reg.sort_values("MAE")["model"].iloc[0]
print(f"\nChosen on validation -> classifier: {chosen_cls} | regressor: {chosen_reg}")

# ------------------------------------------------------------------
# 4. Final run: train 2022-2024, test on 2025 (used only once)
# ------------------------------------------------------------------
print()
test_cls, test_reg, test_preds, fitted_cls, fitted_reg, threshold = run_experiment(
    target_year <= TRAIN_END_YEAR, target_year == TEST_YEAR, "final test 2025")
print("\nTEST 2025 - classification:")
print(test_cls.round(3).to_string(index=False))
print("\nTEST 2025 - regression:")
print(test_reg.round(1).to_string(index=False))

test_cls.to_csv(REPORT_DIR / "results_classification.csv", index=False)
test_reg.to_csv(REPORT_DIR / "results_regression.csv", index=False)
test_preds.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

# ------------------------------------------------------------------
# 5. Figures for the report
# ------------------------------------------------------------------
names = ["Baseline: persistence"] + list(fitted_cls)
fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6))
for ax, name in zip(axes, names):
    if name.startswith("Baseline"):
        pred = test_preds["persistence_class"]
    else:
        pred = (test_preds[f"{name}_proba"] >= 0.5).astype(int)
    cm = confusion_matrix(test_preds["actual_high_risk"], pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "High"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=10)
fig.suptitle(f"Confusion matrices, test 2025 (high risk = > {threshold:.0f} cases/week)")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "confusion_matrices.png", dpi=150)

plt.figure(figsize=(11, 4))
plt.plot(test_preds["week_end"] + pd.Timedelta(days=7), test_preds["actual_cases"],
         "k-o", ms=3, label="Actual")
plt.plot(test_preds["week_end"] + pd.Timedelta(days=7), test_preds["persistence_cases"],
         "--", label="Persistence baseline")
for name in fitted_reg:
    plt.plot(test_preds["week_end"] + pd.Timedelta(days=7), test_preds[f"{name}_cases"],
             label=name)
plt.axhline(threshold, color="red", lw=0.8, ls=":", label="High-risk threshold")
plt.ylabel("Weekly cases")
plt.title("Next-week case predictions on the 2025 test set (Chattogram division)")
plt.legend()
plt.tight_layout()
plt.savefig(C.FIG_DIR / "regression_test_2025.png", dpi=150)

# ------------------------------------------------------------------
# 6. Save the chosen models (already trained on 2022-2024) for the app
# ------------------------------------------------------------------
joblib.dump(fitted_cls[chosen_cls], MODEL_DIR / "classifier.joblib")
joblib.dump(fitted_reg[chosen_reg], MODEL_DIR / "regressor.joblib")
info = {
    "classifier": chosen_cls,
    "regressor": chosen_reg,
    "features": FEATURES,
    "threshold_cases_per_week": threshold,
    "threshold_rule": f"{PERCENTILE}th percentile of next-week cases, training weeks 2022-{TRAIN_END_YEAR}",
    "train_target_years": f"2022-{TRAIN_END_YEAR}",
    "test_target_year": TEST_YEAR,
    "chosen_by": "validation year 2024 (models trained on 2022-2023)",
}
(MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
print(f"\nSaved models and model_info.json to {MODEL_DIR}")
print(f"Saved results tables to {REPORT_DIR} and figures to {C.FIG_DIR}")
