"""
Step 6: Which information does the model really use? (Permutation importance)

Run:  python src/06_feature_importance.py
Needs: data/processed/chattogram_weekly.csv and models/ (from steps 3 and 5)

Outputs:
  reports/feature_importance.csv
  reports/figures/feature_importance.png

The idea (very simple):
  1. Measure the model's error (MAE) on the 2025 test weeks.
  2. Take ONE group of features (for example all 4 rainfall columns) and
     shuffle it randomly between the weeks. Now that information is useless,
     but everything else stays the same.
  3. Measure the error again. If the error goes up a lot, the model depended
     on that group. If it hardly changes, the model did not need it.
  4. Repeat the shuffle many times and take the average, because one random
     shuffle can be lucky or unlucky.

We shuffle GROUPS (all rainfall lags together) instead of single columns,
because the 4 lag columns of the same variable are similar to each other, and
shuffling only one of them would hide its importance.

IMPORTANT: importance shows what the MODEL uses. It does NOT prove that the
feature CAUSES dengue.
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import config as C

N_REPEATS = 30          # how many random shuffles per group
RANDOM_STATE = 42       # same seed -> same result every time (reproducible)
REPORT_DIR = C.ROOT / "reports"
MODEL_DIR = C.ROOT / "models"

# ------------------------------------------------------------------
# 1. Load the model and rebuild the SAME features as 05_train_models.py
# ------------------------------------------------------------------
info = json.loads((MODEL_DIR / "model_info.json").read_text())
reg = joblib.load(MODEL_DIR / "regressor.joblib")
w = pd.read_csv(C.PROCESSED_DIR / "chattogram_weekly.csv", parse_dates=["week_end"])

X = pd.DataFrame(index=w.index)
for col in ["rain", "tmax", "tmin", "humidity"]:
    X[f"{col}_b1"] = w[col]
    for lag in [1, 2, 3]:
        X[f"{col}_b{lag + 1}"] = w[f"{col}_lag{lag}"]
X["cases_b1"] = w["cases"]
X["cases_b2"] = w["cases_lag1"]
X["week_of_year"] = w["week_of_year"]
X["month"] = w["month"]

# Safety check: the columns must be exactly the ones the model was trained on
assert list(X.columns) == info["features"], "Features differ from 05_train_models.py"

# Only the 2025 test weeks (the year of the TARGET week, as in step 5)
target_year = (w["week_end"] + pd.Timedelta(days=7)).dt.year
test = target_year == info["test_target_year"]
X_test, y_test = X[test].reset_index(drop=True), w.loc[test, "cases_next_week"].reset_index(drop=True)

# ------------------------------------------------------------------
# 2. Feature groups (names in English for the report, Bangla for the app)
# ------------------------------------------------------------------
GROUPS = {
    "Past cases (1-2 weeks)": (["cases_b1", "cases_b2"], "আগের রোগী সংখ্যা"),
    "Rainfall (1-4 weeks)": ([f"rain_b{i}" for i in range(1, 5)], "বৃষ্টিপাত"),
    "Max temperature (1-4 weeks)": ([f"tmax_b{i}" for i in range(1, 5)], "সর্বোচ্চ তাপমাত্রা"),
    "Min temperature (1-4 weeks)": ([f"tmin_b{i}" for i in range(1, 5)], "সর্বনিম্ন তাপমাত্রা"),
    "Humidity (1-4 weeks)": ([f"humidity_b{i}" for i in range(1, 5)], "আর্দ্রতা"),
    "Season (week, month)": (["week_of_year", "month"], "ঋতু (সপ্তাহ, মাস)"),
}

# ------------------------------------------------------------------
# 3. Shuffle each group and see how much the error grows
# ------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_STATE)
base_mae = mean_absolute_error(y_test, reg.predict(X_test))
print(f"Model: {info['regressor']} | test weeks: {len(y_test)} | MAE without shuffling: {base_mae:.1f}\n")

rows = []
for name, (cols, name_bn) in GROUPS.items():
    increases = []
    for _ in range(N_REPEATS):
        X_shuffled = X_test.copy()
        order = rng.permutation(len(X_shuffled))           # a random new order of the weeks
        X_shuffled[cols] = X_test[cols].to_numpy()[order]  # same order for the whole group
        mae = mean_absolute_error(y_test, reg.predict(X_shuffled))
        increases.append(mae - base_mae)
    rows.append({"group": name, "group_bn": name_bn,
                 "mae_increase_mean": float(np.mean(increases)),
                 "mae_increase_std": float(np.std(increases))})
    print(f"{name:30s} MAE goes up by {np.mean(increases):7.1f} (± {np.std(increases):.1f})")

result = pd.DataFrame(rows).sort_values("mae_increase_mean", ascending=False)
result["base_mae"] = base_mae
result.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

# ------------------------------------------------------------------
# 4. Figure for the report
# ------------------------------------------------------------------
plot = result.sort_values("mae_increase_mean")
plt.figure(figsize=(8, 4))
plt.barh(plot["group"], plot["mae_increase_mean"], xerr=plot["mae_increase_std"],
         color="seagreen", ecolor="gray", capsize=3)
plt.axvline(0, color="black", lw=0.8)
plt.xlabel("Increase in MAE when the group is shuffled (cases/week)")
plt.title(f"Permutation importance, {info['regressor']}, test {info['test_target_year']}\n"
          "(what the model uses, NOT what causes dengue)")
plt.tight_layout()
plt.savefig(C.FIG_DIR / "feature_importance.png", dpi=150)

print(f"\nSaved {REPORT_DIR / 'feature_importance.csv'} and {C.FIG_DIR / 'feature_importance.png'}")
