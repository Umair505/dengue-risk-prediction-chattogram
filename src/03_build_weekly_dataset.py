"""
Step 3: Turn the daily Chattogram data into a clean WEEKLY dataset for ML.

Run:  python src/03_build_weekly_dataset.py
Output: data/processed/chattogram_weekly.csv
        data/processed/chattogram_latest_week.csv  (last week, for the app's forecast)

What it does:
 1. Keeps only Chattogram division rows.
 2. Checks for missing days.
 3. Groups days into weeks (cases = sum, rain = sum, temp/humidity = mean).
 4. Adds lag features (values from 1-4 weeks before).
 5. Adds the target: next week's cases.

NOTE: The "High risk" label is NOT made here. Its threshold must come from the
training years only, so we make it later in the training step (no data leakage).
"""
import pandas as pd
import config as C

# ---- 1. Load and keep Chattogram only ----
df = pd.read_csv(C.DENGUE_CSV)
df = df[df[C.COL_DIVISION] == C.DIVISION_NAME].copy()
if df.empty:
    raise SystemExit(f"No rows for '{C.DIVISION_NAME}'. Check the spelling with 01_inspect_data.py")

df = df.rename(columns={
    C.COL_DATE: "date", C.COL_CASES: "cases", C.COL_TMAX: "tmax",
    C.COL_TMIN: "tmin", C.COL_RAIN: "rain", C.COL_HUMIDITY: "humidity",
})[["date", "cases", "tmax", "tmin", "rain", "humidity"]]

# The Kaggle file writes dates as month/day/year (e.g. 1/13/2022), so we say so
df["date"] = pd.to_datetime(df["date"], format=C.DATE_FORMAT, errors="coerce")
df = df.dropna(subset=["date"]).drop_duplicates(subset="date").sort_values("date")

# ---- 2. Check missing days ----
full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
missing_days = full_range.difference(df["date"])
print(f"Days: {len(df)} | Missing days: {len(missing_days)}")
if len(missing_days) > 0:
    print("First missing days:", list(missing_days[:10].date))

# ---- 3. Daily -> weekly (weeks end on Sunday) ----
df = df.set_index("date")
weekly = pd.DataFrame({
    "cases": df["cases"].resample("W").sum(min_count=1),
    "tmax": df["tmax"].resample("W").mean(),
    "tmin": df["tmin"].resample("W").mean(),
    "rain": df["rain"].resample("W").sum(min_count=1),
    "humidity": df["humidity"].resample("W").mean(),
    "n_days": df["cases"].resample("W").count(),   # how many days had data
})
# Remove incomplete weeks (for example the first/last week of the data)
before = len(weekly)
weekly = weekly[weekly["n_days"] == 7].drop(columns="n_days")
print(f"Weeks: {before} | Complete weeks kept: {len(weekly)}")

# ---- 4. Lag features (only use the PAST) ----
for lag in C.LAG_WEEKS:
    for col in ["rain", "tmax", "tmin", "humidity"]:
        weekly[f"{col}_lag{lag}"] = weekly[col].shift(lag)
weekly["cases_lag1"] = weekly["cases"].shift(1)
weekly["cases_lag2"] = weekly["cases"].shift(2)
weekly["week_of_year"] = weekly.index.isocalendar().week.astype(int)
weekly["month"] = weekly.index.month
weekly["year"] = weekly.index.year

# ---- 5. Target: next week's cases ----
weekly["cases_next_week"] = weekly["cases"].shift(-1)

# The LAST complete week has all its features but no "next week" yet.
# We save it separately: the app uses it to make a real forecast for the
# week right after the dataset ends (we do not know that week's cases).
lag_cols = [c for c in weekly.columns if c != "cases_next_week"]
latest = weekly.dropna(subset=lag_cols).tail(1).drop(columns="cases_next_week")
latest.index.name = "week_end"
latest.to_csv(C.PROCESSED_DIR / "chattogram_latest_week.csv")
print(f"Latest complete week saved for forecasting: {latest.index[0].date()}")

# Rows at the start (no lag) and the last row (no next week) cannot be used
weekly = weekly.dropna()
weekly.index.name = "week_end"

out = C.PROCESSED_DIR / "chattogram_weekly.csv"
weekly.to_csv(out)
print(f"\nSaved {len(weekly)} weeks x {weekly.shape[1]} columns to {out}")
print("Weeks per year:")
print(weekly["year"].value_counts().sort_index())
print("\nPreview:")
print(weekly[["cases", "rain", "tmax", "cases_lag1", "cases_next_week"]].head())
