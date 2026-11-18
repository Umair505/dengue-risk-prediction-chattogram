"""
Step 4: First EDA plots. Saves pictures in reports/figures/ for the report.

Run:  python src/04_first_eda.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import config as C

w = pd.read_csv(C.PROCESSED_DIR / "chattogram_weekly.csv", parse_dates=["week_end"])

# Plot 1: weekly cases and rainfall over time
fig, ax1 = plt.subplots(figsize=(11, 4))
ax1.plot(w["week_end"], w["cases"], color="crimson")
ax1.set_ylabel("Weekly dengue cases", color="crimson")
ax2 = ax1.twinx()
ax2.bar(w["week_end"], w["rain"], width=5, alpha=0.3, color="steelblue")
ax2.set_ylabel("Weekly rainfall (mm)", color="steelblue")
plt.title("Chattogram division: weekly dengue cases and rainfall")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "cases_and_rain.png", dpi=150)

# Plot 2: average cases by month (seasonal pattern)
plt.figure(figsize=(8, 4))
w.groupby("month")["cases"].mean().plot(kind="bar", color="darkorange")
plt.title("Average weekly cases by month")
plt.ylabel("Average weekly cases")
plt.tight_layout()
plt.savefig(C.FIG_DIR / "cases_by_month.png", dpi=150)

# Plot 3: correlation of lag features with next week's cases
cols = [c for c in w.columns if "lag" in c] + ["cases_next_week"]
corr = w[cols].corr()["cases_next_week"].drop("cases_next_week").sort_values()
plt.figure(figsize=(7, 7))
corr.plot(kind="barh", color="teal")
plt.title("Correlation with next week's cases\n(correlation is NOT cause)")
plt.tight_layout()
plt.savefig(C.FIG_DIR / "lag_correlation.png", dpi=150)

print("Saved 3 figures in", C.FIG_DIR)
print("\nTop correlations with next week's cases:")
print(corr.sort_values(ascending=False).round(2).head(8))
