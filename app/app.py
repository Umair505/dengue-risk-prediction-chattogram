"""
Streamlit app: Dengue Risk Prediction System for Chattogram Division.

Run from the project folder:
    streamlit run app/app.py

Before running, make sure these exist (run the scripts in src/ first):
    data/processed/chattogram_weekly.csv   <- src/03_build_weekly_dataset.py
    models/*.joblib, models/model_info.json <- src/05_train_models.py
    reports/results_*.csv                   <- src/05_train_models.py

This is an academic prototype. It is NOT a medical or official warning tool.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Let the app use the same settings file as the scripts in src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
import config as C  # noqa: E402

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
WEATHER = ["rain", "tmax", "tmin", "humidity"]
WEATHER_LABELS = {
    "rain": "Rainfall (mm, weekly total)",
    "tmax": "Max temp (°C, weekly mean)",
    "tmin": "Min temp (°C, weekly mean)",
    "humidity": "Humidity (%, weekly mean)",
}

st.set_page_config(page_title="Dengue Risk - Chattogram Division", layout="wide")


# ------------------------------------------------------------------
# Loading (cached so it only happens once)
# ------------------------------------------------------------------
@st.cache_resource
def load_models():
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    clf = joblib.load(MODEL_DIR / "classifier.joblib")
    reg = joblib.load(MODEL_DIR / "regressor.joblib")
    return info, clf, reg


@st.cache_data
def load_weekly():
    return pd.read_csv(C.PROCESSED_DIR / "chattogram_weekly.csv", parse_dates=["week_end"])


@st.cache_data
def load_results():
    cls = pd.read_csv(REPORT_DIR / "results_classification.csv")
    reg = pd.read_csv(REPORT_DIR / "results_regression.csv")
    return cls, reg


try:
    info, clf, reg = load_models()
    weekly = load_weekly()
    res_cls, res_reg = load_results()
except FileNotFoundError as e:
    st.error(f"A required file is missing: {e.filename}\n\n"
             "Run src/03_build_weekly_dataset.py and src/05_train_models.py first.")
    st.stop()

THRESHOLD = info["threshold_cases_per_week"]

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("Dengue Risk Prediction System for Chattogram Division")
st.caption("CSE 466 academic prototype. Predicts next week's reported dengue "
           "hospital admissions for Chattogram division (not only the city). "
           "**Not a medical or official warning tool.**")

tab_pred, tab_trend, tab_results, tab_about = st.tabs(
    ["Predict next week", "Trends", "Model results", "About & limitations"])


# ------------------------------------------------------------------
# Tab 1: Prediction
# ------------------------------------------------------------------
def example_inputs(row):
    """Turn one row of the weekly dataset into the app's input format."""
    table = pd.DataFrame(index=[f"{b} week(s) before" for b in [1, 2, 3, 4]])
    for col in WEATHER:
        table[WEATHER_LABELS[col]] = [row[col], row[f"{col}_lag1"],
                                      row[f"{col}_lag2"], row[f"{col}_lag3"]]
    return table.round(1), int(row["cases"]), int(row["cases_lag1"]), row["week_end"].date()


with tab_pred:
    st.subheader("1. Enter the most recent weeks")
    st.write("A week runs Monday to Sunday. \"1 week before\" is the week that "
             "just finished. You can load a real week from the dataset to try it.")

    labels = weekly["week_end"].dt.strftime("%Y-%m-%d").tolist()
    pick = st.selectbox("Fill the form with a real week from the data "
                        "(the week that just finished):", labels, index=len(labels) - 1)
    ex_row = weekly.iloc[labels.index(pick)]
    ex_table, ex_c1, ex_c2, ex_date = example_inputs(ex_row)

    c1, c2, c3 = st.columns(3)
    last_sunday = c1.date_input("Last day (Sunday) of the week that just finished",
                                value=ex_date, key=f"date_{pick}")
    cases_b1 = c2.number_input("Cases in that week", min_value=0, value=ex_c1,
                               step=1, key=f"c1_{pick}")
    cases_b2 = c3.number_input("Cases in the week before it", min_value=0, value=ex_c2,
                               step=1, key=f"c2_{pick}")

    st.write("Weather of the last 4 weeks (Chattogram division values):")
    weather_table = st.data_editor(ex_table, key=f"weather_{pick}",
                                   width="stretch")

    # ---- Check the inputs ----
    problems = []
    if weather_table.isna().any().any():
        problems.append("Some weather cells are empty.")
    if (weather_table[WEATHER_LABELS["rain"]] < 0).any():
        problems.append("Rainfall cannot be negative.")
    hum = weather_table[WEATHER_LABELS["humidity"]]
    if ((hum < 0) | (hum > 100)).any():
        problems.append("Humidity must be between 0 and 100.")
    if (weather_table[WEATHER_LABELS["tmin"]] > weather_table[WEATHER_LABELS["tmax"]]).any():
        problems.append("Min temp is higher than max temp in some week.")

    st.subheader("2. Prediction for next week")
    if problems:
        for p in problems:
            st.warning(p)
    else:
        # Build one row with exactly the features the model was trained on
        x = {}
        for col in WEATHER:
            values = weather_table[WEATHER_LABELS[col]].tolist()
            for b in range(4):
                x[f"{col}_b{b + 1}"] = float(values[b])
        x["cases_b1"] = cases_b1
        x["cases_b2"] = cases_b2
        ts = pd.Timestamp(last_sunday)
        x["week_of_year"] = int(ts.isocalendar().week)
        x["month"] = ts.month
        X = pd.DataFrame([x])[info["features"]]

        proba = float(clf.predict_proba(X)[0, 1])
        pred_cases = float(reg.predict(X)[0])
        persistence = cases_b1

        m1, m2, m3 = st.columns(3)
        m1.metric("High-risk probability", f"{proba:.0%}",
                  "HIGH RISK" if proba >= 0.5 else "not high risk",
                  delta_color="inverse" if proba >= 0.5 else "off")
        m2.metric(f"Predicted cases ({info['regressor']})", f"{pred_cases:.0f}")
        m3.metric("Persistence baseline (same as last week)", f"{persistence}")

        st.info(
            f"**High risk** here means more than **{THRESHOLD:.0f} cases in a week** "
            f"({info['threshold_rule']}). This is a statistical cut-off, not a "
            "medically validated one.\n\n"
            "On the 2025 test data, the simple persistence baseline had a lower "
            "error (MAE) than the ML regressor, so compare both numbers. "
            "See the *Model results* tab.")

        if pick and str(last_sunday) == pick:
            actual = ex_row["cases_next_week"]
            st.caption(f"For this real week, the actual cases in the next week were "
                       f"**{actual:.0f}**. (Weeks up to 2024 were used for training, "
                       "so only 2025 weeks are a fair check.)")


# ------------------------------------------------------------------
# Tab 2: Trends
# ------------------------------------------------------------------
with tab_trend:
    st.subheader("Weekly dengue cases, Chattogram division")
    st.line_chart(weekly.set_index("week_end")[["cases"]], y_label="Cases per week")

    st.subheader("Weekly rainfall")
    st.bar_chart(weekly.set_index("week_end")[["rain"]], y_label="Rainfall (mm)")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average weekly cases by month")
        st.bar_chart(weekly.groupby("month")["cases"].mean(), y_label="Average cases")
    with c2:
        st.subheader("Total cases by year")
        yearly = weekly.groupby("year")["cases"].sum()
        st.bar_chart(yearly, y_label="Cases")
        st.caption("Totals use complete weeks only, so they are slightly lower "
                   "than daily totals. 2025 covers January to October.")

    st.caption("Correlation between weather and cases does not mean weather causes dengue.")


# ------------------------------------------------------------------
# Tab 3: Model results (from src/05_train_models.py)
# ------------------------------------------------------------------
with tab_results:
    st.write(f"Training: target weeks in {info['train_target_years']}. "
             f"Test: target weeks in {info['test_target_year']} (January-October). "
             f"Models were chosen on {info['chosen_by']}.")

    st.subheader("Regression: next week's case count (lower is better)")
    st.dataframe(res_reg.round(1), hide_index=True, width="stretch")

    st.subheader("Classification: high-risk week")
    st.dataframe(res_cls.round(3), hide_index=True, width="stretch")
    n_pos = int(res_cls.iloc[0][["true_pos", "false_neg"]].sum())
    st.warning(f"The 2025 test set has only **{n_pos} high-risk weeks**, so these "
               "classification scores are very unstable. Several 2025 weeks were "
               f"just below the {THRESHOLD:.0f}-case threshold.")

    for fig in ["regression_test_2025.png", "confusion_matrices.png"]:
        path = C.FIG_DIR / fig
        if path.exists():
            st.image(str(path), width="stretch")


# ------------------------------------------------------------------
# Tab 4: About & limitations
# ------------------------------------------------------------------
with tab_about:
    st.markdown("""
**Data**
- Dengue cases and weather: Kaggle *Dengue and Weather Data Bangladesh 2022-2025*
  (based on DGHS data, CC0). Period used: January 2022 - October 2025.
- Cases are **reported hospital admissions** only. Many dengue cases are never reported.

**Limitations**
- Data is for the whole **Chattogram division** (including Cox's Bazar, Cumilla,
  Noakhali, Feni and others), not only Chattogram city.
- The "high risk" threshold is a statistical definition (75th percentile of the
  training years), not a medical or official one.
- The test set (2025) is small and has very few high-risk weeks.
- On 2025 data, the ML models did **not** beat the simple persistence baseline
  for predicting case counts.
- The model has only learned from 2022-2024. A new kind of outbreak may behave differently.
- Correlation is not causation.

**This app is an academic prototype for a university project. It must not be
used for medical decisions or as an official warning.**
""")
