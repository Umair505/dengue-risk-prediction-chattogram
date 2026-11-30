"""
সুরক্ষা (Suraksha) - Dengue Risk Prediction System for Chattogram Division.

Run from the project folder:
    streamlit run app/app.py

Before running, make sure these exist (run the scripts in src/ first):
    data/processed/chattogram_weekly.csv       <- src/03_build_weekly_dataset.py
    data/processed/chattogram_latest_week.csv  <- src/03_build_weekly_dataset.py
    models/*.joblib, models/model_info.json     <- src/05_train_models.py
    reports/results_*.csv                       <- src/05_train_models.py

This is an academic prototype. It is NOT a medical or official warning tool.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui

# Let the app use the same settings file as the scripts in src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
import config as C  # noqa: E402

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
WEATHER = ["rain", "tmax", "tmin", "humidity"]
WEATHER_LABELS = {          # column titles in the input table
    "rain": "বৃষ্টিপাত (মিমি, সাপ্তাহিক মোট)",
    "tmax": "সর্বোচ্চ তাপমাত্রা (°C, গড়)",
    "tmin": "সর্বনিম্ন তাপমাত্রা (°C, গড়)",
    "humidity": "আর্দ্রতা (%, গড়)",
}
PLOT_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="সুরক্ষা - ডেঙ্গু ঝুঁকি পূর্বাভাস", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)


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
def load_latest():
    """Last complete week of the data (its next week is unknown -> real forecast)."""
    path = C.PROCESSED_DIR / "chattogram_latest_week.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["week_end"]).iloc[0]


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
    st.error(f"প্রয়োজনীয় ফাইল পাওয়া যায়নি: `{e.filename}`\n\n"
             "আগে চালান: `python src/03_build_weekly_dataset.py` এবং "
             "`python src/05_train_models.py`")
    st.stop()

latest = load_latest()
if latest is None:                       # older processed data: use the last labelled week
    latest = weekly.iloc[-1]
THRESHOLD = info["threshold_cases_per_week"]


# ------------------------------------------------------------------
# Prediction helpers (same feature names as src/05_train_models.py)
# ------------------------------------------------------------------
def features_from_week(row):
    """
    One weekly row (week t) -> model features for predicting week t+1.
    '_b1' = 1 week before the target = week t itself, '_b2' = week t-1, ...
    """
    x = {}
    for col in WEATHER:
        x[f"{col}_b1"] = row[col]
        for lag in [1, 2, 3]:
            x[f"{col}_b{lag + 1}"] = row[f"{col}_lag{lag}"]
    x["cases_b1"] = row["cases"]
    x["cases_b2"] = row["cases_lag1"]
    x["week_of_year"] = int(row["week_end"].isocalendar().week)
    x["month"] = row["week_end"].month
    return pd.DataFrame([x])[info["features"]]


def predict(X):
    proba = float(clf.predict_proba(X)[0, 1])
    cases = max(0.0, float(reg.predict(X)[0]))      # a case count cannot be negative
    return proba, cases


def risk_text(proba):
    if proba >= 0.5:
        return "উচ্চ ঝুঁকি", ui.RISK_RED
    return "উচ্চ ঝুঁকি নয়", ui.GREEN


def week_range(week_end):
    """Week ending on Sunday -> 'Mon - Sun' in Bangla."""
    start = week_end - pd.Timedelta(days=6)
    return f"{ui.bn_short_date(start)} – {ui.bn_date(week_end)}"


def nice_ticks(max_value, n=5):
    """Round tick values for a chart axis, plus Bangla labels for them."""
    raw = max_value / (n - 1)
    mag = 10 ** np.floor(np.log10(raw)) if raw > 0 else 1
    step = min([1, 2, 2.5, 5, 10], key=lambda s: abs(s * mag - raw) if s * mag >= raw else 1e18) * mag
    vals = [step * i for i in range(n)]
    return vals, [ui.bn(int(v) if float(v).is_integer() else v, "{:,}") for v in vals]


def base_layout(fig, height=360):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=ui.FONT, size=14, color=ui.INK),
        legend=dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_family=ui.FONT), bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor="#CFDCD3", tickfont=dict(size=13, color=ui.MUTED))
    fig.update_yaxes(gridcolor="#E6EEE8", zeroline=False, tickfont=dict(size=13, color=ui.MUTED))
    return fig


def bangla_week_axis(fig, dates):
    """Put Bangla 'month year' labels on a weekly time axis."""
    ticks = pd.date_range(dates.min(), dates.max(), freq="6MS")
    fig.update_xaxes(tickvals=ticks,
                     ticktext=[f"{ui.BN_MONTHS[d.month - 1]} {ui.bn(d.year)}" for d in ticks])


# ------------------------------------------------------------------
# Sidebar: logo + navigation
# ------------------------------------------------------------------
PAGES = {
    "home": ":material/home: হোম",
    "predict": ":material/monitoring: ডেঙ্গু ঝুঁকি পূর্বাভাস",
    "history": ":material/show_chart: ঐতিহাসিক বিশ্লেষণ",
    "weather": ":material/cloud: আবহাওয়ার তথ্য",
    "model": ":material/stacks: মডেল ও পারফরম্যান্স",
    "aware": ":material/health_and_safety: সচেতনতা ও প্রতিরোধ",
    "about": ":material/info: প্রকল্প সম্পর্কে",
}
keys = list(PAGES)
start_page = st.query_params.get("page", "home")

with st.sidebar:
    st.markdown(f"""
<div class="brand">{ui.shield_logo_svg()}
  <div><div class="brand-name">সুরক্ষা</div>
  <div class="brand-tag">আগাম সতর্কতা, সুস্থ আগামীর প্রত্যয়।</div></div>
</div>""", unsafe_allow_html=True)
    page = st.radio("পাতা", keys, format_func=PAGES.get, label_visibility="collapsed",
                    index=keys.index(start_page) if start_page in keys else 0)
    st.query_params["page"] = page
    st.markdown(f"""
<div class="side-foot">{ui.skyline_svg()}
  <p>📍 চট্টগ্রাম বিভাগের জন্য<br>ডেঙ্গু ঝুঁকি পূর্বাভাস ব্যবস্থা</p>
  <div class="note">একাডেমিক প্রোটোটাইপ। চিকিৎসা বা সরকারি সতর্কবার্তা নয়।</div>
</div>""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Shared pieces used on more than one page
# ------------------------------------------------------------------
def risk_card_html(proba, title, place_line):
    label, color = risk_text(proba)
    return ui.card(title, f"""
{ui.gauge_svg(proba)}
<div class="risk-label" style="color:{color}">{label}</div>
<div class="risk-prob">উচ্চ-ঝুঁকির সম্ভাবনা: <b>{ui.bn(round(proba * 100))}%</b></div>
<p class="note" style="text-align:center">{place_line}</p>""")


def monthly_chart():
    m = weekly.groupby("month").agg(cases=("cases", "mean"), rain=("rain", "mean"))
    labels = [ui.BN_MONTHS[i - 1] for i in m.index]
    fig = go.Figure()
    fig.add_bar(x=labels, y=m["cases"], name="গড় সাপ্তাহিক রোগী", marker_color="#8FD3A8",
                marker_line_width=0, hovertemplate="%{x}: %{y:.0f} জন<extra></extra>")
    fig.add_scatter(x=labels, y=m["rain"], name="গড় সাপ্তাহিক বৃষ্টিপাত (মিমি)", yaxis="y2",
                    mode="lines+markers", line=dict(color=ui.RAIN_BLUE, width=3, shape="spline"),
                    marker=dict(size=8, color="#fff", line=dict(color=ui.RAIN_BLUE, width=2)),
                    hovertemplate="%{x}: %{y:.0f} মিমি<extra></extra>")
    v1, t1 = nice_ticks(m["cases"].max() * 1.1)
    v2, t2 = nice_ticks(m["rain"].max() * 1.1)
    fig.update_layout(yaxis=dict(tickvals=v1, ticktext=t1, range=[0, v1[-1]]),
                      yaxis2=dict(overlaying="y", side="right", tickvals=v2, ticktext=t2,
                                  range=[0, v2[-1]], showgrid=False))
    return base_layout(fig, 340)


# ------------------------------------------------------------------
# Page: Home
# ------------------------------------------------------------------
def page_home():
    X_latest = features_from_week(latest)
    proba, pred_cases = predict(X_latest)
    target_end = latest["week_end"] + pd.Timedelta(days=7)

    main, side = st.columns([2.55, 1], gap="medium")
    with main:
        st.markdown(f"""
<div class="hero">
  <div class="place-chip">📍 চট্টগ্রাম বিভাগ</div>
  {ui.hero_illustration_svg()}
  <div class="hero-copy">
    <h1>সুরক্ষায় স্বাগতম!</h1>
    <p>চট্টগ্রাম বিভাগে আগামী সপ্তাহের ডেঙ্গু ঝুঁকি জানুন এবং সচেতন থাকুন।</p>
    <a class="cta" href="?page=predict" target="_self">ঝুঁকি পূর্বাভাস দেখুন</a>
  </div>
</div>
<div class="tiles">
  <a class="tile" href="?page=predict" target="_self"><div class="ico" style="background:#F1E8FB">🔍</div>
    <div><b>ঝুঁকি পূর্বাভাস</b><span>আগামী সপ্তাহের অনুমান</span></div></a>
  <a class="tile" href="?page=history" target="_self"><div class="ico" style="background:#E6F0FB">📊</div>
    <div><b>ঐতিহাসিক তথ্য</b><span>২০২২ থেকে প্রবণতা</span></div></a>
  <a class="tile" href="?page=weather" target="_self"><div class="ico" style="background:#FFF4DC">🌦️</div>
    <div><b>আবহাওয়ার তথ্য</b><span>তাপমাত্রা, আর্দ্রতা, বৃষ্টি</span></div></a>
  <a class="tile" href="?page=model" target="_self"><div class="ico" style="background:#FDEBDD">🧠</div>
    <div><b>মডেল বিশ্লেষণ</b><span>ব্যবহৃত মডেল ও ফলাফল</span></div></a>
</div>""", unsafe_allow_html=True)

        with st.container(key="card_monthly"):
            st.markdown("<h3 style='font-size:1.25rem;margin:0'>📊 ডেঙ্গু রোগীর সংখ্যা ও বৃষ্টিপাতের প্রবণতা</h3>"
                        "<p class='note' style='margin:0'>মাস অনুযায়ী গড়, ২০২২–২০২৫</p>",
                        unsafe_allow_html=True)
            st.plotly_chart(monthly_chart(), config=PLOT_CONFIG, width="stretch")

        st.markdown(ui.card(
            f"🌱 পূর্বাভাসের ইনপুট (সর্বশেষ সপ্তাহ: {week_range(latest['week_end'])})", f"""
<div class="wx">
  <div><span class="e">🌡️</span><p style="margin:0"><b>সর্বোচ্চ তাপমাত্রা</b><span>{ui.bn(latest['tmax'], '{:.1f}')} °C</span></p></div>
  <div><span class="e">🌙</span><p style="margin:0"><b>সর্বনিম্ন তাপমাত্রা</b><span>{ui.bn(latest['tmin'], '{:.1f}')} °C</span></p></div>
  <div><span class="e">💧</span><p style="margin:0"><b>আর্দ্রতা</b><span>{ui.bn(latest['humidity'], '{:.0f}')} %</span></p></div>
  <div><span class="e">🌧️</span><p style="margin:0"><b>বৃষ্টিপাত</b><span>{ui.bn(latest['rain'], '{:.1f}')} মিমি</span></p></div>
</div>
<p class="note">সপ্তাহের গড় (বৃষ্টিপাত সপ্তাহের মোট)। এই সপ্তাহে ভর্তি রোগী: <b>{ui.bn(int(latest['cases']))} জন</b>।
মডেল শেষ ৪ সপ্তাহের আবহাওয়া ও শেষ ২ সপ্তাহের রোগী সংখ্যা ব্যবহার করে।</p>"""),
            unsafe_allow_html=True)

    with side:
        st.markdown(risk_card_html(
            proba, "আগামী সপ্তাহের ঝুঁকি",
            f"চট্টগ্রাম বিভাগ, {week_range(target_end)}<br>"
            f"অনুমিত রোগী: <b>{ui.bn(round(pred_cases))} জন</b>"), unsafe_allow_html=True)

        row = res_cls.set_index("model").loc[info["classifier"]]
        reg_tab = res_reg.set_index("model")
        mae_ml, mae_base = reg_tab.loc[info["regressor"], "MAE"], reg_tab.loc["Baseline: persistence", "MAE"]
        n_high = int(row["true_pos"] + row["false_neg"])
        st.markdown(ui.card("📈 মডেল পারফরম্যান্স", f"""
<p class="sub" style="margin-bottom:.4rem">{info['classifier']}, ২০২৫ টেস্ট ডেটা</p>
<div class="metric-row">Recall<span class="pill">{row['recall']:.2f}</span></div>
<div class="metric-row">Precision<span class="pill warn">{row['precision']:.2f}</span></div>
<div class="metric-row">F1-score<span class="pill warn">{row['f1']:.2f}</span></div>
<div class="metric-row">ROC-AUC<span class="pill">{row['roc_auc']:.2f}</span></div>
<div class="metric-row">MAE (রোগী/সপ্তাহ)<span class="pill warn">{mae_ml:.1f}</span></div>
<p class="note">টেস্ট সেটে মাত্র {ui.bn(n_high)}টি উচ্চ-ঝুঁকির সপ্তাহ, তাই স্কোর অস্থির।
সরল বেসলাইন ("গত সপ্তাহের মতোই") এর MAE {ui.bn(mae_base, '{:.1f}')}, যা ML মডেলের চেয়ে ভালো।</p>"""),
            unsafe_allow_html=True)

        gaps = (weekly["week_end"].diff().dropna() != pd.Timedelta(days=7)).sum()
        first, last = weekly["week_end"].min(), latest["week_end"]
        st.markdown(ui.card("🗂️ ডেটাসেটের অবস্থা", f"""
<div class="status">✓ ডেটা প্রস্তুত</div>
<p class="note" style="margin-top:0">{ui.bn(len(weekly) + 1)}টি সম্পূর্ণ সপ্তাহ
({ui.BN_MONTHS[first.month - 1]} {ui.bn(first.year)} – {ui.BN_MONTHS[last.month - 1]} {ui.bn(last.year)}),
{'কোনো সপ্তাহ বাদ পড়েনি' if gaps == 0 else f'{ui.bn(gaps)}টি ফাঁক আছে'}।
উৎস: Kaggle (DGHS-ভিত্তিক), বিভাগ-স্তরের রোগী ও আবহাওয়ার তথ্য।</p>"""),
            unsafe_allow_html=True)


# ------------------------------------------------------------------
# Page: Prediction
# ------------------------------------------------------------------
def page_predict():
    st.markdown("## ডেঙ্গু ঝুঁকি পূর্বাভাস")
    st.write("শেষ হওয়া সপ্তাহগুলোর তথ্য দিন, মডেল **পরের সপ্তাহের** ঝুঁকি অনুমান করবে। "
             "সপ্তাহ সোমবার শুরু হয়ে রবিবার শেষ হয়। ডেটাসেট থেকে একটি আসল সপ্তাহ বেছে নিলে ফর্ম নিজে পূরণ হবে, "
             "চাইলে সংখ্যাগুলো বদলে দেখুন।")

    # All weeks we can fill the form with: labelled weeks + the latest (unlabelled) week
    options = pd.concat([weekly, latest.to_frame().T], ignore_index=True)
    options["week_end"] = pd.to_datetime(options["week_end"])
    options = options.drop_duplicates("week_end", keep="first").reset_index(drop=True)

    def label(i):
        r = options.iloc[i]
        tag = " (সর্বশেষ)" if i == len(options) - 1 else ""
        return f"{week_range(r['week_end'])}{tag}"

    i = st.selectbox("সদ্য শেষ হওয়া সপ্তাহ (ডেটাসেট থেকে)", range(len(options)),
                     index=len(options) - 1, format_func=label)
    row = options.iloc[i]

    table = pd.DataFrame(index=[f"{ui.bn(b)} সপ্তাহ আগে" for b in [1, 2, 3, 4]])
    for col in WEATHER:
        table[WEATHER_LABELS[col]] = [float(row[col]), float(row[f"{col}_lag1"]),
                                      float(row[f"{col}_lag2"]), float(row[f"{col}_lag3"])]

    with st.container(key="card_inputs"):
        c1, c2, c3 = st.columns(3)
        last_sunday = c1.date_input("সপ্তাহের শেষ দিন (রবিবার)", value=row["week_end"].date(),
                                    key=f"date_{i}")
        cases_b1 = c2.number_input("ওই সপ্তাহে রোগী", min_value=0, value=int(row["cases"]),
                                   step=1, key=f"c1_{i}")
        cases_b2 = c3.number_input("তার আগের সপ্তাহে রোগী", min_value=0, value=int(row["cases_lag1"]),
                                   step=1, key=f"c2_{i}")
        st.markdown("**শেষ ৪ সপ্তাহের আবহাওয়া** (চট্টগ্রাম বিভাগ)")
        weather_table = st.data_editor(table.round(1), key=f"weather_{i}", width="stretch")

    # ---- Check the inputs ----
    problems = []
    if weather_table.isna().any().any():
        problems.append("আবহাওয়ার কিছু ঘর ফাঁকা।")
    else:
        if (weather_table[WEATHER_LABELS["rain"]] < 0).any():
            problems.append("বৃষ্টিপাত ঋণাত্মক হতে পারে না।")
        hum = weather_table[WEATHER_LABELS["humidity"]]
        if ((hum < 0) | (hum > 100)).any():
            problems.append("আর্দ্রতা ০ থেকে ১০০-এর মধ্যে হতে হবে।")
        if (weather_table[WEATHER_LABELS["tmin"]] > weather_table[WEATHER_LABELS["tmax"]]).any():
            problems.append("কোনো সপ্তাহে সর্বনিম্ন তাপমাত্রা সর্বোচ্চের চেয়ে বেশি।")
    if problems:
        for p in problems:
            st.warning(p)
        return

    # ---- Build one row with exactly the features the model was trained on ----
    x = {}
    for col in WEATHER:
        values = weather_table[WEATHER_LABELS[col]].tolist()
        for b in range(4):
            x[f"{col}_b{b + 1}"] = float(values[b])
    x["cases_b1"], x["cases_b2"] = cases_b1, cases_b2
    ts = pd.Timestamp(last_sunday)
    x["week_of_year"], x["month"] = int(ts.isocalendar().week), ts.month
    proba, pred_cases = predict(pd.DataFrame([x])[info["features"]])
    target_end = ts + pd.Timedelta(days=7)

    st.markdown("### পরের সপ্তাহের পূর্বাভাস")
    left, right = st.columns([1, 1.6], gap="medium")
    with left:
        st.markdown(risk_card_html(proba, "ঝুঁকির মাত্রা", week_range(target_end)),
                    unsafe_allow_html=True)
    with right:
        actual = row.get("cases_next_week", np.nan)
        actual_html = ""
        if pd.notna(actual) and ts == row["week_end"]:
            fair = target_end.year == info["test_target_year"]
            actual_html = (f"<div class='metric-row'>আসলে যা হয়েছিল<span class='pill'>"
                           f"{ui.bn(int(actual))} জন</span></div>"
                           f"<p class='note'>{'এই সপ্তাহ টেস্ট সেটের (২০২৫), তাই তুলনাটি ন্যায্য।' if fair else 'এই সপ্তাহ ট্রেনিং ডেটায় ছিল (২০২২–২০২৪), তাই এটি ন্যায্য পরীক্ষা নয়।'}</p>")
        st.markdown(ui.card("অনুমিত রোগী সংখ্যা", f"""
<div class="metric-row">{info['regressor']}<span class="pill">{ui.bn(round(pred_cases))} জন</span></div>
<div class="metric-row">বেসলাইন: গত সপ্তাহের মতোই<span class="pill">{ui.bn(int(cases_b1))} জন</span></div>
{actual_html}
<p class="note"><b>উচ্চ ঝুঁকি</b> মানে এক সপ্তাহে <b>{ui.bn(round(THRESHOLD))} জনের বেশি</b> রোগী
(২০২২–২০২৪ ট্রেনিং ডেটার ৭৫তম পার্সেন্টাইল)। এটি একটি পরিসংখ্যানগত সীমা, চিকিৎসাগতভাবে যাচাই করা নয়।
২০২৫ টেস্ট ডেটায় সরল বেসলাইনের ভুল (MAE) ML মডেলের চেয়ে কম ছিল, তাই দুটো সংখ্যাই দেখুন।</p>"""),
            unsafe_allow_html=True)

    # ---- Save the result: inputs + outputs in one CSV row (opens in Excel) ----
    result = pd.DataFrame([{
        "input_week_end": ts.date(),
        "forecast_week_end": target_end.date(),
        **x,                                            # every input the model saw
        "high_risk_probability": round(proba, 4),
        "high_risk": proba >= 0.5,
        "high_risk_threshold_cases": THRESHOLD,
        "predicted_cases": round(pred_cases, 1),
        "persistence_baseline_cases": int(cases_b1),
        "classifier": info["classifier"],
        "regressor": info["regressor"],
        "note": "Academic prototype - not a medical or official warning",
    }])
    st.download_button(
        "ফলাফল ডাউনলোড করুন (CSV)",
        data=result.to_csv(index=False).encode("utf-8-sig"),   # utf-8-sig: Excel opens it correctly
        file_name=f"suraksha_forecast_{target_end.date()}.csv",
        mime="text/csv", icon=":material/download:")


# ------------------------------------------------------------------
# Page: History
# ------------------------------------------------------------------
def page_history():
    st.markdown("## ঐতিহাসিক বিশ্লেষণ")
    with st.container(key="card_weekly"):
        st.markdown("#### সাপ্তাহিক ডেঙ্গু রোগী, চট্টগ্রাম বিভাগ")
        fig = go.Figure()
        fig.add_scatter(x=weekly["week_end"], y=weekly["cases"], mode="lines", name="সাপ্তাহিক রোগী",
                        line=dict(color=ui.RISK_RED, width=2.5), fill="tozeroy",
                        fillcolor="rgba(214,69,69,.08)",
                        hovertemplate="%{x|%d %b %Y}: %{y} জন<extra></extra>")
        fig.add_hline(y=THRESHOLD, line_dash="dot", line_color=ui.MUTED,
                      annotation_text=f"উচ্চ-ঝুঁকির সীমা ({ui.bn(round(THRESHOLD))})",
                      annotation_position="top left")
        bangla_week_axis(base_layout(fig, 380), weekly["week_end"])
        st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="card_season"):
        st.markdown("#### মাস অনুযায়ী গড় সাপ্তাহিক রোগী")
        m = weekly.groupby("month")["cases"].mean()
        fig = go.Figure(go.Bar(x=[ui.BN_MONTHS[i - 1] for i in m.index], y=m.values,
                               marker_color=ui.GREEN_SOFT, hovertemplate="%{x}: %{y:.0f}<extra></extra>"))
        st.plotly_chart(base_layout(fig, 320), config=PLOT_CONFIG, width="stretch")
    with c2, st.container(key="card_year"):
        st.markdown("#### বছর অনুযায়ী মোট রোগী")
        y = weekly.groupby("year")["cases"].sum()
        fig = go.Figure(go.Bar(x=[ui.bn(v) for v in y.index], y=y.values, marker_color=ui.GREEN,
                               text=[ui.bn(int(v), "{:,}") for v in y.values], textposition="outside",
                               hovertemplate="%{x}: %{y:,}<extra></extra>"))
        st.plotly_chart(base_layout(fig, 320), config=PLOT_CONFIG, width="stretch")
        st.caption("শুধু সম্পূর্ণ সপ্তাহ গোনা হয়েছে, তাই দৈনিক মোটের চেয়ে সামান্য কম। "
                   "২০২৫ সালে জানুয়ারি থেকে অক্টোবর পর্যন্ত।")
    st.info("২০২৩ সালের প্রাদুর্ভাব অন্য বছরগুলোর চেয়ে অনেক বড় ছিল। প্রতিটি বছর আলাদা আচরণ করে, "
            "তাই মাত্র ৩ বছরের ট্রেনিং ডেটা থেকে মডেলের শেখার সীমাবদ্ধতা আছে।")


# ------------------------------------------------------------------
# Page: Weather
# ------------------------------------------------------------------
def page_weather():
    st.markdown("## আবহাওয়ার তথ্য")
    with st.container(key="card_rain"):
        st.markdown("#### সাপ্তাহিক বৃষ্টিপাত ও ডেঙ্গু রোগী")
        fig = go.Figure()
        fig.add_bar(x=weekly["week_end"], y=weekly["rain"], name="বৃষ্টিপাত (মিমি)",
                    marker_color="rgba(42,134,201,.45)", hovertemplate="%{x|%d %b %Y}: %{y:.0f} মিমি<extra></extra>")
        fig.add_scatter(x=weekly["week_end"], y=weekly["cases"], name="রোগী", yaxis="y2",
                        line=dict(color=ui.RISK_RED, width=2.2), hovertemplate="%{x|%d %b %Y}: %{y} জন<extra></extra>")
        fig.update_layout(yaxis=dict(title="বৃষ্টিপাত (মিমি)", rangemode="tozero"),
                          yaxis2=dict(title="রোগী", overlaying="y", side="right", showgrid=False,
                                      tickmode="auto", rangemode="tozero"))
        bangla_week_axis(base_layout(fig, 380), weekly["week_end"])
        st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch")
        st.caption("বৃষ্টির কয়েক সপ্তাহ পরে রোগী বাড়তে দেখা যায়, তবে এটি শুধু একসাথে ঘটা (correlation), কারণ নয়।")

    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="card_temp"):
        st.markdown("#### তাপমাত্রা ও আর্দ্রতা")
        fig = go.Figure()
        fig.add_scatter(x=weekly["week_end"], y=weekly["tmax"], name="সর্বোচ্চ °C", line=dict(color="#E07B39"))
        fig.add_scatter(x=weekly["week_end"], y=weekly["tmin"], name="সর্বনিম্ন °C", line=dict(color=ui.AMBER_DARK))
        fig.add_scatter(x=weekly["week_end"], y=weekly["humidity"], name="আর্দ্রতা %", yaxis="y2",
                        line=dict(color=ui.RAIN_BLUE, dash="dot"))
        fig.update_layout(yaxis=dict(title="°C"),
                          yaxis2=dict(title="%", overlaying="y", side="right", showgrid=False,
                                      range=[40, 100], tickmode="auto"))
        bangla_week_axis(base_layout(fig, 340), weekly["week_end"])
        st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch")
    with c2, st.container(key="card_corr"):
        st.markdown("#### পরের সপ্তাহের রোগীর সাথে সম্পর্ক")
        rows = []
        for col, name in [("rain", "বৃষ্টিপাত"), ("tmax", "সর্বোচ্চ তাপ"),
                          ("tmin", "সর্বনিম্ন তাপ"), ("humidity", "আর্দ্রতা")]:
            for b, src in enumerate([col, f"{col}_lag1", f"{col}_lag2", f"{col}_lag3"], start=1):
                rows.append((f"{name}, {ui.bn(b)} সপ্তাহ আগে",
                             weekly[src].corr(weekly["cases_next_week"])))
        corr = pd.DataFrame(rows, columns=["feature", "r"]).sort_values("r")
        fig = go.Figure(go.Bar(x=corr["r"], y=corr["feature"], orientation="h",
                               marker_color=[ui.GREEN if v >= 0 else ui.RISK_RED for v in corr["r"]],
                               hovertemplate="%{y}: r = %{x:.2f}<extra></extra>"))
        fig.update_xaxes(range=[-1, 1], title="Pearson r")
        st.plotly_chart(base_layout(fig, 340), config=PLOT_CONFIG, width="stretch")
    st.caption("আবহাওয়ার তথ্য Kaggle ডেটাসেট থেকে (চট্টগ্রাম বিভাগ)। "
               "`src/02_fetch_weather.py` দিয়ে Open-Meteo থেকে চট্টগ্রাম শহরের তথ্য এনে মিলিয়ে দেখা যায়।")


# ------------------------------------------------------------------
# Page: Model results
# ------------------------------------------------------------------
def page_model():
    st.markdown("## মডেল ও পারফরম্যান্স")
    st.markdown(ui.card("কীভাবে পরীক্ষা করা হয়েছে", f"""
<p style="margin:.2rem 0">প্রতিটি সারি এক সপ্তাহ। লক্ষ্য: <b>পরের সপ্তাহে কতজন রোগী</b> (regression) এবং
সেটি <b>উচ্চ-ঝুঁকির সপ্তাহ কিনা</b> (classification, &gt; {ui.bn(round(THRESHOLD))} জন)।</p>
<p style="margin:.2rem 0">সময় অনুযায়ী ভাগ, কোনো shuffle নয়: ট্রেনিং {ui.bn(info['train_target_years'])},
টেস্ট {ui.bn(info['test_target_year'])} (জানুয়ারি–অক্টোবর)। কোন মডেল অ্যাপে যাবে তা ঠিক হয়েছে
২০২৪ সালের validation দিয়ে, টেস্ট ডেটা দেখে নয়।</p>
<p class="note">নির্বাচিত মডেল: {info['classifier']} (ঝুঁকি) এবং {info['regressor']} (রোগী সংখ্যা)।</p>"""),
        unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.3], gap="medium")
    with c1, st.container(key="card_reg"):
        st.markdown("#### রোগী সংখ্যা অনুমান (কম হলে ভালো)")
        st.dataframe(res_reg.round(1), hide_index=True, width="stretch")
        st.markdown("সরল **persistence baseline** (পরের সপ্তাহ = এই সপ্তাহ) সবচেয়ে কম ভুল করেছে। "
                    "অর্থাৎ এই ডেটায় ML মডেল এখনো বেসলাইনকে হারাতে পারেনি। এটি একটি সৎ ও গুরুত্বপূর্ণ ফলাফল।")
    with c2, st.container(key="card_cls"):
        st.markdown("#### উচ্চ-ঝুঁকির সপ্তাহ শনাক্তকরণ")
        st.dataframe(res_cls.round(3), hide_index=True, width="stretch")
        n_pos = int(res_cls.iloc[0][["true_pos", "false_neg"]].sum())
        st.warning(f"২০২৫ টেস্ট সেটে মাত্র **{ui.bn(n_pos)}টি** উচ্চ-ঝুঁকির সপ্তাহ, তাই এই স্কোরগুলো খুব অস্থির। "
                   f"ML মডেল দুটোই ধরেছে (recall ১.০), কিন্তু সীমার ঠিক নিচের অনেক সপ্তাহে ভুল সতর্কতা দিয়েছে।")

    # ---- Which information does the model use? (from src/06_feature_importance.py) ----
    with st.container(key="card_importance"):
        st.markdown("#### মডেল কোন তথ্যের উপর সবচেয়ে বেশি নির্ভর করে?")
        imp_path = REPORT_DIR / "feature_importance.csv"
        if not imp_path.exists():
            st.info("এই চার্ট দেখতে আগে চালান: `python src/06_feature_importance.py`")
        else:
            imp = pd.read_csv(imp_path).sort_values("mae_increase_mean")
            fig = go.Figure(go.Bar(
                x=imp["mae_increase_mean"], y=imp["group_bn"], orientation="h",
                error_x=dict(type="data", array=imp["mae_increase_std"], color=ui.MUTED),
                marker_color=[ui.GREEN if v > 0 else ui.RISK_RED for v in imp["mae_increase_mean"]],
                hovertemplate="%{y}: MAE %{x:+.1f}<extra></extra>"))
            fig.add_vline(x=0, line_color=ui.INK, line_width=1)
            fig.update_xaxes(title="তথ্যটি এলোমেলো করলে MAE কত বাড়ে (রোগী/সপ্তাহ)")
            st.plotly_chart(base_layout(fig, 320), config=PLOT_CONFIG, width="stretch")
            st.markdown(
                f"প্রতিটি তথ্য-গোষ্ঠী ৩০ বার এলোমেলো (shuffle) করে দেখা হয়েছে ২০২৫ টেস্ট ডেটায় "
                f"{info['regressor']}-এর ভুল কতটা বাড়ে (মূল MAE {ui.bn(imp['base_mae'].iloc[0], '{:.1f}')})। "
                "যত বেশি বাড়ে, মডেল তত বেশি সেই তথ্যের উপর নির্ভর করে। **লাল (ঋণাত্মক)** মানে "
                "এলোমেলো করলে ভুল বরং কমেছে, অর্থাৎ ২০২৫ সালে সেই তথ্য মডেলকে সাহায্য করেনি।")
            st.caption("এটি দেখায় মডেল কী ব্যবহার করে, কোনটি ডেঙ্গুর কারণ তা নয়।")

    for fig_name, title in [("regression_test_2025.png", "২০২৫ টেস্ট সেটে সাপ্তাহিক অনুমান"),
                            ("confusion_matrices.png", "Confusion matrix, ২০২৫ টেস্ট সেট")]:
        path = C.FIG_DIR / fig_name
        if path.exists():
            with st.container(key=f"card_{fig_name.split('.')[0]}"):
                st.markdown(f"#### {title}")
                st.image(str(path), width="stretch")


# ------------------------------------------------------------------
# Page: About
# ------------------------------------------------------------------
def page_about():
    st.markdown("## প্রকল্প সম্পর্কে")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(ui.card("সুরক্ষা কী?", """
<p>চট্টগ্রাম বিভাগের আগের সপ্তাহগুলোর ডেঙ্গু রোগী ও আবহাওয়ার তথ্য দেখে পরের সপ্তাহের ঝুঁকি অনুমান করার
একটি মেশিন লার্নিং প্রোটোটাইপ। এটি CSE 466 কোর্সের একটি বিশ্ববিদ্যালয় প্রকল্প।</p>
<p class="note">এটি চিকিৎসা সিদ্ধান্ত বা সরকারি সতর্কবার্তার জন্য ব্যবহার করা যাবে না।</p>"""),
            unsafe_allow_html=True)
        st.markdown(ui.card("ডেটা", """
<p>ডেঙ্গু রোগী ও আবহাওয়া: Kaggle <i>Dengue and Weather Data Bangladesh 2022–2025</i>
(DGHS তথ্যের ভিত্তিতে, CC0)। সময়কাল: জানুয়ারি ২০২২ – অক্টোবর ২০২৫।</p>
<p class="note">রোগী মানে হাসপাতালে ভর্তি হওয়া রিপোর্টেড রোগী। অনেক রোগী কখনো রিপোর্ট হন না।</p>"""),
            unsafe_allow_html=True)
    with c2:
        st.markdown(ui.card("সীমাবদ্ধতা", """
<p style="margin:.2rem 0">• ডেটা পুরো <b>চট্টগ্রাম বিভাগের</b> (কক্সবাজার, কুমিল্লা, নোয়াখালী, ফেনী ইত্যাদি সহ), শুধু শহরের নয়।</p>
<p style="margin:.2rem 0">• "উচ্চ ঝুঁকি" সীমা পরিসংখ্যানগত (ট্রেনিং বছরের ৭৫তম পার্সেন্টাইল), চিকিৎসাগত বা সরকারি নয়।</p>
<p style="margin:.2rem 0">• টেস্ট সেট (২০২৫) ছোট, উচ্চ-ঝুঁকির সপ্তাহ খুবই কম।</p>
<p style="margin:.2rem 0">• রোগী সংখ্যা অনুমানে ML মডেল সরল বেসলাইনকে হারাতে পারেনি।</p>
<p style="margin:.2rem 0">• মডেল শুধু ২০২২–২০২৪ থেকে শিখেছে; নতুন ধরনের প্রাদুর্ভাব ভিন্ন হতে পারে।</p>
<p style="margin:.2rem 0">• সম্পর্ক (correlation) মানেই কারণ (causation) নয়।</p>"""),
            unsafe_allow_html=True)


# ------------------------------------------------------------------
# Page: Awareness and prevention
# Source: WHO fact sheet "Dengue" (21 August 2025),
# https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue
# ------------------------------------------------------------------
def tip_list(items):
    return "".join(f'<p style="margin:.25rem 0">• {t}</p>' for t in items)


def page_aware():
    st.markdown("## সচেতনতা ও প্রতিরোধ")
    st.write("পূর্বাভাসে ঝুঁকি বেশি দেখালে কী করবেন? নিচের তথ্য বিশ্ব স্বাস্থ্য সংস্থার (WHO) "
             "ডেঙ্গু বিষয়ক তথ্যপত্র থেকে সহজ ভাষায় নেওয়া।")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(ui.card("🦟 মশার কামড় থেকে বাঁচুন", tip_list([
            "ডেঙ্গুর মশা (এডিস) <b>দিনের বেলায়</b> কামড়ায়, তাই দিনেও সাবধান থাকুন।",
            "শরীর যতটা সম্ভব ঢেকে রাখে এমন জামা পরুন।",
            "দিনে ঘুমালেও মশারি ব্যবহার করুন।",
            "জানালায় নেট লাগান।",
            "মশা তাড়ানোর লোশন (DEET, Picaridin বা IR3535 যুক্ত), কয়েল বা ভেপোরাইজার ব্যবহার করুন।",
        ])), unsafe_allow_html=True)
        st.markdown(ui.card("🪣 মশার জন্মস্থান নষ্ট করুন", tip_list([
            "বাড়ির পানি রাখার পাত্র <b>সপ্তাহে একবার</b> খালি করে পরিষ্কার করুন এবং ঢেকে রাখুন।",
            "টায়ার, ডাবের খোসা, প্লাস্টিকের পাত্র, ফুলের টব: যেখানে পানি জমে, সেগুলো সরিয়ে ফেলুন।",
            "ময়লা-আবর্জনা নির্দিষ্ট জায়গায় ফেলুন।",
            "প্রতিটি বাড়ি মশার জন্মস্থান কমালে পুরো এলাকার সংক্রমণ কমে।",
        ])), unsafe_allow_html=True)
    with c2:
        st.markdown(ui.card("🤒 সাধারণ লক্ষণ", tip_list([
            "বেশিরভাগ মানুষের লক্ষণ থাকে না বা হালকা থাকে, ১–২ সপ্তাহে সেরে ওঠে।",
            "লক্ষণ থাকলে সাধারণত সংক্রমণের ৪–১০ দিন পরে শুরু হয়, থাকে ২–৭ দিন।",
            "উচ্চ জ্বর, তীব্র মাথাব্যথা, চোখের পেছনে ব্যথা।",
            "পেশি ও গাঁটে ব্যথা, বমিভাব বা বমি, গ্রন্থি ফোলা, শরীরে র‍্যাশ।",
        ])), unsafe_allow_html=True)
        st.markdown(ui.card("🚨 এই লক্ষণ দেখলে দেরি না করে হাসপাতালে যান", tip_list([
            "তীব্র পেট ব্যথা, বারবার বমি।",
            "দ্রুত শ্বাস নেওয়া।",
            "মাড়ি বা নাক দিয়ে রক্ত পড়া; বমি বা পায়খানায় রক্ত।",
            "খুব ক্লান্তি, অস্থিরতা, খুব বেশি পিপাসা।",
            "ফ্যাকাশে ও ঠান্ডা ত্বক, দুর্বল লাগা।",
        ]) + '<p class="note">এই লক্ষণগুলো প্রায়ই জ্বর চলে যাওয়ার পরে আসে, তাই জ্বর কমলেই নিশ্চিন্ত হবেন না। '
            'দ্বিতীয়বার ডেঙ্গু হলে মারাত্মক হওয়ার ঝুঁকি বেশি।</p>'), unsafe_allow_html=True)

    st.markdown(ui.card("💊 ডেঙ্গু হলে", tip_list([
        "বিশ্রাম নিন এবং প্রচুর পানি ও তরল পান করুন।",
        "ব্যথা বা জ্বরের জন্য প্যারাসিটামল ব্যবহার করা যায়।",
        "আইবুপ্রোফেন বা অ্যাসপিরিনের মতো ওষুধ এড়িয়ে চলুন, এগুলো রক্তপাতের ঝুঁকি বাড়ায়।",
        "মারাত্মক লক্ষণের দিকে নজর রাখুন এবং যত দ্রুত সম্ভব ডাক্তারের সাথে যোগাযোগ করুন।",
    ]) + '<p class="note">উৎস: World Health Organization, "Dengue" fact sheet, ২১ আগস্ট ২০২৫। '
        'এই অ্যাপ চিকিৎসা পরামর্শ দেয় না; অসুস্থ হলে ডাক্তারের পরামর্শ নিন।</p>'),
        unsafe_allow_html=True)


{"home": page_home, "predict": page_predict, "history": page_history,
 "weather": page_weather, "model": page_model, "aware": page_aware,
 "about": page_about}[page]()
