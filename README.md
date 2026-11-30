<div align="center">

# 🛡️ সুরক্ষা | SURAKSHA

### Machine Learning-Based Dengue Risk Prediction System for Chattogram Division

**আগাম সতর্কতা, সুস্থ আগামীর প্রত্যয়।**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.51.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Project](https://img.shields.io/badge/CSE%20466-Academic%20Project-14532D)](#project-overview)
[![Region](https://img.shields.io/badge/Region-Chattogram%20Division-2A86C9)](#study-area--data)

</div>

---

## 📌 Project Overview

**সুরক্ষা (Suraksha)** is a machine-learning-based dengue risk prediction prototype developed for **Chattogram Division, Bangladesh**. It uses historical dengue patient counts and weather observations to estimate:

1. **Next-week dengue risk** — the probability that the upcoming week will be classified as high risk.
2. **Next-week dengue cases** — the estimated number of reported patients for the upcoming week.

The project combines data inspection, weekly aggregation, time-aware feature engineering, model training, evaluation, feature-importance analysis, and a Bangla-language Streamlit dashboard.

> **Important:** This is an academic research prototype, not a medical diagnostic system or an official public-health warning service. The data represents the **Chattogram Division**, not Chattogram City alone.

## ✨ Project at a Glance

| Component | Implementation |
|---|---|
| Study area | Chattogram Division, Bangladesh |
| Data period | 1 January 2022 – 31 October 2025 |
| Processed weekly dataset | 194 labelled weekly observations |
| Prediction horizon | 1 week ahead |
| Input features | 20 engineered features |
| Classification model | Random Forest Classifier |
| Regression model | Random Forest Regressor |
| High-risk threshold | More than 606 cases/week |
| Final holdout evaluation | 2025 — 43 weeks |
| Web application | Bangla Streamlit dashboard — 7 pages |

---

## 🖥️ Dashboard Preview

<p align="center">
  <img src="docs/screenshot_home.png" alt="সুরক্ষা Streamlit dashboard home page" width="96%">
</p>

<p align="center"><em>Home dashboard preview — the application provides interactive prediction, historical analysis, weather analysis, model evaluation, awareness and project-information pages.</em></p>

> **Screenshot note:** This is a visual preview of the home page captured earlier. The evaluation tables below are based on the current committed result files in `reports/`.

### Dashboard Pages

| Page | Main functionality |
|---|---|
| 🏠 **হোম — Home** | Project overview, next-week risk gauge, monthly dengue/rainfall chart, latest weather inputs and model-performance summary |
| 🔍 **ডেঙ্গু ঝুঁকি পূর্বাভাস — Prediction** | Select a completed week, edit recent weather/case inputs, validate input values and generate a one-week forecast |
| 📈 **ঐতিহাসিক বিশ্লেষণ — Historical Analysis** | Weekly case trends, high-risk threshold, monthly patterns and yearly totals |
| 🌦️ **আবহাওয়ার তথ্য — Weather Analysis** | Rainfall, temperature, humidity and lag-correlation analysis |
| 🧠 **মডেল ও পারফরম্যান্স — Model Performance** | Classification/regression results, confusion matrices, test predictions and permutation feature importance |
| 🛡️ **সচেতনতা ও প্রতিরোধ — Awareness & Prevention** | Bangla dengue-prevention guidance, symptoms and warning signs based on WHO information |
| ℹ️ **প্রকল্প সম্পর্কে — About** | Project purpose, data source, scope, limitations and disclaimer |

The prediction page also provides a **CSV download** containing the selected input values and forecast outputs.

---

## 🏗️ System Architecture

The following diagram represents the workflow implemented in this repository.

```mermaid
flowchart TD
    A["Kaggle dengue and weather dataset"] --> B["Inspect and validate raw data"]
    B --> C["Filter Chattogram Division"]
    C --> D["Daily-to-weekly aggregation"]
    D --> E["Lag feature engineering"]
    E --> F["Chronological model development"]

    F --> G["Validation cycle<br/>Train: 2022–2023<br/>Validate: 2024"]
    G --> H["Select classifier and regressor"]

    H --> I["Final training<br/>2022–2024"]
    I --> J["Unseen holdout test<br/>2025"]
    I --> K["Save trained models<br/>.joblib + model_info.json"]

    J --> L["Evaluation reports<br/>Metrics and figures"]
    K --> M["Bangla Streamlit dashboard"]
    M --> N["High-risk probability"]
    M --> O["Predicted next-week cases"]
    M --> P["Download forecast CSV"]
```

### Model Architecture

The prediction system uses two separate Random Forest models because it solves two different machine-learning tasks.

```mermaid
flowchart TD
    A["20 engineered input features"] --> B["Random Forest Classifier<br/>300 decision trees"]
    A --> C["Random Forest Regressor<br/>300 decision trees"]

    B --> D["Probability of high-risk week"]
    D --> E{"Probability ≥ 0.50?"}
    E --> F["High-risk classification"]

    C --> G["Estimated next-week patient count"]

    F --> H["Streamlit prediction dashboard"]
    G --> H
```

**Model clarification:** The current repository does **not** implement a Transformer, Transformer Encoder/Decoder, or self-attention architecture. The implemented prediction models are Random Forest models. The diagrams above describe the actual code rather than an unimplemented architecture.

### Prediction Tasks

| Task | Target | Model output |
|---|---|---|
| Classification | Whether next week's cases exceed the training-derived high-risk threshold | High-risk probability and predicted class |
| Regression | Number of dengue patients in the next week | Estimated patient count |

The classifier uses a probability cutoff of **0.50** to assign its predicted class. This is different from the **606 cases/week** threshold used to define the high-risk target label.

---

## 🧩 Data Processing & Feature Engineering

### Data Source

The main dataset is **[Dengue and Weather Data Bangladesh 2022–2025](https://www.kaggle.com/datasets/brownsugar297/dengue-and-weather-data-bangladesh-20222025)** from Kaggle, based on DGHS data.

The dataset contains daily dengue patient counts and weather information by administrative division. The model uses the Chattogram Division records.

| Variable | Description | Weekly aggregation |
|---|---|---|
| `Patients` | Reported dengue patients | Sum |
| `rainfall` | Rainfall | Sum |
| `max temp` | Maximum temperature | Mean |
| `min temp` | Minimum temperature | Mean |
| `humidity` | Relative humidity | Mean |

The weekly dataset uses **Monday–Sunday weeks** and keeps complete weeks. The final target is the number of patients in the following week.
### Feature Engineering

Each prediction is based on **20 features**:

| Feature group | Variables | Number of features |
|---|---|---:|
| Rainfall history | Rainfall from 1–4 weeks before the target | 4 |
| Maximum temperature history | Maximum temperature from 1–4 weeks before the target | 4 |
| Minimum temperature history | Minimum temperature from 1–4 weeks before the target | 4 |
| Humidity history | Humidity from 1–4 weeks before the target | 4 |
| Previous dengue cases | Cases from 1–2 weeks before the target | 2 |
| Seasonal indicators | Week of year and month | 2 |
| **Total** | | **20** |

### Feature Timeline

```mermaid
flowchart LR
    A["4 weeks before"] --> B["3 weeks before"]
    B --> C["2 weeks before"]
    C --> D["1 week before"]
    D --> E["Forecast target week"]

    A --- F["Weather history"]
    B --- F
    C --- F
    D --- F

    C --- G["Previous case history"]
    D --- G
```

Only information available before the target week is used as model input. The target is always **the following week's patient count**.

### Data Leakage Prevention

- The dataset is split chronologically; the rows are **not shuffled**.
- The high-risk threshold is calculated from training data only.
- Model selection is performed using the 2024 validation year.
- The final 2025 test period is kept separate and used for final evaluation.
- Scaling for Logistic Regression is included inside a scikit-learn Pipeline.

---

## 🤖 Model Development

### Classification Models

- Persistence baseline
- Most-common-class baseline
- Logistic Regression
- Decision Tree
- Random Forest Classifier

### Regression Models

- Persistence baseline
- Linear Regression
- Random Forest Regressor

### Training and Evaluation Strategy

| Stage | Data period | Purpose |
|---|---|---|
| Model training for validation | 2022–2023 | Fit candidate models |
| Validation | 2024 | Select the classifier and regressor |
| Final model training | 2022–2024 | Train the selected models |
| Final testing | 2025 | Evaluate on unseen weeks |

The final high-risk threshold is the **75th percentile of next-week cases in the 2022–2024 training data**, equal to **606 cases per week**. This is a statistical project threshold, not a clinical or government-defined risk level.

---

## 📊 Experimental Results

### 1. Classification — 2025 Test Set

<em>43 test weeks; only 2 actual high-risk weeks.</em>

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Persistence baseline | 1.000 | 0.500 | 0.667 | 0.951 |
| Most common class | 0.000 | 0.000 | 0.000 | — |
| Logistic Regression | 0.286 | 1.000 | 0.444 | 0.988 |
| Decision Tree | 0.250 | 1.000 | 0.400 | 0.927 |
| **Random Forest** | **0.286** | **1.000** | **0.444** | **0.988** |

The selected Random Forest classifier detected both high-risk weeks (**recall = 1.00**) but also produced **5 false-positive alerts**. Since there were only two positive weeks in the test set, these scores are highly sensitive to individual predictions and should not be interpreted as proof of reliable early-warning performance.

### 2. Regression — 2025 Test Set

| Model | MAE (cases/week) | RMSE (cases/week) |
|---|---:|---:|
| **Persistence baseline** | **34.8** | **57.3** |
| Linear Regression | 51.5 | 73.6 |
| Random Forest Regressor | 63.9 | 97.1 |

**Key finding:** The simple persistence baseline — using the latest known week's case count as the next-week estimate — achieved lower MAE and RMSE than both machine-learning regressors on the 2025 test set. This is an important result and is reported transparently.

### 3. Confusion Matrices

<p align="center">
  <img src="reports/figures/confusion_matrices.png" alt="Classification confusion matrices on the 2025 test set" width="100%">
</p>

### 4. Regression Predictions

<p align="center">
  <img src="reports/figures/regression_test_2025.png" alt="Actual and predicted dengue cases on the 2025 test set" width="96%">
</p>

### 5. Feature Importance — Permutation Analysis

The feature-importance experiment shuffles each feature group **30 times** on the 2025 test set and measures the change in the Random Forest Regressor's MAE. A larger positive increase means the model depended more on that group.

<p align="center">
  <img src="reports/figures/feature_importance.png" alt="Permutation feature importance for the Random Forest Regressor" width="92%">
</p>

| Feature group | Mean MAE increase after shuffling |
|---|---:|
| Previous dengue cases (1–2 weeks) | **+182.9 ± 25.7** |
| Seasonal indicators | +0.8 ± 0.8 |
| Humidity (1–4 weeks) | −2.0 ± 1.3 |
| Rainfall (1–4 weeks) | −4.8 ± 2.3 |
| Maximum temperature (1–4 weeks) | −5.4 ± 3.6 |
| Minimum temperature (1–4 weeks) | −7.5 ± 2.8 |

**Interpretation:** The fitted regressor relies heavily on recent dengue case counts. Shuffling the weather feature groups did not increase test error in this experiment. This describes what the model used on this test set; it does **not** establish the causes of dengue transmission.

### 6. Exploratory Data Analysis

<details>
<summary><strong>View EDA graphs</strong></summary>

#### Weekly dengue cases and rainfall

<p align="center">
  <img src="reports/figures/cases_and_rain.png" alt="Weekly dengue cases and rainfall" width="96%">
</p>

#### Average weekly cases by month

<p align="center">
  <img src="reports/figures/cases_by_month.png" alt="Average weekly dengue cases by month" width="88%">
</p>

#### Lag-feature correlations with next-week cases

<p align="center">
  <img src="reports/figures/lag_correlation.png" alt="Lag feature correlations with next-week dengue cases" width="88%">
</p>

</details>

---

## ⚠️ Scope & Limitations

1. **Division-level data:** The dataset represents Chattogram Division, including districts beyond Chattogram City. It must not be described as city-only data.
2. **Reported cases:** The patient counts represent reported hospital cases; under-reporting may exist.
3. **Limited history:** The model has only a few years of historical observations, including an unusually large outbreak in 2023.
4. **Small test sample:** The 2025 test set contains only two high-risk weeks, making classification metrics unstable.
5. **Baseline performance:** The persistence baseline outperformed the machine-learning regressors on the final test set.
6. **Statistical threshold:** The 606-case threshold is calculated from training data and is not an official or medically validated threshold.
7. **Weather limitations:** The model uses weather variables from the Kaggle dataset. The optional Open-Meteo download is a separate city-level comparison and is not used as the model's training input.
8. **Unobserved factors:** Population, sanitation, mosquito density, public-health interventions and other relevant variables are not included.
9. **Correlation is not causation:** Statistical associations do not prove that a weather variable causes dengue cases.

---

## 🚀 Run the Project Locally

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd dengue-risk-prediction-chattogram
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the raw dataset

Download the Kaggle dataset and place the CSV file at:

```text
data/raw/dengue_bangladesh.csv
```

The raw dataset is not included in this repository. Check the column names and date format using the first pipeline script before building the weekly dataset.

### 5. Run the data and model pipeline

```bash
python src/01_inspect_data.py
python src/02_fetch_weather.py
python src/03_build_weekly_dataset.py
python src/04_first_eda.py
python src/05_train_models.py
python src/06_feature_importance.py
```

`02_fetch_weather.py` is optional. It downloads historical Chattogram City weather from Open-Meteo for comparison; those downloaded values are not used by the current model pipeline.

### 6. Launch the dashboard

```bash
streamlit run app/app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

### Pipeline Scripts

| Script | Purpose | Main output |
|---|---|---|
| `01_inspect_data.py` | Inspect raw data, columns, dates and missing values | Console report |
| `02_fetch_weather.py` | Optional Open-Meteo weather download | `data/raw/openmeteo_chattogram.csv` |
| `03_build_weekly_dataset.py` | Filter Chattogram, aggregate weekly data and create lag features | `chattogram_weekly.csv`, `chattogram_latest_week.csv` |
| `04_first_eda.py` | Generate exploratory data-analysis figures | `reports/figures/` |
| `05_train_models.py` | Train, validate, test and save models | `models/`, result CSVs and evaluation figures |
| `06_feature_importance.py` | Run grouped permutation-importance analysis | `feature_importance.csv` and `feature_importance.png` |

---

## 📁 Repository Structure

```text
dengue-risk-prediction-chattogram/
│
├── app/
│   ├── app.py                         # Streamlit app and application logic
│   └── ui.py                          # UI theme, CSS, SVG illustrations and helpers
│
├── data/
│   ├── raw/                           # Raw Kaggle CSV (download separately)
│   └── processed/
│       ├── chattogram_weekly.csv      # Weekly labelled dataset
│       └── chattogram_latest_week.csv # Latest week for forecasting
│
├── deploy/
│   ├── DEPLOY_GUIDE.md                # Deployment instructions
│   ├── pin_requirements.py            # Pin local package versions
│   └── landing/
│       └── index.html                 # Optional Vercel landing page
│
├── docs/
│   └── screenshot_home.png            # Dashboard screenshot
│
├── models/
│   ├── classifier.joblib              # Saved Random Forest classifier
│   ├── regressor.joblib               # Saved Random Forest regressor
│   └── model_info.json                # Selected models, features and threshold
│
├── reports/
│   ├── figures/
│   │   ├── cases_and_rain.png
│   │   ├── cases_by_month.png
│   │   ├── confusion_matrices.png
│   │   ├── feature_importance.png
│   │   ├── lag_correlation.png
│   │   └── regression_test_2025.png
│   ├── feature_importance.csv
│   ├── results_classification.csv
│   ├── results_regression.csv
│   └── test_predictions.csv
│
├── src/
│   ├── config.py
│   ├── 01_inspect_data.py
│   ├── 02_fetch_weather.py
│   ├── 03_build_weekly_dataset.py
│   ├── 04_first_eda.py
│   ├── 05_train_models.py
│   └── 06_feature_importance.py
│
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── PROJECT_CONTEXT.md
└── README.md
```

---

## 🌐 Deployment

The application is built with Streamlit and is intended to run on **Streamlit Community Cloud**.

- **Main application file:** `app/app.py`
- **Deployment guide:** [`deploy/DEPLOY_GUIDE.md`](deploy/DEPLOY_GUIDE.md)
- **Optional landing page:** `deploy/landing/index.html`

The optional Vercel landing page embeds the Streamlit application. Before deploying it, replace the placeholder `APP_URL` in `deploy/landing/index.html` with the actual Streamlit Community Cloud URL.

> No verified public deployment URL is included in this repository yet. Add the final live URL here after deployment.

---

## 👥 Team Members

| No. | Name | Student ID |
|:---:|---|:---:|
| 1 | **MOHAMMAD MOINUL ISLAM** | `233016212` |
| 2 | **ASSAD ALI CHOWDHURY** | `233009912` |
| 3 | **MOHAMMAD RIMON** | `233016912` |

---

## 📚 References & Data Sources

1. **Kaggle Dataset:** [Dengue and Weather Data Bangladesh 2022–2025](https://www.kaggle.com/datasets/brownsugar297/dengue-and-weather-data-bangladesh-20222025) — based on DGHS data; dataset licence stated as CC0.
2. **Open-Meteo:** [Historical Weather API](https://open-meteo.com/) — optional historical weather comparison for Chattogram City.
3. **World Health Organization:** [Dengue and severe dengue — Fact sheet](https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue) — awareness and prevention information used in the dashboard.

---

<div align="center">

**সুরক্ষা | Suraksha**  
*আগাম সতর্কতা, সুস্থ আগামীর প্রত্যয়।*

</div>
