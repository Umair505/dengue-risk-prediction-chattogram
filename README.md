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

