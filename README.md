# সুরক্ষা (Suraksha): Dengue Risk Prediction System for Chattogram

*আগাম সতর্কতা, সুস্থ আগামীর প্রত্যয়।*

A machine learning project (CSE 466) that estimates **next week's** dengue risk for
**Chattogram division**, Bangladesh, using past dengue cases and weather data,
with a Bangla Streamlit dashboard.

> This is an academic prototype. It is **not** a medical or official warning tool.

## Project status
- [x] Week 1: Project setup, data inspection and weekly dataset scripts
- [x] Week 2: EDA and feature checks (`src/04_first_eda.py`)
- [x] Week 3: Model training and evaluation (baselines, LR, DT, RF) - `src/05_train_models.py`
- [x] Week 4a: Streamlit app "সুরক্ষা" - `app/app.py` + `app/ui.py`
- [x] Week 4a+: Awareness page (WHO advice in Bangla) and CSV download of a forecast
- [ ] Week 4b: Report and presentation

## Data
| Data | Source | Licence |
|---|---|---|
| Daily dengue cases + weather, by division (2022-01-01 to 2025-10-31) | [Kaggle: Dengue and Weather Data Bangladesh 2022–2025](https://www.kaggle.com/datasets/brownsugar297/dengue-and-weather-data-bangladesh-20222025) (based on DGHS data) | CC0 |
| Daily weather for Chattogram city (optional check) | [Open-Meteo Historical Weather API](https://open-meteo.com/) (ERA5) | CC BY 4.0 |

**Limitation:** Public data is available at the division level, not for Chattogram city only.
Put the Kaggle file in `data/raw/dengue_bangladesh.csv` (raw data is not uploaded to GitHub).

## Folder structure
```
dengue-risk-chattogram/
├── .streamlit/config.toml         # app colours (green theme)
├── data/
│   ├── raw/                       # dengue_bangladesh.csv (not on GitHub)
│   └── processed/                 # weekly dataset + latest week
├── src/
│   ├── config.py                  # all settings (file name, column names, date format)
│   ├── 01_inspect_data.py         # look at the raw data
│   ├── 02_fetch_weather.py        # download Open-Meteo weather (optional check)
│   ├── 03_build_weekly_dataset.py # daily -> weekly + lag features + latest week
│   ├── 04_first_eda.py            # first plots
│   ├── 05_train_models.py         # baselines + models, metrics, saved models
│   └── 06_feature_importance.py   # which features the model uses (permutation importance)
├── app/
│   ├── app.py                     # Streamlit app: pages and logic
│   └── ui.py                      # design: colours, CSS, illustrations, Bangla numbers
├── models/                        # saved models + model_info.json
├── reports/                       # results tables + figures
├── PROJECT_CONTEXT.md             # full project summary (for report / future work)
└── requirements.txt
```

## How to run
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python src/01_inspect_data.py
python src/02_fetch_weather.py        # optional, needs internet
python src/03_build_weekly_dataset.py
python src/04_first_eda.py
python src/05_train_models.py         # trains, evaluates, saves models/
python src/06_feature_importance.py   # feature-group importance on the 2025 test set
streamlit run app/app.py              # opens the app in your browser
```

## Methods
- Weekly data (Mon–Sun), lag features: weather 1–4 weeks, cases 1–2 weeks before the target week
- Time-based split, no shuffling: models chosen on validation year 2024 (trained 2022–2023),
  final models trained on 2022–2024 and tested once on 2025 (Jan–Oct)
- "High risk" = next week's cases above the 75th percentile of **training** data (606 cases/week)
- Baselines first (persistence, most common class), then Logistic Regression, Decision Tree, Random Forest
- Metrics: Precision, Recall, F1, ROC-AUC, confusion matrix; MAE and RMSE for case counts

## Results (test set: 2025, 43 weeks, only 2 high-risk weeks)
| Case count model | MAE | RMSE |
|---|---|---|
| Baseline: persistence | 34.8 | 57.3 |
| Linear Regression | 51.5 | 73.6 |
| Random Forest Regressor | 63.9 | 97.1 |

The simple persistence baseline beat both ML regressors. The Random Forest classifier
caught both high-risk weeks (recall 1.00) but gave 6 false alarms (precision 0.25, F1 0.40).
With only 2 positive test weeks, these classification scores are very unstable.

**Feature importance** (`src/06_feature_importance.py`, permutation of feature groups,
30 repeats, 2025 test set): shuffling past case counts raises the Random Forest
Regressor's MAE by about 183 cases/week, while shuffling any weather group changes it
by less than 8 (and slightly lowers it). On this data the model relies almost only on
recent case counts, which explains why the persistence baseline is so hard to beat.
