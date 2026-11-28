# PROJECT CONTEXT: সুরক্ষা (Suraksha) Dengue Risk Prediction System

Last updated: 28 November 2026. Paste this file into a new chat to continue the project
without starting from zero.

## 1. Who and what
- **Student:** university student learning AI/ML (Python, Pandas, scikit-learn, Streamlit).
  Prefers explanations in Bangla/Banglish; academic writing and code in English.
- **Course:** CSE 466 project on a real Chattogram problem. Selected **Problem 7: Dengue and
  Mosquito-Related Health Risk** (personal motivation: two friends, including best friend, had dengue).
- **Title used:** Machine Learning-Based Dengue Risk Prediction System for Chattogram
  (scope is honestly stated as Chattogram **division**).
- **App name:** সুরক্ষা — tagline "আগাম সতর্কতা, সুস্থ আগামীর প্রত্যয়।"
- **Goals:** (1) finish project + demo + report in about one month, (2) GitHub/CV portfolio,
  (3) explore a possible research paper without overclaiming.

## 2. Current status
| Item | Status |
|---|---|
| Real dataset obtained and verified | Done |
| Weekly dataset + lag features (no leakage) | Done |
| EDA figures | Done |
| Baselines + LR, DT, RF (classification) and LR, RF (regression) | Done, reproducible (random_state=42) |
| Model selection on a validation year | Done (2024) |
| Final test on unseen year | Done (2025, used once) |
| Bangla Streamlit app "সুরক্ষা", 6 pages | Done, tested in a browser, no errors |
| Team patches for members 2 and 3 | Ready (not yet applied/committed by them) |
| Bangla project guide + viva Q&A PDF | Done (`Suraksha_Project_Guide.pdf`, 27 pages) |
| Academic report | **Not started** |
| Presentation / viva preparation | **Not started** |
| Research extension | Not started (ideas in section 9) |

## 3. Data
- **Source:** Kaggle "Dengue and Weather Data Bangladesh 2022–2025" (brownsugar297), CC0,
  based on DGHS reports. File: `data/raw/dengue_bangladesh.csv`.
- **Shape:** 11,200 rows = 8 divisions x 1,400 days. Columns: `date, division, Patients,
  max temp, min temp, rainfall, humidity`. No missing values.
- **Dates:** month/day/year (e.g. 1/13/2022), confirmed (first part never exceeds 12).
  Range 2022-01-01 to 2025-10-31. Chattogram has all 1,400 days (0 missing).
- **Chattogram division daily cases:** total 79,528; mean 56.8/day; max 547/day; 294 zero days.
- **Weekly dataset** (`data/processed/chattogram_weekly.csv`): weeks end Sunday, only complete
  weeks, 194 usable rows (2022: 47, 2023: 53, 2024: 52, 2025: 42) after lags/target.
  Cases and rain are weekly sums; temperatures and humidity are weekly means.
- **Latest week** (`chattogram_latest_week.csv`): week ending 2025-10-26 (716 cases), saved
  without a target so the app can make a real forecast for 27 Oct – 2 Nov 2025.
- **Yearly totals (complete weeks):** 2022: 8,944 · 2023: 44,793 · 2024: 15,532 · 2025 (Jan–Oct): 8,991.
  Peak week: 3,140 cases (week ending 2023-09-24).
- **Seasonality (mean weekly values by month):** rainfall peaks June–August (99–117 mm/week);
  cases peak September–November (932–1,138/week). Cases rise a few weeks to months after the rain.
- **Strongest correlations with next week's cases:** cases 1 week before (r = 0.94), 2 weeks
  before (0.88); then humidity and minimum temperature 3–4 weeks before (r ≈ 0.39–0.46).
  Correlation is not causation.
- **Open-Meteo** (`src/02_fetch_weather.py`) downloads Chattogram city weather for an optional
  comparison; it is not used by the models.

## 4. Method (src/05_train_models.py)
- **Unit:** one row = week t. **Targets:** cases in week t+1 (regression) and whether
  week t+1 is high risk (classification).
- **Features (20):** rain/tmax/tmin/humidity for 1–4 weeks before the target (`*_b1..b4`),
  cases 1–2 weeks before (`cases_b1, cases_b2`), `week_of_year`, `month`. `year` excluded.
- **High-risk threshold:** 75th percentile of next-week cases in the training weeks only.
  Final value **606 cases/week** (validation run: 700). Statistical, not medical.
- **Split by the target week's year, never shuffled:**
  validation = train 2022–2023, evaluate 2024 → choose models;
  final = train 2022–2024, test 2025 (once).
- **Leakage controls:** threshold from training data; scaling inside a Pipeline; model choice
  on validation year, not test year; only past values as features.
- **Models:** baselines (persistence = next week same as this week; most common class),
  Logistic Regression (scaled, class_weight balanced), Decision Tree (depth 3, balanced),
  Random Forest (300 trees, min_samples_leaf 3, balanced); Linear Regression, Random Forest Regressor.

## 5. Results (real, reproduced twice with identical numbers)
**Validation 2024 (52 weeks, 10 high-risk):**
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Persistence baseline | 0.900 | 0.9 | 0.900 | 0.993 |
| Logistic Regression | 0.875 | 0.7 | 0.778 | 0.979 |
| Decision Tree | 0.818 | 0.9 | 0.857 | 0.926 |
| Random Forest | 0.818 | 0.9 | 0.857 | 0.995 |
Regression MAE: persistence 53.3, Linear 82.3, RF 67.1 → chosen: Random Forest (both tasks).

**Test 2025 (43 weeks, only 2 high-risk):**
| Model | Precision | Recall | F1 | ROC-AUC | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| Persistence baseline | 1.000 | 0.5 | 0.667 | 0.951 | 1 | 0 | 1 |
| Most common class | 0.000 | 0.0 | 0.000 | – | 0 | 0 | 2 |
| Logistic Regression | 0.286 | 1.0 | 0.444 | 0.988 | 2 | 5 | 0 |
| Decision Tree | 0.250 | 1.0 | 0.400 | 0.927 | 2 | 6 | 0 |
| Random Forest | 0.250 | 1.0 | 0.400 | 0.976 | 2 | 6 | 0 |

| Regression | MAE | RMSE |
|---|---|---|
| Persistence baseline | 34.8 | 57.3 |
| Linear Regression | 51.5 | 73.6 |
| Random Forest Regressor | 63.9 | 97.1 |

**Honest interpretation:**
- No ML model beat the persistence baseline on case counts in 2024 or 2025.
- ML classifiers caught both 2025 high-risk weeks but raised false alarms on several weeks just
  below the 606 threshold (2025 hovered around 580–606 in Sept–Oct).
- With 2 positive test weeks, classification scores are unstable; they must not be presented as
  strong performance. Most predictive power comes from recent case counts (autocorrelation).
- **App forecast** for 27 Oct – 2 Nov 2025: high-risk probability 95%, predicted 809 cases
  (persistence says 716). Actual value unknown in the dataset.

## 6. The app (app/app.py + app/ui.py)
Design follows the student's reference image: green/mint theme, Bangla font (Hind Siliguri),
left sidebar with shield logo, hero banner (port cranes, hills, shield with crossed mosquito,
original SVG art), Bangla digits and months. Deliberate honest changes from the reference
image: "চট্টগ্রাম বিভাগ" instead of "শহর"; real metrics instead of a fake 0.92 accuracy;
forecast for the week after the data ends instead of "today"; non-functional search bar and
notification icons left out.

Pages (sidebar menu, also reachable by `?page=` links):
1. **হোম** – hero, quick links, monthly cases vs rainfall chart, latest week's weather,
   risk gauge for next week, model performance card, dataset status card.
2. **ডেঙ্গু ঝুঁকি পূর্বাভাস** – pick any real week (or edit numbers), input checks,
   gauge + predicted cases vs persistence baseline; shows the actual value and whether the week
   is a fair test (2025) or was in training.
3. **ঐতিহাসিক বিশ্লেষণ** – weekly cases with threshold line, monthly pattern, yearly totals.
4. **আবহাওয়ার তথ্য** – rainfall vs cases, temperature and humidity, lag correlations.
5. **মডেল ও পারফরম্যান্স** – method summary, both results tables, test plot, confusion matrices.
6. **প্রকল্প সম্পর্কে** – purpose, data, limitations, disclaimer.

Tested: all 6 pages render with zero exceptions (Streamlit AppTest + Chromium screenshots).

## 7. Changes made in the 28 Nov 2026 session
- Verified the whole pipeline end-to-end with the real CSV; results identical to the earlier run.
- `config.py`: added `DATE_FORMAT = "%m/%d/%Y"`; `01` and `03` now parse dates explicitly.
- `03_build_weekly_dataset.py`: also saves `chattogram_latest_week.csv` for the live forecast.
- New Bangla app design (`app/app.py` rewritten, new `app/ui.py`), `.streamlit/config.toml`.
- `plotly` added to `requirements.txt`; README and status updated.

## 8. Limitations (use in report and viva)
- Division-level data (includes Cox's Bazar, Cumilla, Noakhali, Feni, etc.), not city-level.
- Reported hospital admissions only; under-reporting is likely.
- Only ~3 years of training data; 2023 was an unusually large outbreak.
- Test year small with very few high-risk weeks.
- Threshold is statistical, not clinical/official.
- Weather comes from the Kaggle file (station details not documented); Open-Meteo check optional.
- Models trained on 2022–2024 only; not refit on 2025 for the live forecast.
- Correlation ≠ causation; no entomological, sanitation or population data.

## 9. Next steps
**For the university deadline (priority):**
1. Write the report: Introduction/motivation → Related work (5–8 real papers) → Data →
   Method (split, threshold, leakage controls) → Results (tables above, figures in
   `reports/figures/`) → Discussion (why persistence wins) → Limitations → Conclusion.
2. Presentation (8–10 slides) + live demo of the app; rehearse viva answers:
   why time-based split, why baseline, why 75th percentile, why recall matters, why division.
3. Push to GitHub (raw CSV stays out via `.gitignore`), add screenshots to README.

**Possible research extension (not yet novel; needs literature review):**
- Rolling-origin (walk-forward) evaluation across many weeks instead of one test year.
- Compare all 8 divisions (more data, cross-division generalisation).
- Forecast 2–4 weeks ahead, where persistence becomes weaker and weather lags may help.
- Models without case lags to measure what weather alone adds.
- Poisson/negative binomial or seasonal baselines (e.g. SARIMA) as stronger comparisons.
- SHAP explanations of lagged weather effects.
Publication is not promised; the current finding (baseline ≥ ML at 1-week horizon) is
honest and can be framed as a careful benchmark if extended rigorously.

## 10. Team contributions (group project, every member must commit)
- **Member 1 (leader):** data collection and checks, weekly dataset, models, evaluation, app.
- **Member 2:** `member2_feature_importance.patch` → `src/06_feature_importance.py` (group
  permutation importance, 30 repeats, seed 42, 2025 test set, Random Forest Regressor) + chart
  on the model page + README paragraph. Real result: shuffling past cases raises MAE by
  182.9 ± 25.7; rainfall −4.8, max temp −5.4, min temp −7.5, humidity −2.0, season +0.8.
  The model relies almost only on recent case counts; weather adds nothing at a 1-week horizon.
- **Member 3:** `member3_awareness_download.patch` → new page "সচেতনতা ও প্রতিরোধ" (WHO
  "Dengue" fact sheet, 21 Aug 2025: bite prevention, breeding sites, symptoms, warning signs,
  paracetamol yes / ibuprofen and aspirin no; no hotline numbers because unverified) + CSV
  download of a forecast (inputs + outputs, utf-8-sig for Excel).
- Both patches were tested: apply in either order, no conflicts, full app runs (7 pages).
  Workflow in `TEAM_GUIDE.md`; `.gitattributes` keeps LF endings so patches apply on Windows;
  `*.patch` is git-ignored.

## 11. Deployment
- The Streamlit app cannot run properly on Vercel (serverless; WebSocket support is beta and
  connections close after a time limit). The app is deployed on **Streamlit Community Cloud**
  (main file `app/app.py`), which redeploys automatically on every `git push`.
- Before deploying: retrain locally (03, 05), then `python deploy/pin_requirements.py` pins exact
  library versions so the saved `.joblib` models load on the server.
- Optional: `deploy/landing/index.html` is a static Vercel page that embeds the Streamlit app
  (`?embed=true`); set `APP_URL`, then `vercel` (preview) and `vercel --prod` (production).
- Full Bangla steps: `deploy/DEPLOY_GUIDE.md`.

## 12. How to run
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/01_inspect_data.py
python src/03_build_weekly_dataset.py
python src/04_first_eda.py
python src/05_train_models.py
streamlit run app/app.py
```
