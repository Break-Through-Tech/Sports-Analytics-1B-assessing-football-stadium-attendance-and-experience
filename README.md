# Assessing Football Stadium Attendance and Experience During the Regular Season

Predicting whether an FBS college football home game will have **low, medium, or high stadium turnout** relative to capacity, using game, matchup, stadium, betting, ranking, and historical attendance data from the 2021-2025 regular seasons. Includes a small demo dashboard that predicts the turnout class for any matchup.

---

### 👥 **Team Members**

| Name               | Email                                                     | Contribution |
|--------------------|-----------------------------------------------------------|--------------|
| Emirlan Asanakunov | [asnkunv@gmail.com](mailto:asnkunv@gmail.com)             |              |
| Hiba Belhaj        | [belhaj1h@alma.edu](mailto:belhaj1h@alma.edu)             |              |
| Ahana Majumdar     | [ahm228@lehigh.edu](mailto:ahm228@lehigh.edu)             |              |
| Susmita Pasala     | [susmitapasala@gmail.com](mailto:susmitapasala@gmail.com) |              |
| Donavan Heggs      | [dheggs1@Isu.edu](mailto:dheggs1@Isu.edu)                 |              |

---

## 🎯 **Project Highlights**

- Built a three-class classification model (low, medium, high turnout) that predicts stadium turnout for FBS home games before kickoff, using only pre-game information.
- The final model, a **tuned XGBoost** trained on 2021-2024 with 52 features, reached **0.783 macro F1, 78.0% accuracy and 0.927 ROC AUC** on the held-out 2025 season (801 games), compared with 0.140 macro F1 for a majority-class baseline. Random forest was a statistically tied runner-up.
- Cleaned and validated the raw CFBD game data into **3,899 FBS home games (2021-2025)** with reliable attendance and stadium capacity, fixing team-name mismatches, outdated stadiums, and outdated capacities, then joined betting lines, poll rankings, kickoff weather and special-event flags.
- Engineered leakage-safe features (kickoff slot, Elo matchup strength, travel distance, prior turnout history) and used a **time-based split** and **season-grouped cross-validation**, so the model is always evaluated on a season it has not seen.
- Found that a program's own turnout history, team strength (Elo), and stadium size are the strongest signals. The extra 2021-2022 seasons and 20 new features did not measurably improve the models, which points to game-to-game drivers (team record, ticket prices, TV slot) as the next data to collect.
- Built a **demo dashboard** (plain HTML/CSS/JS and a standard-library Python server) that shows the final model's metrics, confusion matrix and SHAP importance, and predicts low / medium / high probabilities for any two teams.

---

## 👩🏽‍💻 **Setup and Installation**

**1. Clone the repository**

```bash
git clone https://github.com/Break-Through-Tech/Sports-Analytics-1B-assessing-football-stadium-attendance-and-experience.git
cd Sports-Analytics-1B-assessing-football-stadium-attendance-and-experience
```

**2. Create and activate a virtual environment** (Python 3.11+ recommended)

```bash
python -m venv bttenv
# macOS / Linux
source bttenv/bin/activate
# Windows
bttenv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
pip install xgboost
```

`xgboost` is used in Notebooks 03 and 04 and by the final model the dashboard loads. The saved models were trained with scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.0.6 and joblib 1.6.0, and the `.joblib` files should be loaded with the same versions.

**4. Access the data**

All datasets used by the notebooks are already committed under `data/`, so no API key is needed to reproduce the results. To re-download the game data from the College Football Data (CFBD) API:

1. Get a free key at https://collegefootballdata.com/key (register with your `.edu` email for the Academic tier).
2. Create a `.env` file in the project root containing:
   ```
   CFBD_API_KEY=your_key_here
   ```
3. Run the fetch script from the project root:
   ```bash
   python data_fetch.py
   ```
   This saves the 2023-2025 regular-season games to `data/raw/cfbd_games_2023_2025.csv`.

**5. Run the notebooks**

Start Jupyter and run the notebooks in order from the `notebooks/` folder:

```bash
jupyter lab
```

| Order | Notebook | What it does | Outputs |
|-------|----------|--------------|---------|
| 1 | `01_eda_feature_engineering.ipynb` | EDA, data cleaning, feature engineering, target definition, train/test split | `data/processed/cleaned_fbs_games.csv`, `data/processed/features/` |
| 2 | `02_baseline_model.ipynb` | Logistic regression baseline vs. majority-class dummy | `data/train_test_df/`, `results/baseline/` |
| 3 | `03_candidate_models.ipynb` | Candidate models, season-grouped CV, hyperparameter tuning, model selection, test evaluation | `results/candidate_models/` |
| 4 | `04_expanded_dataset_models.ipynb` | The same models and protocol on the combined 2021-2025 modeling table (original data + Issue #20 features), plus forward-in-time CV and a feature-set comparison | `results/expanded_dataset_models/` |

Notebook 04 reads the combined modeling table. To rebuild it from the raw data, run these from the project root before opening the notebook:

```bash
python build_expanded_features.py   # clean 2021-2025 games and join betting, rankings, weather, special events
python build_modeling_table.py      # merge with the original cleaned data, encode, run integrity/leakage checks
```

The new features and the leakage fixes are documented in [`data/EXPANDED_FEATURES_DOCUMENTATION.md`](data/EXPANDED_FEATURES_DOCUMENTATION.md), and the integrity checks are in [`validate_modeling_table.py`](validate_modeling_table.py) (results in `data/processed/modeling_table/integrity_report.csv`).

**6. Run the demo dashboard**

The dashboard loads the final saved model (`results/expanded_dataset_models/final_selected_model.joblib`) and needs no extra packages: the server uses only the Python standard library plus the packages above. From the project root, with the virtual environment active:

```bash
python dashboard/server.py
```

Then open http://localhost:8000 in a browser, and press `Ctrl+C` in the terminal to stop it. Keep the terminal open while using the page, and open it through the server (not by double-clicking `index.html`), because the page gets its data from the server. If port 8000 is busy, change `PORT` at the top of `dashboard/server.py`.

**Project structure**

```
├── data_fetch.py                 # Pulls 2023-2025 regular-season games from the CFBD API
├── build_expanded_features.py    # Cleans 2021-2025 games and engineers the Issue #20 features
├── build_modeling_table.py       # Merges original + expanded data into one modeling table
├── validate_modeling_table.py    # Integrity and leakage checks for the modeling table
├── requirements.txt
├── data/
│   ├── raw/                      # CFBD games, betting, rankings, weather, special events, stadium datasets
│   ├── processed/
│   │   ├── cleaned_fbs_games.csv # Cleaned FBS home games
│   │   ├── features/             # Encoded train/test features, fitted preprocessor, feature config
│   │   ├── expanded_fbs_games_2021_2025.csv  # Cleaned 2021-2025 games with Issue #20 features
│   │   ├── features_expanded/    # Imputed/encoded 2021-2025 train/test features (Issue #20)
│   │   └── modeling_table/       # Combined modeling table, config and integrity report
│   ├── train_test_df/            # X/y train and test splits
│   └── *.md                      # Data source, expanded-feature and special-event notes
├── notebooks/
│   ├── 01_eda_feature_engineering.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_candidate_models.ipynb
│   └── 04_expanded_dataset_models.ipynb
├── results/
│   ├── baseline/                 # Baseline metrics, confusion matrix, predictions, model
│   ├── candidate_models/         # CV and test comparisons, best params, tuned RF and XGBoost models
│   └── expanded_dataset_models/  # Same outputs for the combined 2021-2025 table, plus the final model
│                                 # (final_selected_model.joblib, final_model_metadata.json) and SHAP
├── dashboard/                    # Demo dashboard
│   ├── server.py                 # Loads the final model, serves the page, /api/summary and /api/predict
│   ├── index.html                # Page layout
│   ├── app.js                    # Fills in metrics and calls the prediction endpoint
│   └── style.css                 # Styling
└── docs/images/                  # Dashboard screenshots used in this README
```

---

## 🏗️ **Project Overview**

This project was completed as part of the **Break Through Tech AI Program**, through the AI Studio Challenge Project in Fall 2026. AI Studio pairs Fellows with a Challenge Advisor to solve a real-world machine learning problem over one semester.

**Host organization and objective:** Our host is an independent sports analytics initiative focused on improving fan engagement through data-driven insights. College football stadiums vary widely in attendance from game to game: some games fill nearly every seat, while others draw only a fraction of capacity. The objective was to use college football game and venue data to build a classification model that predicts how full a stadium will be for a home game, and to identify which factors contribute to a strong gameday turnout.

**Scope:** The project first covered FBS home games from the 2023, 2024 and 2025 regular seasons (Notebooks 01-03), then added the 2021 and 2022 seasons and 20 new features (Notebook 04). The final model is trained on 2021-2024 and tested on 2025. The original challenge framed the task as binary (high vs. low turnout). The team chose a **three-class target (low, medium, high)** so that the many sold-out games are separated from games that are well attended but not full, and from games with clearly weak turnout.

**Real-world significance:** Empty seats mean lost ticket, concession and parking revenue, and a weaker atmosphere for fans and players. A model that flags which upcoming games are at risk of low turnout lets athletic departments act early, for example through targeted promotions, ticket pricing, scheduling decisions, or student-section incentives. The feature analysis also shows which factors (opponent quality, kickoff time, day of week, travel distance) are associated with turnout, which can inform longer-term scheduling strategy.

---

## 📊 **Data Exploration**

**Datasets used**

| Dataset | Source | Format | Size |
|---------|--------|--------|------|
| Regular-season games, 2023-2025 | [College Football Data (CFBD) API](https://collegefootballdata.com) `/games` endpoint | JSON exported to CSV | 11,087 games, 34 columns |
| FBS and FCS stadiums | Stadium capacity and location tables | CSV | 250 FBS and 152 FCS stadiums |
| Geocoded stadiums | Stadium capacity, team, latitude and longitude | CSV | 253 stadiums |
| Regular-season games, 2021-2022 (Notebook 04) | CFBD API | CSV | 2,454 + 3,705 games |
| Betting lines, 2021-2025 (Notebook 04) | CFBD betting lines API | CSV | 17,384 rows (several providers per game) |
| Poll rankings, 2021-2025 (Notebook 04) | CFBD rankings API (AP Top 25, Coaches Poll) | CSV | 9,332 rows |
| Kickoff weather, 2021-2025 (Notebook 04) | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | CSV | 4,412 FBS home games |
| Special events, 2021-2025 (Notebook 04) | Derived from the game data plus manual verification (rivalry, season opener, homecoming) | CSV | 4,412 FBS home games |

The game data includes teams, conferences, kickoff time, venue, attendance, pre-game and post-game Elo ratings, scores and win probabilities. The stadium data provides capacity and location, which are needed to turn raw attendance into turnout relative to capacity. Sources and caveats for the Notebook 04 data are listed in [`data/ADDITIONAL_DATA_SOURCES_README.md`](data/ADDITIONAL_DATA_SOURCES_README.md).

**Key EDA insights**

- Attendance is missing for 64% of all games, but the missingness is structured: FBS home games report attendance 98.3% of the time, FCS 64%, and Division II and III almost never.
- Reported attendance is strongly right-skewed (median about 20,200, mean about 30,100, maximum 111,373).
- Median attendance is highest in Weeks 1-2 (about 27,000) and lower in the middle of the season.
- Raw attendance differs hugely by conference (SEC median about 83,300, MAC about 13,100), which mostly reflects stadium size. This is why the target is based on **attendance relative to capacity** rather than raw attendance.
- Exact team-name matching only connected 86% of FBS games to a stadium, and only 1.8% of FCS games, so the analysis focuses on FBS.
- 459 games reported attendance above listed capacity, which pointed to outdated capacity values rather than bad attendance data.

**Data cleaning**

| Step | Decision | Reason |
|------|----------|--------|
| Scope | Kept completed FBS home games with reported attendance | Only FBS has enough attendance and capacity data. Attendance is the target, so it is not imputed |
| Neutral sites | Removed | The home team's stadium capacity does not apply at a neutral venue |
| Team names | Mapped 20 differently named schools (e.g., "Ole Miss" vs. "Mississippi"), removed UAB | Connects the game and stadium data without guessing |
| Wrong stadium | Removed games for teams whose listed stadium is no longer used (e.g., Georgia State, Hawai'i, UNLV, San Diego State) | Their capacities belong to a different building |
| Outdated capacity | Replaced capacity with the highest observed attendance for Coastal Carolina, App State, Kennesaw State and Utah | Their typical crowd was far above listed capacity, showing the stadium had been expanded |
| Outliers | Removed games above 125% of capacity, capped turnout at 100% | Removes likely data-entry errors while keeping real sellouts |
| Missing values | Filled missing away Elo (FCS opponents) with the minimum Elo plus a flag, dropped empty columns | Keeps as many games as possible with transparent fills |

Result: **2,365 cleaned FBS home games**, saved as `data/processed/cleaned_fbs_games.csv`.

**Feature engineering**

All post-game columns (scores, post-game Elo, post-game win probability, excitement index) were excluded to prevent data leakage. The final set has 17 raw features (32 after encoding):

| Group | Features |
|-------|----------|
| Kickoff time | `week`, `day_type` (Saturday, Friday, other), `kickoff_slot` (midday, afternoon, evening, late, unknown), using an approximate local time instead of UTC |
| Matchup | `conferenceGame`, `away_is_fcs` |
| Team strength | `homePregameElo`, `elo_diff`, `elo_abs_diff` |
| Stadium and travel | `log_capacity`, `latitude`, `longitude`, `away_travel_km` (haversine distance) |
| Historical demand | `home_prior_turnout`, `home_turnout_trend`, `home_prior_games`, `away_draw_lift_prior`, all computed only from earlier games |
| Conference | `homeConference` (one-hot encoded) |

**Expanded features (Notebook 04)**

The same cleaning steps were applied to 2021-2025 (`build_expanded_features.py`), giving **3,899 FBS home games**. 20 new features were joined by game ID, for **52 features** in total:

| Group | Features |
|-------|----------|
| Missing-Elo flags | `homeElo_missing`, `awayElo_missing` |
| Betting | `betting_spread`, `betting_spread_abs`, `betting_over_under`, `betting_missing` |
| Rankings | `is_ranked_home`, `is_ranked_opponent`, `both_ranked` |
| Special events | `is_rivalry`, `is_rivalry_week_candidate`, `is_season_opener_home`, homecoming status (one-hot) |
| Weather at kickoff | `weather_temp_c`, `weather_precip_mm`, `weather_humidity_pct`, `weather_wind_kmh`, `has_precipitation`, `weather_missing` |

All features are documented in [`data/EXPANDED_FEATURES_DOCUMENTATION.md`](data/EXPANDED_FEATURES_DOCUMENTATION.md).

**Challenges and assumptions**

- The stadium data was partly outdated, so several teams had to be removed or have their capacities corrected.
- Elo is only available for FBS teams, so FCS opponents were assigned the lowest observed Elo and marked with `away_is_fcs`.
- Turnout above 100% (standing room, student sections) was capped at 100%, so every sold-out game counts as "full".

---

## 🧠 **Model Development**

**Target definition**

`turnout_rate = attendance / capacity` was split into three classes using the 1/3 and 2/3 quantiles of the **training set only**, which gives classes of similar size:

| Class | Code | Turnout rate |
|-------|------|--------------|
| Low | 0 | up to 70.1% |
| Medium | 1 | 70.1% to 96.0% |
| High | 2 | above 96.0% (includes sold-out games) |

The thresholds are saved in `data/processed/features/feature_config.json` so new games are labeled with the same cut points.

For the final model (Notebook 04, trained on 2021-2024) the same rule gives **low up to 67.1%, medium 67.1% to 94.0%, high above 94.0%**, saved as `low_max` and `medium_max` in `data/processed/modeling_table/modeling_table_config.json`.

**Training setup**

- **Time-based split:** training on 2023-2024 (1,559 games), testing on 2025 (806 games). This mirrors real use, predicting a future season from past ones.
- **Season-grouped cross-validation:** each fold holds out one whole training season (train on 2024 and validate on 2023, then train on 2023 and validate on 2024), so no validation-season game is used in training.
- **Notebook 04 (final model):** training on 2021-2024 (3,098 games), testing on 2025 (801 games), with 4 season-grouped CV folds plus a forward-in-time CV check (always train on earlier seasons, validate on the next one).
- **Preprocessing:** median imputation for numeric features, one-hot encoding for categorical features (categories with fewer than 30 training games grouped as infrequent), and standard scaling for linear and kernel models. All preprocessing is fitted inside each fold to avoid leakage.
- **Main metrics:** macro F1 and balanced accuracy, because both weight the three classes equally. Accuracy, macro precision and recall, and one-vs-rest ROC AUC are also reported.

**Models**

| Model | Role |
|-------|------|
| Majority-class dummy | Lower bound |
| Logistic regression | Linear baseline |
| RBF SVM (with sigmoid calibration) | Smooth nonlinear boundary |
| Random forest | Bagged tree ensemble |
| XGBoost | Gradient boosting |
| Soft voting | Equal-weight average of the four models' probabilities |
| Stacking | Meta-learner on out-of-fold predictions (scored on test only) |

**Hyperparameter tuning**

Each individual model was tuned with a small randomized search on grouped-CV macro F1, using the training seasons only. The search was kept small on purpose, because with only two validation seasons a long search would overfit those seasons. Best parameters are saved in `results/candidate_models/best_params.json` (for example, the random forest uses `max_depth=9`, `min_samples_leaf=13`, `max_features="sqrt"`).

**Model selection**

The selection rule was fixed in advance: choose the tuned model with the highest grouped-CV macro F1, before any test-season prediction is made.

| Model (tuned) | CV accuracy | CV balanced accuracy | CV macro F1 | CV ROC AUC |
|---------------|-------------|----------------------|-------------|------------|
| **Random forest** | **0.744** | **0.743** | **0.744** | 0.889 |
| XGBoost | 0.738 | 0.737 | 0.740 | 0.890 |
| Soft voting | 0.720 | 0.720 | 0.720 | 0.883 |
| Logistic regression | 0.679 | 0.678 | 0.677 | 0.835 |
| RBF SVM | 0.683 | 0.685 | 0.677 | 0.836 |
| Dummy | 0.318 | 0.333 | 0.161 | 0.500 |

Random forest was selected. Its lead over XGBoost is only 0.004, so the two are treated as a practically tied high-performing tier, and both tuned models are saved. Random forest was also the more stable of the two across the validation seasons (0.745 and 0.742 macro F1).

**Final model selection (Notebook 04)**

On the combined 2021-2025 table, random forest and XGBoost were re-tuned with a wider randomized search (30 iterations each), and the same pre-set rule was applied. **XGBoost was selected as the final model** (grouped-CV macro F1 0.769 vs. 0.763 for random forest, a statistical tie). It is a pipeline of median imputation and XGBoost (`max_depth=5`, `n_estimators=101`, `learning_rate≈0.19`, `reg_lambda≈19.7`), saved as `results/expanded_dataset_models/final_selected_model.joblib`, with its parameters and test metrics in `final_model_metadata.json`.

---

## 📈 **Results & Key Findings**

**Notebook 03: test-season performance on the original 2023-2025 data (2025, 806 games)**

| Model | Accuracy | Balanced accuracy | Macro F1 | ROC AUC (OvR) |
|-------|----------|-------------------|----------|---------------|
| **Random forest (tuned, selected)** | **0.768** | **0.778** | **0.771** | **0.911** |
| XGBoost (tuned) | 0.773 | 0.783 | 0.776 | 0.919 |
| Stacking (tuned) | 0.770 | 0.782 | 0.773 | 0.919 |
| Logistic regression baseline | 0.757 | 0.768 | 0.761 | 0.909 |
| Soft voting (tuned) | 0.757 | 0.771 | 0.759 | 0.916 |
| RBF SVM (tuned) | 0.708 | 0.733 | 0.702 | 0.879 |
| Majority-class dummy | 0.295 | 0.333 | 0.152 | 0.500 |

**Baseline confusion matrix (logistic regression, 2025)**

![Baseline confusion matrix](results/baseline/confusion_matrix.png)

**Key findings (Notebook 03)**

- Every model beats the dummy baseline by a wide margin, so the engineered features carry real information about turnout.
- Notebook 03's selected random forest classifies about **3 out of 4 games correctly** and separates the classes well (ROC AUC 0.911).
- **Low and high turnout are predicted well.** The random forest finds 90% of low-turnout games and 77% of high-turnout games, and it never predicted high for a low-turnout game.
- **Medium turnout is the hardest class** for every model (about two thirds found), and almost all its errors go to a neighboring class. This is a feature and data limitation rather than a model choice problem.
- Tree models (random forest, XGBoost) clearly beat the linear and SVM models in cross-validation, where a model must predict an unseen season after learning from only one. On the 2025 test season the gap to the logistic regression baseline is smaller (about 0.01 macro F1), which suggests the engineered features, especially prior turnout history, already carry most of the signal.
- Random forest and XGBoost are essentially tied. Random forest is more stable across seasons, XGBoost finds slightly more medium-turnout games and scored a little higher on 2025. Both are reasonable choices.

**Expanded dataset: 2021-2025 with new features (Notebook 04)**

The original cleaned data was merged with two more seasons (2021-2022) and 20 new features (betting lines, poll rankings, rivalry, season-opener and homecoming flags, and kickoff weather) into one modeling table: 3,899 games and 52 features. Train is 2021-2024 (3,098 games), test is 2025 (801 games), and season-grouped CV now has 4 folds. The leakage review fixed three issues: capacity corrections and Elo fill values used the 2025 test season, and the earlier feature files were imputed before CV. Details are in [`data/EXPANDED_FEATURES_DOCUMENTATION.md`](data/EXPANDED_FEATURES_DOCUMENTATION.md), and every check is re-run by [`validate_modeling_table.py`](validate_modeling_table.py).

| Model (tuned, first search) | Grouped-CV macro F1 | 2025 accuracy | 2025 macro F1 | 2025 ROC AUC |
|---------------|---------------------|---------------|---------------|--------------|
| **XGBoost** | **0.768** | 0.784 | **0.788** | 0.929 |
| Random forest | 0.754 | 0.769 | 0.772 | 0.925 |
| Soft voting | 0.755 | 0.777 | 0.779 | 0.932 |
| Logistic regression | 0.743 | 0.769 | 0.773 | 0.920 |
| RBF SVM | 0.732 | 0.762 | 0.764 | 0.902 |
| Dummy | 0.148 | 0.266 | 0.140 | 0.500 |

- XGBoost and random forest remain the statistically tied leading pair. XGBoost is the numerical winner on the larger dataset.
- The new features add about +0.01 CV macro F1 for XGBoost. Rankings are the most useful new group, and weather adds nothing (it is also observed rather than forecast).
- A forward-in-time CV check gives the same model ranking.
- The class thresholds changed (low up to 67.1%, high above 94.0%) and the test set has 801 games, so these scores are not directly comparable with the table above.
- These are the first-search hyperparameters. The final model comes from the wider search below, so its 2025 scores (0.783 macro F1) differ slightly from this row.

**Before/after: tuning the top models (Notebook 04, Part 2)**

Random forest and XGBoost were re-tuned with a wider randomized search (30 iterations each, grouped-CV macro F1). The same pre-set rule then chose the final model: **XGBoost** (CV macro F1 0.769), statistically tied with random forest (0.763). The fair comparison uses the same 801 test games and the same labels. "Before" is Notebook 03's setup (2023-2024 games, 32 features, Notebook 03 hyperparameters) and "after" is the combined table (2021-2024, 52 features, new hyperparameters):

| 2025 test | RF before | RF after | XGBoost before | XGBoost after (final) |
|-----------|-----------|----------|----------------|-----------------------|
| Macro F1 | 0.778 | 0.780 | 0.782 | 0.783 |
| Balanced accuracy | 0.783 | 0.789 | 0.788 | 0.791 |
| ROC AUC | 0.918 | 0.929 | 0.926 | 0.927 |
| Recall low / medium / high | 0.869 / 0.681 / 0.800 | 0.878 / 0.651 / 0.838 | 0.864 / 0.661 / 0.838 | 0.887 / 0.651 / 0.834 |

- **The new data did not measurably improve the models.** Macro F1 changed by +0.001 to +0.002, and the paired-bootstrap 95% intervals are about [-0.02, +0.02].
- **The medium class did not improve.** Recall went down slightly (by 0.01-0.03). About a fifth of medium games lie within 3 points of a class cut-off, and that is where most of the medium errors are.
- **SHAP shows the same drivers before and after:** prior turnout, home Elo, stadium size. The original features carry 83-86% of the SHAP importance.
- **Why:** team averages alone explain 76% of turnout, many new features repeat Elo (the betting spread correlates -0.90 with the Elo difference), and the event features touch only 1-10% of games. Features that explain game-to-game changes for the same team (current record, ticket prices, TV slot) are the most promising next step.

**Final model: XGBoost on the 2025 test season (801 games)**

| Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | ROC AUC (OvR) | Grouped-CV macro F1 |
|----------|-------------------|-----------------|--------------|----------|---------------|---------------------|
| 0.780 | 0.791 | 0.779 | 0.791 | **0.783** | 0.927 | 0.769 |

| Class | Precision | Recall | F1 | Games |
|-------|-----------|--------|----|-------|
| Low | 0.791 | 0.887 | 0.836 | 213 |
| Medium | 0.746 | 0.651 | 0.695 | 298 |
| High | 0.801 | 0.834 | 0.818 | 290 |

Confusion matrix (rows = actual, columns = predicted):

| | Pred low | Pred medium | Pred high |
|---|---|---|---|
| **Low** | 189 | 23 | 1 |
| **Medium** | 45 | 194 | 59 |
| **High** | 5 | 43 | 242 |

- The final model gets **about 4 out of 5 games right** and almost never confuses the two extremes (1 low game predicted high, 5 high games predicted low).
- Medium is still the hardest class, and its errors are split between low and high. Most of them are games close to a cut-off.
- The most important features by mean |SHAP| are `home_prior_turnout` (by far), `homePregameElo`, `week`, `log_capacity`, `home_prior_games` and `is_ranked_home`.
- Stacking scored slightly higher on 2025 (0.796 macro F1), but it was not a selection candidate (it is only scored on test), so the pre-set rule was kept.

**Demo dashboard**

The `dashboard/` folder contains a small demo of the final model (see step 6 of Setup and Installation to run it). It is plain HTML, CSS and JavaScript served by a Python standard-library server, with no extra libraries. The page shows:

- the final model's test metrics, confusion matrix, per-class scores and top 15 SHAP features
- a model comparison table and 8 real 2025 games with the model's predicted probabilities
- the data sources
- a **predictor**: pick a home team, an away team, the week, day, kickoff time and whether either team is ranked or the game is a rivalry, and the model returns the probability of low, medium and high turnout

![Dashboard predictor](docs/images/dashboard_predictor.png)

![Dashboard metrics](docs/images/dashboard_metrics.png)

How a future game is turned into features (`build_features` in `dashboard/server.py`):

| Feature | Source in the demo |
|---------|--------------------|
| Stadium capacity, location, conference | Home team's most recent home game |
| Elo ratings and Elo difference | Each team's most recent pre-game Elo |
| Prior turnout, trend, prior games, away draw lift | All 2021-2025 games, computed the same way as `build_expanded_features.py` |
| Travel distance, FCS opponent, conference game | Stadium coordinates and team lists |
| Week, day, kickoff slot, ranked, rivalry | Chosen by the user |
| Betting line and weather | Unknown before the game, so left empty and filled with the training median by the model's imputer |

Sanity checks: the server recomputes the 2025 metrics from the saved model on startup, and they match `final_model_metadata.json` exactly. Demo matchups behave as expected, for example Alabama vs. Auburn and Michigan vs. Ohio State predict about 99% high, and Kent State vs. Akron predicts mostly low (about 81%). Only the 129 teams that hosted a game in the data can be picked as the home team. Any of the 241 teams, including FCS opponents, can be the away team.

---

## 🚀 **Next Steps**

**Limitations**

- Five seasons of data give only four season-grouped CV folds, and model scores vary by about 0.12 macro F1 between folds, so small score differences (such as XGBoost vs. random forest) should not be over-read.
- Historical turnout features use earlier games, so the model works best as the season progresses. In the demo, a future game uses each team's history up to the end of 2025.
- Weather is the observed kickoff weather rather than a forecast, and the betting line is not known far ahead of a game. The demo fills both with training medians.
- Rivalry flags come from a curated list that is not exhaustive, and only 34 homecoming games could be verified, so the event features touch few games.
- The stadium capacity data was partly outdated. Some teams were removed instead of having their capacity entered by hand, which reduces coverage.
- The analysis covers FBS home games only. FCS games could not be included because of limited stadium coverage.
- The three-class target differs from the binary framing in the original challenge, and the class thresholds depend on the training-season distribution.

**With more time and resources**

- Add features that change from game to game for the same team: **current win-loss record**, **ticket prices**, and **TV network and time slot**. These are the most promising way to improve the medium class.
- Add **enrollment** from [IPEDS](https://nces.ed.gov/ipeds/) and **local population and income** from the [Census ACS](https://www.census.gov/data/developers/data-sets/acs-5year.html).
- Use weather **forecasts** instead of observed weather, so the weather features match what is known before a game.
- Verify stadium capacities so removed teams can be added back, and finish verifying rivalry and homecoming dates.
- Extend the dashboard: explain each prediction with SHAP, load upcoming schedules automatically from the CFBD API, and host it so athletic departments can use it.
- Compare the three-class model against a binary high vs. low version, and document how moving the thresholds changes the results.

---

## 📝 **License**

This project is licensed under the MIT License.

---

## 📄 **References**

- College Football Data API: https://collegefootballdata.com and https://api.collegefootballdata.com
- CFBD Python client: https://github.com/CFBD/cfbd-python
- [College Football Attendance: A Panel Study of the Football Bowl Subdivision](https://www.tandfonline.com/doi/abs/10.1080/00036846.2013.866208), Applied Economics
- [Does College Football Have an Attendance Problem?](https://athleticdirectoru.com/articles/does-college-football-have-an-attendance-problem/), Athletic Director U
- [Attendance Drops for College Football](https://www.npr.org/2019/08/24/753962604/attendance-drops-for-college-football), NPR
- Open-Meteo Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api
- scikit-learn: https://scikit-learn.org, XGBoost: https://xgboost.readthedocs.io, SHAP: https://shap.readthedocs.io

---

## 🙏 **Acknowledgements**

We thank our Challenge Advisor **Christina Coleman** for her guidance throughout the project, our AI Studio Coach **Bhavya Gopal** for her support, and the **Break Through Tech AI Program** for making this experience possible.
