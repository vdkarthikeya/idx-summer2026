# IDX Exchange Summer 2026 Internship — California Property Close Price Prediction

Predicting the close (final sale) price of California single-family residential properties using historical CRMLS MLS data.

## Project Structure

```
idx-summer2026/
├── data/
│   ├── notebooks/
│   │   ├── 01_exploration.ipynb        # Week 2: EDA
│   │   ├── 02_preprocessing.ipynb      # Week 3-6: Cleaning, train/test split, feature engineering
│   │   ├── 03_baseline_model.ipynb     # Week 4-6: Linear Regression baseline
│   │   ├── 04_model_comparison.ipynb   # Week 5-6: Decision Tree / Random Forest comparison
│   │   ├── 05_advanced_models.ipynb    # Week 7: XGBoost
│   │   ├── 06_evaluation.ipynb         # Week 8: Error analysis by price quintile & school district
│   │   ├── metrics_summary.csv         # Week 8: Saved quintile/district error breakdown
│   │   ├── model_results_log.csv       # Week 5 snapshot (original May 2026 cutoff, 7 features)
│   │   └── model_results_log_rolling.csv  # Rolling-origin log: every model x feature set x test month
│   ├── raw_data/                       # Raw CRMLSSold CSVs + CA School District shapefile (not tracked in git)
│   └── processed/                      # Cleaned CSVs (not tracked in git)
├── .gitignore
└── README.md
```

## Data Source

CRMLS (California Regional Multiple Listing Service) monthly sold-listing exports, accessed via FTP. 8 months of data used as of Week 6/7: November 2025 – June 2026.

Filtered to `PropertyType = Residential` and `PropertySubType = SingleFamilyResidence` per task requirements.

Also uses the [CA School District Areas 2024-25](https://data.ca.gov/dataset/california-school-district-areas-2024-25) shapefile (CDE/data.ca.gov) for the Week 6 locational feature.

## Evaluation Setup

- **Chronological train/test split** (no shuffling — mirrors production use: predicting future closes from past data)
- **Rolling-origin cutoff**: currently train = Nov 2025–May 2026, test = June 2026 (shifted forward one month from the original May 2026 cutoff per team-wide instruction from Aidan)
- **Banned features**: `ListPrice`, `OriginalListPrice` (target leakage — also inapplicable to off-market properties)
- **Required metrics**: R² (log and dollar scale), MAPE, MdAPE — MdAPE is treated as the most reliable headline metric, since it's resistant to the handful of ultra-luxury sales that otherwise dominate MAPE and dollar-scale R²

## Progress

### Week 1 — Setup ✅
- Downloaded CRMLS data via FileZilla FTP
- Set up Python environment (VS Code + Jupyter)
- Initialized GitHub repo

### Week 2 — Exploration ✅
**Notebook:** `01_exploration.ipynb`
- Loaded and concatenated monthly CSVs, filtered to Residential/SingleFamilyResidence
- Ran missingness audit; identified core modeling features (`LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet`, `YearBuilt`, `Latitude`, `Longitude`, `CloseDate`)
- Exported filtered dataset to `data/processed/week2_filtered.csv`

### Week 3 — Preprocessing ✅
**Notebook:** `02_preprocessing.ipynb`
- Dropped high-missingness columns, zero-value rows, missing coordinates
- Handled outliers in `LotSizeSquareFeet` (99.9th percentile cap) and `GarageSpaces`
- Dropped implausible `ClosePrice` values (under $10K, over $200M)
- Applied `log1p(ClosePrice)` → `log_price`
- Built the original chronological train/test split (train: Nov 2025–Apr 2026, test: May 2026)

### Week 4 — Baseline Model ✅
**Notebook:** `03_baseline_model.ipynb`
- Trained Linear Regression on 7 intrinsic features + `log_price`
- Diagnosed a catastrophic dollar-scale R² (initially -4646.95), traced to a **data leakage issue**: statistical outlier thresholds (LotSize cap, ClosePrice bounds) were computed on the full dataset (train + test) before the split, letting test-set values influence the cleaning rules

### Week 5 — Leakage Fix + Model Comparison ✅
**Notebooks:** `02_preprocessing.ipynb` (revision), `04_model_comparison.ipynb`
- **Fixed the leakage**: moved the train/test split earlier in the pipeline; all statistical thresholds (LotSize cap/median, ClosePrice 0.5th/99.5th percentile bounds) now computed on training data only, then frozen and applied to test
- Re-ran Linear Regression on corrected data: dollar-scale R² improved to -0.38
- Compared Decision Tree (default + max_depth=10) and Random Forest (100 trees) — **Random Forest was the best model**: R² (dollar) = 0.854, MdAPE = 8.77%

### Week 6 — Feature Engineering ✅
**Notebooks:** `02_preprocessing.ipynb`, `03_baseline_model.ipynb`, `04_model_comparison.ipynb`

- **Rolling-origin shift**: train/test cutoff moved forward one month (train: Nov 2025–May 2026, test: June 2026), per team-wide instruction. Row-quality filters and statistical thresholds were re-derived on the new training window; results stayed in a similar range to the May 2026 cutoff, confirming rolling-origin stability
- **New features engineered:**
  - `bed_bath_ratio` = BedroomsTotal / BathroomsTotalInteger
  - `property_age` = sale year − YearBuilt (with a sanity check dropping 7 rows where YearBuilt > sale year — likely new-construction pre-sales)
  - `school_district_encoded` — spatial join of property lat/long against CA School District Areas 2024-25 boundaries, then target-encoded (K-fold out-of-fold on train, frozen train averages applied to test) to avoid leakage
- **Result:** `bed_bath_ratio`/`property_age` had negligible effect on any model. `school_district_encoded` was a major improvement for Linear Regression (MdAPE 29.27% → 14.58%, R² dollar turned positive for the first time) and helped the depth-capped Decision Tree, but was roughly neutral for Random Forest — consistent with tree models already partially capturing location signal via `Latitude`/`Longitude` splits
- Full old-vs-new feature set comparison logged in `model_results_log_rolling.csv`

### Week 7 — Advanced Models ✅
**Notebook:** `05_advanced_models.ipynb`
- Trained XGBoost across 3 hyperparameter configurations (varying `n_estimators`, `max_depth`, `learning_rate`) against the Random Forest benchmark, using the full 10-feature set
- **New best model: XGBoost (n_estimators=400, max_depth=8, learning_rate=0.05)** — R² (log) = 0.9266, R² (dollar) = 0.88, MAPE = 12.33%, MdAPE = 8.64%, beating Random Forest on every metric
- Found that increasing tree depth (6 → 8) mattered more than lowering the learning rate for this feature set — likely because `school_district_encoded` interacts with `Latitude`/`Longitude`/`LivingArea` in ways that need slightly more complex trees to capture

### Week 8 — Evaluation Expansion ✅
**Notebook:** `06_evaluation.ipynb`
- Rebuilt evaluation from scratch on the XGBoost model (retrained identically, confirmed reproducibility)
- **Error by price quintile:** MdAPE ranges from ~6.5% (Q2) to ~13% (Q5); negative R² in the middle quintiles is an artifact of narrow price ranges within a band, not model failure
- **Error by school district:** 161 of 937 districts had sufficient test volume to evaluate; worst-performing districts are low-volume coastal/resort markets, best-performing are high-volume suburban markets
- Confirmed district underperformance is independent of luxury pricing (checked overlap between "high-error districts" and "high-price districts")
- Saved `metrics_summary.csv` with the full quintile/district breakdown

### Week 9 — Streamlit App (Optional) — Skipped
Not pursued; prioritized documentation and wrap-up given the internship's end date.

## Current Best Model

| Model | Feature set | Test month | R² (log) | R² (dollar) | MAPE | MdAPE |
|---|---|---|---|---|---|---|
| **XGBoost** (n_estimators=400, max_depth=8, lr=0.05) | 10-feature (+ school_district_encoded) | June 2026 | 0.9266 | 0.88 | 12.33% | **8.64%** |

Full model-by-model, feature-set-by-feature-set history: `data/notebooks/model_results_log_rolling.csv`

## Currently Working On

- **Week 10: Documentation** — writing up full methodology, feature set, and key decisions across the project

## Setup

```bash
pip install pandas numpy scikit-learn xgboost geopandas shapely
```

On macOS, XGBoost also requires OpenMP:
```bash
brew install libomp
```

Raw data files and the school district shapefile are excluded from version control (see `.gitignore`) — request FTP access separately per the task prompt; the school district shapefile is publicly downloadable from [data.ca.gov](https://data.ca.gov/dataset/california-school-district-areas-2024-25).

---
*Last updated: August 21, 2026*
