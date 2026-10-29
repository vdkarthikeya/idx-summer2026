<div align="center">

# California Home Price Prediction

**An automated valuation model (AVM) that predicts the sale price of California single-family homes, built during my IDX Exchange data science internship (Summer 2026).**

Python · pandas · scikit-learn · XGBoost · GeoPandas

</div>

## Result

On a held-out month (June 2026), the final XGBoost model's typical prediction is within **8.64%** of the actual sale price.

| Metric | Value |
|---|---|
| **MdAPE** (median absolute percentage error, headline metric) | **8.64%** |
| R² (log price) | 0.9266 |
| R² (dollars) | 0.8787 |
| MAPE | 12.33% |

- **Data:** 143K raw CRMLS sold-listing records, cleaned to about 71K single-family homes (Nov 2025 to Jun 2026)
- **Model:** XGBoost, 400 trees, depth 8, learning rate 0.05, seed 42
- **Test:** train on Nov 2025 to May 2026, test on the next month (June 2026), no shuffling

MdAPE is the headline metric because a handful of ultra-luxury sales dominate MAPE and dollar R². The median is robust to them.

## Approach

<p align="center"><img src="docs/img/diagram-pipeline.png" alt="Pipeline from raw listings to evaluation" width="360"></p>

**Rules set for the whole internship cohort:** chronological train/test split (predict the future from the past), and no `ListPrice` or `OriginalListPrice` (target leakage, and unavailable for off-market homes).

**Features (10):** `LivingArea`, `BedroomsTotal`, `BathroomsTotalInteger`, `LotSizeSquareFeet`, `YearBuilt`, `Latitude`, `Longitude`, `bed_bath_ratio`, `property_age`, `school_district_encoded`. The target is `log1p(ClosePrice)`.

## What I found

### 1. I caught and fixed a data leakage bug

My first Linear Regression scored a dollar R² of **-4,646.95**. The cause: outlier thresholds (lot size cap, price bounds) were computed on train and test together before the split, so test data shaped the cleaning rules. I moved the split to the start and now compute every threshold on training data only, freeze it, then apply it to the test set. Dollar R² went to -0.38 and MAPE fell from 47.75% to 37.86%. Every later step follows that rule.

### 2. School district was the feature that mattered most for a simple model

I spatially joined each home to one of 937 California school district boundaries, then target-encoded the district with 5-fold out-of-fold averages on train (so no home sees its own price) and a frozen lookup on test. Linear Regression MdAPE dropped from **29.27% to 14.58%**. Tree models improved less, because they already pick up location from latitude and longitude. `bed_bath_ratio` and `property_age` made almost no difference, which is a result worth reporting too.

### 3. Deeper trees mattered more than a lower learning rate

<p align="center"><img src="docs/img/chart-model-comparison.png" alt="MdAPE by model" width="760"></p>

Lowering the learning rate alone barely moved XGBoost (9.01% to 8.89%). Going from depth 6 to depth 8 gave the real gain (8.64%), likely because the district feature interacts with latitude, longitude and living area. Within the 10-feature set, XGBoost beat Random Forest on every metric, but the MdAPE margin is narrow (8.64% vs 8.73%); the clearer gain is R² on log price (0.9266 vs 0.9174). On the older 7-feature set, Random Forest scored 8.42% MdAPE (see the log), so the feature set matters as much as the model.

### 4. The model is weakest on luxury homes and in low-volume markets

<p align="center"><img src="docs/img/chart-price-bands.png" alt="MdAPE by price band" width="760"></p>

Error is lowest in the middle of the market (6.48% for $575K to $800K) and highest for the top fifth of prices (12.95%). Several middle bands show negative R², which is an artifact of computing R² on a narrow price range, not a model failure, so MdAPE is the number to trust there.

<p align="center"><img src="docs/img/chart-districts.png" alt="MdAPE by school district" width="760"></p>

Of 937 districts, 161 had at least 20 test homes. The worst are low-volume coastal and resort markets (Ojai, Pajaro Valley, Laguna Beach); the best are high-volume suburbs (Fontana, Perris, Menifee). I checked whether this was just the luxury finding repeated: the worst districts' homes were spread across price bands (top band 33.0%, lowest band 24.2%), so geography is a separate source of error, most likely from few comparable sales and mixed housing stock.

## Limitations

- One held-out month (June 2026), so the numbers describe that month, not every market condition.
- The model was retrained from scratch in each notebook and not saved to disk. I verified that a fresh retrain reproduced the Week 7 results exactly.
- Single-family homes only, using the listing fields available in the CRMLS export.
- Not deployed. An optional Streamlit app was skipped in favor of documentation.

## Repository layout

```
idx-summer2026/
├── data/
│   ├── notebooks/
│   │   ├── 01_exploration.ipynb        # EDA and missingness audit
│   │   ├── 02_preprocessing.ipynb      # Cleaning, split, feature engineering
│   │   ├── 03_baseline_model.ipynb     # Linear Regression baseline
│   │   ├── 04_model_comparison.ipynb   # Decision Tree and Random Forest
│   │   ├── 05_advanced_models.ipynb    # XGBoost
│   │   ├── 06_evaluation.ipynb         # Error by price band and school district
│   │   ├── metrics_summary.csv         # Saved band and district error breakdown
│   │   ├── model_results_log.csv       # Early snapshot (May 2026 cutoff, 7 features)
│   │   └── model_results_log_rolling.csv  # Every model x feature set x test month
│   ├── raw_data/                       # CRMLS CSVs and shapefile (not tracked)
│   └── processed/                      # Cleaned CSVs (not tracked)
├── docs/                               # README charts and the script that makes them
└── README.md
```

## Data

- **CRMLS** (California Regional Multiple Listing Service) monthly sold-listing exports, accessed over FTP under the internship. The raw data is proprietary and is not in this repo.
- **School districts:** [CA School District Areas 2024-25](https://data.ca.gov/dataset/california-school-district-areas-2024-25) (CDE via data.ca.gov), public.
- Filtered to `PropertyType = Residential` and `PropertySubType = SingleFamilyResidence`.

## Reproduce it

```bash
pip install pandas numpy scikit-learn xgboost geopandas shapely matplotlib
brew install libomp          # macOS only, needed by XGBoost
```

Add the CRMLS CSVs and the school district shapefile under `data/raw_data/`, then run notebooks 01 to 06 in order. Regenerate the README charts with `python docs/src/make_charts.py` (reads the tracked CSVs).

<details>
<summary><b>Week-by-week log</b></summary>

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

### Week 9 — Streamlit app (optional), skipped
Not pursued; documentation and wrap-up came first.

</details>

---
*Last updated: October 28, 2026*
