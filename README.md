# Early Settlement Prediction

A project to predict the probability of whether a personal loan borrower will settle their loan early. Built using XGBoost with a full feature engineering pipeline across loan attributes and credit bureau tradeline data.

---

## Repository Structure
├── early_settlement_prediction.ipynb # Main analysis and training notebook 
├── score_test_set.py # Inference script for scoring new test sets 
├── saved_model/ 
│ ├── xgb_tuned_model.joblib # Serialised tuned XGBoost model 
│ └── model_features.json # Ordered feature list used at training time 
├── environment.yml # Conda environment specification 
└── veer_shah_predictions.csv # Example output predictions


---

## Notebook Overview (`early_settlement_prediction.ipynb`)

The notebook follows these main steps:

### 1. Data Loading & Exploration
- Load three raw data sources: `loans`, `attributes`, and `tradeline` CSVs
- Inspect shapes, dtypes, missing value rates, and class balance of the target (`earlySettlement`)

### 2. Exploratory Data Analysis (EDA)
- Univariate distributions of loan features (amount, term, interest rate, income)
- Settlement rate breakdowns by categorical variables (`homeOwnerStatus`, `employmentStatus`)
- Sentinel value profiling — identifying columns where `-1` or extreme values encode missingness and their relationship to settlement rate

### 3. Tradeline Feature Engineering
- Filter tradeline records to **pre-origination** history only
- Two-step aggregation:
  - **Step 1**: Collapse multiple accounts per loan per month into a single monthly snapshot (sum balances, worst status)
  - **Step 2**: Aggregate monthly snapshots into loan-level features including balance trends, delinquency counts, recency scores, and history length

### 4. Loan & Attribute Feature Engineering
- Affordability ratios: `repayment_to_income_ratio`, `loan_to_income_ratio`, `total_interest_proxy`
- Credit activity ratios: `account_churn_rate_24m`, `new_credit_intensity_12m`
- Sentinel flags: binary indicators for high-signal missing patterns in bureau features
- One-hot encoding of categorical columns (`homeOwnerStatus`, `employmentStatus`)

### 5. Modelling
- Baseline models evaluated (Logistic Regression, Random Forest) before settling on **XGBoost**
- Hyperparameter tuning via `GridSearchCV` with cross-validation
- Evaluation metrics: ROC-AUC, precision-recall, confusion matrix
- Feature importance analysis

### 6. Model Serialisation
- Tuned model saved to `saved_model/xgb_tuned_model.joblib`
- Feature list saved to `saved_model/model_features.json` to ensure consistent column ordering at inference time

---

## Inference Script (`score_test_set.py`)

Applies the saved model to a new test set, re-running the same feature engineering pipeline used during training.

### Usage

```bash
python score_test_set.py \
  --test_loans  "DS tech test/DS tech test/test-set/loans_test.csv" \
  --test_attr   "DS tech test/DS tech test/test-set/attributes_test.csv" \
  --test_trad   "DS tech test/DS tech test/test-set/tradeline_test.csv" \
  --model       saved_model/xgb_tuned_model.joblib \
  --features    saved_model/model_features.json \
  --output_csv  veer_shah_predictions.csv
```````

All arguments have defaults matching the paths above, so the script can also be run with no arguments:

python score_test_set.py

Output
A CSV file with two columns:

id	settlement_probability
1	0.312
2	0.847

## Environment Setup
The environment is managed with Conda and Python 3.13.

Create and activate the environment
conda env create -f environment.yml
conda activate base

Verify key packages are installed
conda list | grep -E "xgboost|scikit-learn|pandas|numpy|imbalanced-learn|joblib"

## Data
The raw data files are not included in this repository. Place them under:

DS tech test/DS tech test/
├── train-set/
│   ├── loans.csv
│   ├── attributes.csv
│   └── tradeline.csv
└── test-set/
    ├── loans_test.csv
    ├── attributes_test.csv
    └── tradeline_test.csv