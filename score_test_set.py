"""
Loads the tuned XGBoost model and applies it to the provided test set.
Re-applies the same feature engineering / selection pipeline used in training
and writes out a submission CSV with settlement probabilities.
"""

import argparse
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# -------------------------------------------------------
# 1. Helper: load model + feature list
# -------------------------------------------------------

def load_model_and_features(model_path: str, feature_path: str):
    model = joblib.load(model_path)
    with open(feature_path, "r") as f:
        features = json.load(f)
    return model, features

# -------------------------------------------------------
# 2. Data loading functions
# -------------------------------------------------------

def load_raw_data(loans_path, attr_path, trad_path):
    """Load raw CSVs. Adjust dtype/parse_dates as in the notebook."""
    loans = pd.read_csv(loans_path, parse_dates=["originationDate"])
    attributes = pd.read_csv(attr_path)
    tradeline = pd.read_csv(trad_path, parse_dates=["Date"])
    return loans, attributes, tradeline



def engineer_tradeline_features(tl_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates pre-origination tradeline data into loan-level features.

    Two-step aggregation:
      Step 1 — collapse multiple accounts per loan per month into a single
               monthly snapshot (sum balances, take worst status).
      Step 2 — aggregate monthly snapshots into loan-level features.

    This correctly handles borrowers with multiple accounts of the same type
    (e.g., two credit cards) without double-counting or arbitrary row selection.
    """
    tl_df = tl_df.copy()
    tl_df = tl_df.sort_values(['loan_id', 'Date'])

    # --- Map status to ordinal severity scale ---
    STATUS_MAP = {
        '0': 0,
        'U': 0,
        '1': 1, '2': 2, '3': 3,
        '4': 4, '5': 5, '6': 6,
        'D': 7,
        '?': np.nan
    }
    tl_df['status_numeric'] = tl_df['status'].astype(str).map(STATUS_MAP)
    tl_df['is_delinquent'] = (tl_df['status_numeric'] > 0).astype(float)

    # STEP 1: Collapse to one row per loan_id × Date
    # Sum balances across all accounts; take worst status
    monthly = (
        tl_df
        .groupby(['loan_id', 'Date'])
        .agg(
            monthly_total_balance=('balance', 'sum'),
            monthly_worst_status=('status_numeric', 'max'),
            monthly_any_delinquent=('is_delinquent', 'max'),  # 1 if any account delinquent that month
            monthly_n_accounts=('account_type', 'count'),     # how many accounts active that month
            monthly_n_defaults=('status', lambda x: (x == 'D').sum()),
            monthly_n_unknown=('status', lambda x: (x == '?').sum()),
        )
        .reset_index()
        .sort_values(['loan_id', 'Date'])
    )

    # STEP 2: Aggregate monthly snapshots → one row per loan

    # Latest month snapshot
    latest_idx = monthly.groupby('loan_id')['Date'].idxmax()
    latest = (
        monthly.loc[latest_idx, ['loan_id', 'monthly_total_balance', 'monthly_worst_status']]
        .rename(columns={
            'monthly_total_balance': 'tl_latest_total_balance',
            'monthly_worst_status': 'tl_latest_status'
        })
    )

    # Recent 3 months snapshot (before latest)
    recent = (
        monthly
        .groupby('loan_id')
        .tail(3)
        .groupby('loan_id')
        .agg(
            tl_recent_worst_status=('monthly_worst_status', 'max'),
            tl_recent_count_delinquent=('monthly_any_delinquent', 'sum')
        )
        .reset_index()
    )

    # Full history aggregations
    agg = (
        monthly
        .groupby('loan_id')
        .agg(
            tl_avg_total_balance=('monthly_total_balance', 'mean'),
            tl_max_total_balance=('monthly_total_balance', 'max'),
            tl_balance_std=('monthly_total_balance', 'std'),
            tl_worst_status=('monthly_worst_status', 'max'),
            tl_mean_status=('monthly_worst_status', 'mean'),
            tl_count_delinquent_months=('monthly_any_delinquent', 'sum'),
            tl_pct_delinquent_months=('monthly_any_delinquent', 'mean'),
            tl_total_defaults=('monthly_n_defaults', 'sum'),
            tl_total_unknown=('monthly_n_unknown', 'sum'),
            tl_avg_n_accounts=('monthly_n_accounts', 'mean'),  # avg number of active accounts
            tl_history_months=('Date', 'nunique'),
        )
        .reset_index()
    )

    # Merge all together
    features = agg.merge(latest, on='loan_id').merge(recent, on='loan_id')

    # Derived ratio features
    features['tl_balance_ratio_latest_vs_avg'] = (
        features['tl_latest_total_balance'] / (features['tl_avg_total_balance'] + 1)
    )
    features['tl_delinquency_recency_score'] = (
        features['tl_recent_worst_status'] * 2 + features['tl_worst_status']
    ) / 3

    return features


def engineer_loan_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers features from the merged loans + attributes dataframe.
    Focuses on:
      - Loan structure ratios (affordability proxies)
      - Credit activity ratios (bureau-derived)
      - Sentinel flags for high-signal missing patterns
      - Categorical encoding
    """
    df = df.copy()

    # 1. Loan Affordability Ratios
    # Monthly repayment burden relative to income
    df['monthly_repayment'] = df['amount'] / df['term']
    df['repayment_to_income_ratio'] = df['monthly_repayment'] / (df['income'] + 1)

    # Total cost of credit (rough proxy for interest paid over full term)
    df['total_interest_proxy'] = df['amount'] * (df['interestRate'] / 100) * (df['term'] / 12)

    # Loan size relative to income (leverage)
    df['loan_to_income_ratio'] = df['amount'] / (df['income'] + 1)

    # 2. Credit Activity Ratios
    # Account churn rate: how many accounts closed relative to opened
    # High churn = active debt manager (linked to early settlement signal)
    df['account_churn_rate_24m'] = (
        df['accountsClosedLast24Months'] / (df['accountsOpenedLast24Months'] + 1)
    )

    # New credit intensity: new accounts as a proportion of total opened
    df['new_credit_intensity_12m'] = (
        df['newCreditAccountsLast12Months'] / (df['accountsOpenedLast12Months'] + 1)
    )

    # 3. Sentinel Flags (preserve "thin file" signal)
    # From sentinel profiling: totalMonthlyRepaymentsSettledAccounts had a
    # 4.3% drop in settlement rate when sentinel — treat as explicit signal
    SENTINEL_FLAG_COLS = [
        '',
        'BYB',
        'totalBalancesPercentageChange6Months',
        'totalBalancesPercentageChange3Months',
        'totalPaymentPercentageChange3Months',
        'averageBalancesChange3To12Months',
        'sector3BalancePercentageUnsecuredDebt',
    ]
    for col in SENTINEL_FLAG_COLS:
        if col in df.columns:
            df[f'{col}_is_sentinel'] = (
                (df[col] == -1) | (df[col] >= 1e12)
            ).astype(int)
            # Replace sentinel values with NaN for clean imputation downstream
            df[col] = df[col].replace(-1, np.nan)
            df.loc[df[col] >= 1e12, col] = np.nan

    # 4. Categorical Encoding
    cat_cols = ['homeOwnerStatus', 'employmentStatus']
    for col in cat_cols:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False, dtype=int)
            df = pd.concat([df, dummies], axis=1)
            df.drop(columns=[col], inplace=True)

    return df


def full_feature_pipeline(loans, attributes, tradeline):
    """
    Wrapper that runs all feature engineering steps in the SAME order
    as the training notebook and returns a feature-ready dataframe.

    It should:
        - join loans + attributes
        - engineer attributes features
        - engineer tradeline features
        - handle sentinels / missing values in the same way
    """
    # 1) engineer tradeline features, merge into loans
    tl_clean = tradeline.merge(loans[['id', 'originationDate']], left_on='loan_id', right_on='id')
    tl_pre = tl_clean[tl_clean['Date'] < tl_clean['originationDate']].copy()
    tl_features = engineer_tradeline_features(tl_pre)

    # 2) merge attributes + extra attribute features
    df = (
    loans.merge(attributes, how="left", left_on="id", right_on="loan_id", validate="1:1")
    )
    df_engineered = engineer_loan_features(df)

    # Merge tradeline features into the main modelling table
    df_model = df_engineered.merge(
        tl_features,
        left_on='id',
        right_on='loan_id',
        how='left'
    )

    # Drop redundant join keys
    cols_to_drop = [c for c in ['loan_id_x', 'loan_id_y', 'loan_id', 'id'] if c in df_model.columns]
    df_model.drop(columns=cols_to_drop, inplace=True)

    return df_model


# Build design matrix for inference
def build_design_matrix(df, feature_list):
    """
    Select and order columns to match the training design matrix.
    Any missing features are added as zeros; any extra columns are ignored.
    """
    X = pd.DataFrame(index=df.index)
    for col in feature_list:
        if col in df.columns:
            X[col] = df[col]
        else:
            # feature missing in this dataset, fill with 0
            X[col] = 0.0

    return X[feature_list]


def main(args):
    # 5.1 Load model + feature list
    model, feature_list = load_model_and_features(
        model_path=args.model,
        feature_path=args.features
    )

    # 5.2 Load raw train & test data
    #    (we only need train here if you recompute any statistics; usually not necessary)
    print("Loading raw data...")
    test_loans, test_attr, test_trad = load_raw_data(
        args.test_loans, args.test_attr, args.test_trad
    )

    # 5.3 Run full feature pipeline on test data
    print("Running feature-engineering pipeline on test set...")
    test_full = full_feature_pipeline(test_loans, test_attr, test_trad)

    # 5.4 Build design matrix
    X_test_final = build_design_matrix(test_full, feature_list)

    # 5.5 Predict probabilities
    print("Scoring test set...")
    test_probs = model.predict_proba(X_test_final)[:, 1]

    # 5.6 Build submission dataframe
    #   Here we'll assume the ID column in test_loans is `id`.
    submission = pd.DataFrame({
        "id": test_loans["id"],
        "settlement_probability": test_probs
    })
    

    # 5.7 Save CSV
    output_path = Path(args.output_csv)
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path.resolve()}")


# 6. CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score test set with tuned XGBoost model.")
    parser.add_argument("--test_loans", default="DS tech test/DS tech test/test-set/loans_test.csv", help="Path to test loans.csv")
    parser.add_argument("--test_attr", default="DS tech test/DS tech test/test-set/attributes_test.csv", help="Path to test attributes.csv")
    parser.add_argument("--test_trad", default="DS tech test/DS tech test/test-set/tradeline_test.csv", help="Path to test tradeline.csv")

    parser.add_argument("--model", default="saved_model/xgb_tuned_model.joblib",
                        help="Path to saved XGBoost model")
    parser.add_argument("--features", default="saved_model/model_features.json",
                        help="Path to JSON with feature list")
    parser.add_argument("--output_csv", default="veer_shah_predictions.csv",
                        help="Output CSV filename")

    args = parser.parse_args()
    main(args)