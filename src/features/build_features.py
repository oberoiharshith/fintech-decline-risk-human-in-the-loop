import pandas as pd
import numpy as np

CATEGORICAL = ["channel", "network", "mcc", "currency"]
NUMERIC = [
    "amount",
    "tenure_months",
    "prior_txn_30d",
    "prior_declines_30d",
    "chargeback_rate_180d",
    "avg_ticket_90d",
    "merchant_risk",
    "hour",
    "dow",
    "is_night",
]

TARGET_CLASS = "declined"
TARGET_REG = "spend_next_30d"

def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Produces an ML-ready table from raw transactions.

    Notes:
    - Intentionally avoids leakage: we do NOT use `response_code` because it's known after auth.
    - ID columns are kept only for downstream joins, then dropped for modeling.
    """
    df = df.copy()

    # Basic sanity
    df["amount"] = df["amount"].clip(lower=0)
    df["tenure_months"] = df["tenure_months"].clip(lower=0)

    # Ratio features
    df["amt_vs_avg_ticket"] = df["amount"] / (df["avg_ticket_90d"].replace(0, np.nan))
    df["decline_rate_30d"] = df["prior_declines_30d"] / (df["prior_txn_30d"].replace(0, np.nan))
    df["amt_log1p"] = np.log1p(df["amount"])
    df["prior_txn_log1p"] = np.log1p(df["prior_txn_30d"])

    # Null-safe
    df["amt_vs_avg_ticket"] = df["amt_vs_avg_ticket"].fillna(0)
    df["decline_rate_30d"] = df["decline_rate_30d"].fillna(0)

    # Select features
    feature_cols = CATEGORICAL + NUMERIC + ["amt_vs_avg_ticket","decline_rate_30d","amt_log1p","prior_txn_log1p"]

    X = df[feature_cols]
    y_cls = df[TARGET_CLASS].astype(int)
    y_reg = df[TARGET_REG].astype(float)

    return X, y_cls, y_reg

def feature_metadata() -> dict:
    return {
        "categorical": CATEGORICAL,
        "numeric": NUMERIC + ["amt_vs_avg_ticket","decline_rate_30d","amt_log1p","prior_txn_log1p"],
        "targets": {"classification": TARGET_CLASS, "regression": TARGET_REG},
    }
