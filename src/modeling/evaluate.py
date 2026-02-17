import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.calibration import CalibrationDisplay

from src.features.build_features import build_features, feature_metadata
from src.modeling.thresholds import expected_value_threshold
from src.modeling.drift import psi_report

def main(data: str, modeldir: str, outdir: str = "models/reports", seed: int = 7) -> None:
    df = pd.read_parquet(data)

    X, y_cls, y_reg = build_features(df)

    modeldir = Path(modeldir)
    decline = joblib.load(modeldir / "decline_model_calibrated.joblib")
    spend = joblib.load(modeldir / "spend_model.joblib")

    # Predict
    p_decline = decline.predict_proba(X)[:, 1]
    spend_pred = spend.predict(X)

    # Classification metrics
    auc = roc_auc_score(y_cls, p_decline)
    ap = average_precision_score(y_cls, p_decline)
    brier = brier_score_loss(y_cls, p_decline)

    # Regression metrics
    mae = mean_absolute_error(y_reg, spend_pred)
    rmse = mean_squared_error(y_reg, spend_pred) ** 0.5
    r2 = r2_score(y_reg, spend_pred)

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    # Plots
    RocCurveDisplay.from_predictions(y_cls, p_decline)
    plt.title("Decline Model ROC")
    plt.savefig(out / "roc.png", dpi=160, bbox_inches="tight")
    plt.close()

    PrecisionRecallDisplay.from_predictions(y_cls, p_decline)
    plt.title("Decline Model Precision-Recall")
    plt.savefig(out / "pr.png", dpi=160, bbox_inches="tight")
    plt.close()

    CalibrationDisplay.from_predictions(y_cls, p_decline, n_bins=10)
    plt.title("Decline Model Calibration")
    plt.savefig(out / "calibration.png", dpi=160, bbox_inches="tight")
    plt.close()

    # Simple decision queue sizing
    queue_mask = expected_value_threshold(p_decline=p_decline, amount=df["amount"].values)
    queue_rate = float(queue_mask.mean())
    avg_amt_queue = float(df.loc[queue_mask, "amount"].mean())

    # Drift check example: compare early vs late period
    meta = feature_metadata()
    num = meta["numeric"]
    df_sorted = df.sort_values("ts_utc")
    split = int(0.5 * len(df_sorted))
    train_like = df_sorted.iloc[:split]
    new_like = df_sorted.iloc[split:]
    # Use engineered features for drift
    from src.features.build_features import build_features as bf
    X_train_like, _, _ = bf(train_like)
    X_new_like, _, _ = bf(new_like)
    drift_df = psi_report(X_train_like[num], X_new_like[num], cols=num)
    drift_df.to_csv(out / "psi_report.csv", index=False)

    report = {
        "classification": {"roc_auc": auc, "pr_auc": ap, "brier": brier},
        "regression": {"mae": mae, "rmse": rmse, "r2": r2},
        "queueing_example": {"queue_rate": queue_rate, "avg_amount_in_queue": avg_amt_queue},
        "artifacts": {"roc": "roc.png", "pr": "pr.png", "calibration": "calibration.png", "psi": "psi_report.csv"},
    }
    (out / "metrics.json").write_text(json_dumps(report), encoding="utf-8")

    print(json_dumps(report))

def json_dumps(obj) -> str:
    import json
    return json.dumps(obj, indent=2, sort_keys=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--modeldir", type=str, required=True)
    ap.add_argument("--outdir", type=str, default="models/reports")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    main(args.data, args.modeldir, args.outdir, seed=args.seed)
