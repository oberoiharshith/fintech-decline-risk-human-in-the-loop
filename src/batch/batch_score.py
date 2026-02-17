import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.features.build_features import build_features
from src.modeling.thresholds import expected_value_threshold

def main(data: str, modeldir: str, out: str, limit: int = 5000) -> None:
    df = pd.read_parquet(data)
    if limit is not None and limit > 0:
        df = df.sample(n=min(limit, len(df)), random_state=7)

    modeldir = Path(modeldir)
    decline = joblib.load(modeldir / "decline_model_calibrated.joblib")
    spend = joblib.load(modeldir / "spend_model.joblib")

    X, _, _ = build_features(df)
    p_decline = decline.predict_proba(X)[:, 1]
    spend_pred = spend.predict(X)

    out_df = df[["txn_id","ts_utc","customer_id","merchant_id","amount","channel","network","mcc"]].copy()
    out_df["p_decline"] = p_decline
    out_df["spend_next_30d_pred"] = spend_pred

    out_df["enqueue_review"] = expected_value_threshold(p_decline=p_decline, amount=df["amount"].values)
    # Uncertainty proxy: near 0.5
    out_df["uncertainty"] = (out_df["p_decline"] - 0.5).abs()

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    out_df.sort_values(["enqueue_review","uncertainty"], ascending=[False, True]).to_csv(out, index=False)
    print(f"Wrote scored file: {out} (rows={len(out_df):,})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--modeldir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--limit", type=int, default=5000)
    args = ap.parse_args()
    main(args.data, args.modeldir, args.out, limit=args.limit)
