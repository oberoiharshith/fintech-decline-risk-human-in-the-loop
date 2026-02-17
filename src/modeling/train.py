import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV

from src.features.build_features import build_features, feature_metadata

def make_preprocess():
    meta = feature_metadata()
    cat = meta["categorical"]
    num = meta["numeric"]

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
            ("num", "passthrough", num),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocess, cat, num

def main(data: str, outdir: str, seed: int = 7) -> None:
    df = pd.read_parquet(data)

    X, y_cls, y_reg = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cls, test_size=0.2, random_state=seed, stratify=y_cls
    )

    preprocess, cat, num = make_preprocess()

    # Classifier (decline risk)
    base_clf = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_depth=6,
        max_iter=300,
        random_state=seed,
    )

    clf = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", base_clf),
    ])

    clf.fit(X_train, y_train)
    p = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, p)

    # Calibrate for better probability quality
    calibrated = CalibratedClassifierCV(clf, method="isotonic", cv=3)
    calibrated.fit(X_train, y_train)
    p_cal = calibrated.predict_proba(X_test)[:, 1]
    auc_cal = roc_auc_score(y_test, p_cal)

    # Regressor (spend potential)
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=seed
    )

    base_reg = HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_depth=6,
        max_iter=350,
        random_state=seed,
    )

    reg = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", base_reg),
    ])
    reg.fit(Xr_train, yr_train)

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    # Save artifacts
    joblib.dump(calibrated, out / "decline_model_calibrated.joblib")
    joblib.dump(reg, out / "spend_model.joblib")
    meta = feature_metadata()
    (out / "metadata.json").write_text(
        json_dumps({"features": meta, "train_rows": int(len(df)), "seed": seed, "auc": float(auc), "auc_cal": float(auc_cal)}),
        encoding="utf-8"
    )

    print(f"Saved models to: {out.resolve()}")
    print(f"Decline AUC: {auc:.4f} | Calibrated AUC: {auc_cal:.4f}")

def json_dumps(obj) -> str:
    import json
    return json.dumps(obj, indent=2, sort_keys=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    main(args.data, args.outdir, seed=args.seed)
