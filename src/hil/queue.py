import pandas as pd

REQUIRED_COLS = ["txn_id","p_decline","spend_next_30d_pred","enqueue_review","amount","channel","network","mcc"]

def load_queue(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Queue file missing columns: {missing}")
    # focus on items that were enqueued
    df = df[df["enqueue_review"] == True].copy()
    df = df.sort_values(["p_decline"], ascending=False)
    return df

def append_review(out_path: str, row: dict) -> None:
    out = pd.DataFrame([row])
    try:
        existing = pd.read_csv(out_path)
        out = pd.concat([existing, out], ignore_index=True)
    except FileNotFoundError:
        pass
    out.to_csv(out_path, index=False)
