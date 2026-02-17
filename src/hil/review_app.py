import streamlit as st
import pandas as pd
from datetime import datetime
from src.hil.queue import load_queue, append_review

st.set_page_config(page_title="BILL HIL Review Queue", layout="wide")

st.title("Human-in-the-Loop Review: Decline Risk Queue")

queue_path = st.text_input("Queue CSV path", value="data/synthetic/scored_sample.csv")
review_out = st.text_input("Reviewed output CSV", value="data/synthetic/reviewed.csv")

try:
    q = load_queue(queue_path)
except Exception as e:
    st.error(f"Could not load queue: {e}")
    st.stop()

st.write(f"Loaded {len(q):,} queued transactions")

idx = st.number_input("Queue index", min_value=0, max_value=max(0, len(q)-1), value=0, step=1)
row = q.iloc[int(idx)].to_dict()

c1, c2, c3 = st.columns([1.2,1.2,1.6])

with c1:
    st.subheader("Transaction")
    st.json({k: row[k] for k in ["txn_id","amount","channel","network","mcc"] if k in row})

with c2:
    st.subheader("Model outputs")
    st.metric("p_decline", f"{row['p_decline']:.3f}")
    st.metric("spend_next_30d_pred", f"{row['spend_next_30d_pred']:.2f}")
    st.write("Uncertainty proxy (|p-0.5|):", float(abs(row["p_decline"] - 0.5)))

with c3:
    st.subheader("Reviewer decision")
    decision = st.radio("Decision", options=["approve", "decline", "needs_step_up"], horizontal=True)
    notes = st.text_area("Notes (optional)")
    if st.button("Save review", type="primary"):
        payload = {
            "review_ts": datetime.utcnow().isoformat(),
            "txn_id": row["txn_id"],
            "p_decline": row["p_decline"],
            "spend_next_30d_pred": row["spend_next_30d_pred"],
            "amount": row["amount"],
            "channel": row["channel"],
            "network": row["network"],
            "mcc": row["mcc"],
            "review_decision": decision,
            "notes": notes,
        }
        append_review(review_out, payload)
        st.success(f"Saved to {review_out}")
