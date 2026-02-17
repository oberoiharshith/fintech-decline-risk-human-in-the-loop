# BILL Data Scientist POC: Card Decline Risk + Spend Propensity (Human-in-the-Loop)

This is a **production-style** proof-of-concept aligned to the BILL Data Scientist role:
- Predict **card decline risk** on a transaction (real-time use case)
- Predict **potential to spend** in the next 30 days (Sales + Product workflow)
- Provide **human-in-the-loop review** for uncertain or high-impact cases
- Include a lightweight **drift check** and a **batch scoring** path

It uses **synthetic data** (so you can share it safely), but the code is structured like a real system.

---

## POC summary

**Goal:** reduce declines and increase approved spend by proactively identifying decline-prone transactions and accounts with high spend upside.  
**Deliverable:** an end-to-end pipeline:
1) feature engineering on transaction + customer behavior  
2) decline model + spend model  
3) calibrated probabilities + explanations  
4) human review queue for borderline / high-risk / high-value cases  
5) batch scoring and drift monitoring hooks  

**Mapping**
- *Model Development:* two predictive models + calibration + evaluation
- *Data Analysis:* high-volume transactions, decline patterns, response codes, customer outcomes
- *Cross-functional:* outputs are decision-ready (queues, thresholds, explanations)
- *Innovation:* human-in-the-loop workflow, drift checks, reusable metric layer
- *Stack:* code is cloud-ready (FastAPI service, batch scoring). Can be deployed in SageMaker/Databricks with minor wiring.

---

## Repo structure

```
bill-card-decline-poc/
  data/
    synthetic/                 # generated data
  models/                      # saved artifacts
  src/
    data/
      generate_synthetic.py
    features/
      build_features.py
    modeling/
      train.py
      evaluate.py
      drift.py
      thresholds.py
    serving/
      app.py                   # FastAPI inference service
      schema.py
    hil/
      review_app.py            # Streamlit human review queue
      queue.py
    batch/
      batch_score.py
  scripts/
    run_all.sh
  requirements.txt
```

---

## Quick start (local)

### 0) Create env + install deps
You only need Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1) Generate synthetic data
```bash
python -m src.data.generate_synthetic --rows 250000 --out data/synthetic/transactions.parquet
```

### 2) Train models + evaluate
```bash
python -m src.modeling.train --data data/synthetic/transactions.parquet --outdir models
python -m src.modeling.evaluate --data data/synthetic/transactions.parquet --modeldir models
```

### 3) Run the API (real-time scoring)
```bash
uvicorn src.serving.app:app --reload --port 8000
```

Test:
```bash
python -m src.batch.batch_score --data data/synthetic/transactions.parquet --modeldir models --out data/synthetic/scored_sample.csv --limit 2000
```

### 4) Human-in-the-loop review UI (optional)
```bash
streamlit run src/hil/review_app.py
```

The UI loads `data/synthetic/scored_sample.csv` and lets a reviewer label borderline cases, producing `data/synthetic/reviewed.csv`.

---

## Metrics included
- Decline model: ROC-AUC, PR-AUC, calibration curve + Brier score
- Spend model: MAE, RMSE, R2
- Thresholding: cost-aware decision rule (simple expected value)
- Drift: Population Stability Index (PSI) on key numeric features

---

## Notes for adapting to BILL’s real stack
- **Databricks:** replace the parquet read with a Delta table read; write features back to a feature table.
- **SageMaker:** containerize `src/serving/app.py` and load `models/` artifacts at startup.
- **Human review:** connect the review outputs to a labeling table; retrain weekly with reviewed outcomes.

---