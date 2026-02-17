#!/usr/bin/env bash
set -euo pipefail

python -m src.data.generate_synthetic --rows 250000 --out data/synthetic/transactions.parquet
python -m src.modeling.train --data data/synthetic/transactions.parquet --outdir models
python -m src.modeling.evaluate --data data/synthetic/transactions.parquet --modeldir models

python -m src.batch.batch_score --data data/synthetic/transactions.parquet --modeldir models --out data/synthetic/scored_sample.csv --limit 5000

echo "Done. Try:"
echo "  uvicorn src.serving.app:app --reload --port 8000"
echo "  streamlit run src/hil/review_app.py"
