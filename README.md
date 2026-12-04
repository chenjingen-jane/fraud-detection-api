# P2 · Fraud Detection API (production-grade)

Your existing credit-card fraud project, upgraded from a notebook into a service: trained pipeline,
**cost-based decision threshold**, REST API, Docker, CI, experiment tracking and a drift check.

## Data
Kaggle "Credit Card Fraud Detection" (mlg-ulb): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Download `creditcard.csv` into `data/` (don't commit it; add `data/` to `.gitignore`).

## Run it
```bash
pip install -r requirements.txt
python train.py --data data/creditcard.csv      # or --synthetic for a quick check
uvicorn api:app --reload                        # http://localhost:8000/docs  -> try /predict
pytest -q
mlflow ui                                       # compare runs (smote vs none, different cost_fp)
python check_drift.py --current data/some_new_batch.csv
docker build -t fraud-api . && docker run -p 8000:8000 -v $PWD/artifacts:/app/artifacts fraud-api
```

## Results (fill in from artifacts/meta.json, using the TEST split only)
| Run | PR-AUC | Recall | Precision | Threshold |
|---|---|---|---|---|
| no resampling, t=0.5 | TODO | TODO | TODO | 0.5 |
| SMOTE, t=0.5 | TODO | TODO | TODO | 0.5 |
| SMOTE, cost-based t | TODO | TODO | TODO | TODO |

Write 3 sentences on the trade-off: how many more frauds you catch at the cost-based threshold,
and how many extra false alarms that costs.

## Design decisions to explain in interviews
- SMOTE is applied **only to the training split**. Resampling before splitting leaks synthetic copies into test.
- The threshold is chosen on **validation** and reported on **test**.
- PR-AUC, not ROC-AUC or accuracy: with ~0.17% fraud, accuracy is about 99.8% for a model that never flags anything.
- PSI drift check: what it measures, and what you'd do when it fires (alert → investigate → retrain).

## Checklist
- [ ] Real Kaggle results in the table above
- [ ] CI green on GitHub (`.github/workflows/ci.yml` is ready)
- [ ] MLflow screenshot comparing at least 3 runs in the README
- [ ] Stretch: deploy on AWS (App Runner from the Docker image) and put the URL here
- [ ] Stretch: SHAP explanation for one flagged transaction

## Resume bullet (YOUR numbers)
Productionised a credit-card fraud model (SMOTE + XGBoost, PR-AUC [X]) as a Dockerised FastAPI service
with CI, MLflow tracking and PSI drift monitoring; a cost-based threshold raised recall from [A]% to [B]%
at [C] extra false alarms per 10k transactions.
