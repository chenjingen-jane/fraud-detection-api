# Fraud Detection API

A credit-card fraud model taken from a notebook to a service: a reproducible training pipeline,
a **cost-based decision threshold**, a REST API, Docker, CI, experiment tracking and a drift check.

Analysis notebooks for this project: [credit-card-fraud-detection](https://github.com/chenjingen-jane/credit-card-fraud-detection)

## Problem
Only 0.17% of card transactions are fraud. A model that never flags anything is 99.8% accurate and useless,
and the default 0.5 cutoff assumes a missed fraud costs the same as a false alarm. It doesn't.
This project picks the decision threshold by **business cost** instead.

## Data
Kaggle "Credit Card Fraud Detection" (mlg-ulb): https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
(284,807 transactions, 492 frauds). Download `creditcard.csv` into `data/`. It is not committed (`data/` is in `.gitignore`).

## Run it
```bash
pip install -r requirements.txt
python train.py --resample none --out artifacts_none   # baseline, no resampling
python train.py --resample smote                       # SMOTE on the training split -> artifacts/
uvicorn api:app --reload                               # http://localhost:8000/docs  -> try /predict
pytest -q
mlflow ui                                              # compare runs
python check_drift.py --current data/some_new_batch.csv
docker build -t fraud-api . && docker run -p 8000:8000 -v $PWD/artifacts:/app/artifacts fraud-api
```
Use `python train.py --synthetic` for a quick check without the Kaggle file.

## Approach
- **Split:** 60/20/20 train/validation/test, stratified so every split has fraud cases.
- **Model:** XGBoost on V1–V28 and Amount, standard-scaled.
- **Resampling:** none vs SMOTE (minority class up to 10% of the majority), applied to the training split only.
- **Threshold:** sweep 0.01–0.99 on the validation split and keep the one with the lowest
  `missed frauds × cost_fn + false alarms × cost_fp`, where `cost_fn` = mean fraud amount ($122)
  and `cost_fp` = $5 review cost. Results are reported on the test split.

## Results (test split: 56,962 transactions, 99 frauds)

| Run | PR-AUC | Recall | Precision | Threshold | Frauds caught | False alarms | Cost* |
|---|---|---|---|---|---|---|---|
| no resampling, t=0.5 | 0.877 | 80.8% | 96.4% | 0.50 | 80 / 99 | 3 | ~$2,337 |
| no resampling, cost-based t | 0.877 | 87.9% | 55.8% | 0.01 | 87 / 99 | 69 | ~$1,811 |
| SMOTE, t=0.5 | 0.876 | 85.9% | 83.3% | 0.50 | 85 / 99 | 17 | ~$1,796 |
| SMOTE, cost-based t | 0.876 | 85.9% | 81.0% | 0.44 | 85 / 99 | 20 | ~$1,811 |

\*Cost = missed frauds × $122 (mean fraud amount) + false alarms × $5 (review cost).

**Trade-off.** Without resampling, moving the threshold from 0.5 to the cost-based 0.01 catches 7 more frauds
(recall 80.8% → 87.9%) at the price of 66 extra false alarms, about 12 per 10k transactions, cutting total cost
from ~$2,337 to ~$1,811. SMOTE reaches the same ~$1,800 cost, but its PR-AUC is no better (0.876 vs 0.877),
so it only shifts the scores rather than improving the ranking. A cost-based threshold on the original data is the simpler
choice: no synthetic data, same result.

## Design decisions
- SMOTE is applied **only to the training split**. Resampling before splitting leaks synthetic copies into test.
- The threshold is chosen on **validation** and reported on **test**.
- PR-AUC, not ROC-AUC or accuracy: with ~0.17% fraud, accuracy is about 99.8% for a model that never flags anything.
- PSI drift check: measures how far a feature's distribution has shifted from training data;
  when it fires: alert → investigate → retrain.

## Known limitations
- The no-resampling threshold landed on 0.01, the lower edge of the search grid, so the true optimum may be lower.
  Next step: search from 0.001.
- `cost_fn` is computed from all rows, including the test split. It should use training rows only.
- Every missed fraud is costed at the mean amount; using each transaction's actual amount would be more realistic.

## Roadmap
- [x] Real Kaggle results in the table above
- [ ] CI green on GitHub (`.github/workflows/ci.yml`)
- [ ] MLflow screenshot comparing at least 3 runs
- [ ] Stretch: deploy on AWS (App Runner from the Docker image)
- [ ] Stretch: SHAP explanation for one flagged transaction