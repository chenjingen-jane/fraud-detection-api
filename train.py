"""Train the fraud model and save artifacts.

    python train.py --data data/creditcard.csv          # real Kaggle data
    python train.py --synthetic                         # fake data, for CI / quick checks

Saves artifacts/model.joblib, artifacts/meta.json, artifacts/reference.csv
Logs to MLflow too if it's installed (run `mlflow ui` to browse runs).
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from fraud.model import best_cost_threshold, make_model, metrics_at, resample

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def synthetic(n: int = 20000, fraud_rate: float = 0.005, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    X[y == 1, :5] += 2.5  # make fraud separable on a few features
    amount = np.round(rng.lognormal(3, 1, n), 2)
    df = pd.DataFrame(X, columns=FEATURES[:-1])
    df["Amount"], df["Class"] = amount, y
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/creditcard.csv")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--resample", default="smote", choices=["smote", "none"])
    p.add_argument("--cost-fp", type=float, default=5.0, help="cost of one false alarm")
    p.add_argument("--out", default="artifacts")
    args = p.parse_args()

    df = synthetic() if args.synthetic else pd.read_csv(args.data)
    X, y = df[FEATURES].to_numpy(), df["Class"].to_numpy()

    # 60/20/20 split, stratified so every split has fraud cases
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_val_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(X_te)
    X_res, y_res = resample(X_tr_s, y_tr, args.resample)

    model, model_name = make_model()
    t0 = time.time()
    model.fit(X_res, y_res)
    train_s = time.time() - t0

    # choose threshold on VALIDATION, report on TEST (never tune on test)
    # mean fraud amount from TRAINING rows only (Amount = last column, unscaled X_tr)
    train_fraud_amounts = X_tr[y_tr == 1, -1]
    cost_fn = float(train_fraud_amounts.mean()) if len(train_fraud_amounts) else 100.0
    val_scores = model.predict_proba(X_val_s)[:, 1]
    grid = np.concatenate([np.arange(0.001, 0.01, 0.001), np.arange(0.01, 1.0, 0.01)])
    threshold, _ = best_cost_threshold(y_val, val_scores, cost_fn=cost_fn, cost_fp=args.cost_fp, thresholds=grid)
    te_scores = model.predict_proba(X_te_s)[:, 1]
    results = {"at_0.5": metrics_at(y_te, te_scores, 0.5), "at_cost_threshold": metrics_at(y_te, te_scores, threshold)}

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, out / "model.joblib")
    meta = {
        "model": model_name, "features": FEATURES, "threshold": threshold, "resample": args.resample,
        "cost_fn": cost_fn, "cost_fp": args.cost_fp, "train_seconds": round(train_s, 1),
        "n_train": int(len(y_tr)), "fraud_rate": float(y.mean()), "test_metrics": results,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(X_tr[:5000], columns=FEATURES).to_csv(out / "reference.csv", index=False)
    print(json.dumps(meta, indent=2))

    try:
        import mlflow

        with mlflow.start_run(run_name=f"{model_name}-{args.resample}"):
            mlflow.log_params({"model": model_name, "resample": args.resample,
                               "cost_fp": args.cost_fp, "cost_fn": round(cost_fn, 2)})
            mlflow.log_metric("threshold", threshold)
            for prefix, res in [("t05", results["at_0.5"]), ("tcost", results["at_cost_threshold"])]:
                for k, v in res.items():
                    mlflow.log_metric(f"{prefix}_{k}", v)
            mlflow.log_artifact(str(out / "meta.json"))
    except ImportError:
        print("(mlflow not installed - skipped experiment logging)")


if __name__ == "__main__":
    main()
