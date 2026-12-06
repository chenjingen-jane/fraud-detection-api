"""Training utilities: resampling, model, metrics, cost-based threshold."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score


def make_model(seed: int = 42):
    """XGBoost if installed, otherwise scikit-learn's HistGradientBoosting."""
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="aucpr", random_state=seed, n_jobs=-1,
        ), "xgboost"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed), "hist_gb"


def resample(X, y, method: str = "smote", seed: int = 42):
    """SMOTE on the TRAINING split only (never on validation/test, or you leak synthetic points)."""
    if method == "none":
        return X, y
    try:
        from imblearn.over_sampling import SMOTE

        return SMOTE(random_state=seed, sampling_strategy=0.1).fit_resample(X, y)
    except ImportError:
        # fallback: random oversampling of the minority class to 10% of the majority
        rng = np.random.default_rng(seed)
        y = np.asarray(y)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        n_target = max(len(pos), int(0.1 * len(neg)))
        extra = rng.choice(pos, n_target - len(pos), replace=True)
        idx = np.concatenate([neg, pos, extra])
        return X[idx], y[idx]


def metrics_at(y_true, scores, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }


def best_cost_threshold(y_true, scores, cost_fn, cost_fp, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)
    y_true = np.asarray(y_true)
    best_t, best_cost = 0.5, float("inf")
    for t in thresholds:
        pred = scores >= t
        fn = int(((~pred) & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        cost = fn * cost_fn + fp * cost_fp
        if cost < best_cost:
            best_t, best_cost = float(t), cost
    return round(best_t, 3), best_cost