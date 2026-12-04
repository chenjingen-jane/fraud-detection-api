import numpy as np
import pandas as pd

from fraud.drift import drift_report, psi
from fraud.model import best_cost_threshold, metrics_at, resample


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.1
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.25


def test_drift_report_flags_column():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(size=3000), "y": rng.normal(size=3000)})
    cur = pd.DataFrame({"x": rng.normal(size=3000), "y": rng.normal(3, 1, size=3000)})
    rep = drift_report(ref, cur)
    assert rep.iloc[0].feature == "y" and rep.iloc[0].status == "DRIFT"


def test_cost_threshold_prefers_catching_fraud_when_misses_are_expensive():
    y = np.array([0] * 90 + [1] * 10)
    scores = np.concatenate([np.linspace(0, 0.4, 90), np.linspace(0.3, 0.9, 10)])
    t_cheap_miss, _ = best_cost_threshold(y, scores, cost_fn=1, cost_fp=10)
    t_costly_miss, _ = best_cost_threshold(y, scores, cost_fn=100, cost_fp=1)
    assert t_costly_miss <= t_cheap_miss
    assert metrics_at(y, scores, t_costly_miss)["recall"] >= metrics_at(y, scores, t_cheap_miss)["recall"]


def test_resample_balances_training_data():
    X = np.random.default_rng(2).normal(size=(1000, 3))
    y = np.array([1] * 10 + [0] * 990)
    Xr, yr = resample(X, y)
    assert yr.mean() > y.mean() and len(Xr) == len(yr)
