"""Population Stability Index (PSI): a simple, explainable drift check.

PSI < 0.1  : no meaningful shift
0.1 - 0.25 : moderate shift, investigate
> 0.25     : major shift, consider retraining
(Evidently AI gives richer reports; this is the core idea in 20 lines, which you should be able to explain.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.25) -> pd.DataFrame:
    rows = [{"feature": c, "psi": psi(reference[c], current[c])} for c in reference.columns if c in current]
    df = pd.DataFrame(rows).sort_values("psi", ascending=False)
    df["status"] = np.where(df.psi > threshold, "DRIFT", np.where(df.psi > 0.1, "watch", "ok"))
    return df
